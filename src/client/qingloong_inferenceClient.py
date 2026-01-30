#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
GR00T ROS2推理节点
基于QingLoong ACT客户端架构，替换为GR00T服务器通信
优化版：添加线程安全和独立ROS回调线程
"""

import sys
import time
import argparse
import logging
import threading  # ← 新增：线程支持
from collections import deque
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.executors import SingleThreadedExecutor
from functools import partial

# ROS2消息类型 - 保持与ACT代码一致
from sensor_msgs.msg import JointState, CompressedImage
from std_msgs.msg import Header
from driver_pvt.msg import DriverPVT
from end_pos.msg import EndPos
from cmd_upper.msg import CmdUpper

# gRPC通信客户端
import os
import sys
import cv2
import numpy as np

# 添加项目路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.client.inference_client import InferenceClient

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger("gr00t_ros2_client")


class ActionFusionManager:
    """
    动作融合管理器 - 从ACT客户端移植
    支持多时间步动作存储与时间聚合
    """
    
    def __init__(
        self,
        pos_lookahead_step: int,
        temporal_agg_k: float = 0.01,
        use_temporal_agg: bool = True,
    ):
        self.pos_lookahead_step = max(1, pos_lookahead_step)
        self.temporal_agg_k = temporal_agg_k
        self.use_temporal_agg = use_temporal_agg
        self.inference_history: List[Dict[str, Any]] = []
        self.chunk_size: Optional[int] = None
        self.action_dim: Optional[int] = None
    
    def should_request_inference(self, step: int) -> bool:
        """判断是否需要请求推理"""
        if self.chunk_size is None or not self.inference_history:
            return True
        return step % self.pos_lookahead_step == 0
    
    def add_chunk(
        self,
        start_step: int,
        actions: np.ndarray,
        chunk_size: Optional[int] = None,
    ):
        """添加一个推理结果chunk"""
        arr = np.asarray(actions, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        self.chunk_size = int(chunk_size or arr.shape[0])
        self.action_dim = arr.shape[-1]
        self.inference_history.append({
            "step": start_step,
            "actions": arr
        })
    
    def _prune_history(self, current_step: int):
        """删除过期的推理历史"""
        kept: List[Dict[str, Any]] = []
        for record in self.inference_history:
            end_step = record["step"] + record["actions"].shape[0]
            if current_step <= end_step:
                kept.append(record)
        self.inference_history = kept
    
    def _collect_actions(self, step: int) -> List[np.ndarray]:
        """收集当前步可用的所有动作"""
        collected: List[np.ndarray] = []
        for record in self.inference_history:
            offset = step - record["step"]
            if 0 <= offset < record["actions"].shape[0]:
                collected.append(record["actions"][offset])
        return collected
    
    def get_action(self, step: int) -> Optional[np.ndarray]:
        """获取当前步的融合动作 - 使用指数加权平均"""
        if not self.inference_history or self.chunk_size is None:
            return None
        
        self._prune_history(step)
        candidates = self._collect_actions(step)
        
        if not candidates:
            return None
        
        # 时间聚合：对多个候选动作进行指数加权平均
        if self.use_temporal_agg and len(candidates) > 1:
            indices = np.arange(len(candidates) - 1, -1, -1)
            weights = np.exp(-self.temporal_agg_k * indices)
            weights = weights / weights.sum()
            stacked = np.stack(candidates, axis=0)
            fused = (stacked * weights[:, None]).sum(axis=0)
        else:
            fused = candidates[-1]
        
        return fused
    
    def info(self, step: int) -> Dict[str, Any]:
        """获取当前状态信息"""
        available = len(self._collect_actions(step))
        return {
            "chunk_size": self.chunk_size,
            "stored_inferences": len(self.inference_history),
            "available_actions": available,
        }


class RosOperator(Node):
    """ROS节点 - 保持ACT代码的话题和消息类型"""
    
    def __init__(self, rate_hz: float, prompt: str):
        super().__init__("act_inference_node")
        self.rate_hz = rate_hz
        self.prompt = prompt
        
        # 话题频率监控
        self.topic_freq_check_interval = 1.0
        self.min_topic_freq = 20.0
        self._last_warn_time: Dict[str, float] = {}
        
        self._init_queues()
        self._init_ros()
    
    def _init_queues(self):
        """初始化数据队列"""
        # ✅ 新增：线程锁保护
        self._lock = threading.Lock()
        
        max_size = 10
        self.img_deques = {
            "left": deque(maxlen=max_size),
            "right": deque(maxlen=max_size),
            "front": deque(maxlen=max_size),
        }
        self.driver_pvt_deque = deque(maxlen=max_size)
        self.end_pos_deque = deque(maxlen=max_size)
        
        self.topic_timestamps = {
            "driver_pvt": deque(maxlen=100),
            "end_pos": deque(maxlen=100),
            "img_left": deque(maxlen=100),
            "img_right": deque(maxlen=100),
            "img_front": deque(maxlen=100),
        }
    
    def _init_ros(self):
        """初始化ROS接口 - 保持ACT的话题名"""
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
        
        # 相机话题使用BEST_EFFORT (传感器数据标准QoS)
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        
        # 状态话题使用RELIABLE
        state_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        # 订阅相机 - 保持ACT的话题名
        for name, topic in [
            ("left", "/left/color/image_raw/compressed"),
            ("right", "/right/color/image_raw/compressed"),
            ("front", "/head/color/image_raw/compressed"),
        ]:
            self.create_subscription(
                CompressedImage,
                topic,
                partial(self._update_topic_data, f"img_{name}", self.img_deques[name]),
                sensor_qos,
            )
            self.get_logger().info(f"订阅相机话题: {topic}")
        
        # 订阅机器人状态 - 保持ACT的话题名
        self.create_subscription(
            DriverPVT,
            "/driver_pvt",
            partial(self._update_topic_data, "driver_pvt", self.driver_pvt_deque),
            state_qos,
        )
        self.get_logger().info("订阅话题: /driver_pvt")
        
        self.create_subscription(
            EndPos,
            "/end_pos",
            partial(self._update_topic_data, "end_pos", self.end_pos_deque),
            state_qos,
        )
        self.get_logger().info("订阅话题: /end_pos")
        
        # 发布命令 - 保持ACT的话题名和消息类型
        self.cmd_upper = self.create_publisher(CmdUpper, "/cmd_upper", 10)
        self.get_logger().info("发布话题: /cmd_upper")
        
        self.get_logger().info("=" * 50)
        self.get_logger().info("ROS接口初始化完成")
    
    def _update_topic_data(self, topic_name: str, data_deque: deque, msg):
        """更新话题数据和时间戳 - ✅ 添加线程安全保护"""
        header: Optional[Header] = getattr(msg, "header", None)
        if header and hasattr(header, "stamp"):
            timestamp = Time.from_msg(header.stamp)
        else:
            timestamp = self.get_clock().now()
        
        # ✅ 线程安全：加锁保护队列访问
        with self._lock:
            # ✅ 优化：安全检查key是否存在
            if topic_name not in self.topic_timestamps:
                self.topic_timestamps[topic_name] = deque(maxlen=100)
            
            self.topic_timestamps[topic_name].append(timestamp)
            data_deque.append(msg)
            
            # 首次接收数据时打印日志
            if len(data_deque) == 1:
                self.get_logger().info(f"✓ 首次接收话题数据: {topic_name}")
    
    def _check_topics_frequency(self):
        """检查话题频率 - ✅ 优化安全访问"""
        required_topics = ["driver_pvt", "end_pos", "img_left", "img_right", "img_front"]
        
        # ✅ 线程安全：加锁保护
        with self._lock:
            # ✅ 优化：使用.get()安全访问，避免KeyError
            missing_topics = [topic for topic in required_topics 
                             if len(self.topic_timestamps.get(topic, [])) == 0]
            
            if missing_topics:
                return False, False, "无数据: " + "、".join(missing_topics)
            
            low_freq_topics: List[str] = []
            for topic in required_topics:
                timestamps = self.topic_timestamps.get(topic, deque())
                if len(timestamps) >= 5:  # ✅ 优化：至少5帧才计算（参考第一份代码）
                    time_span = (timestamps[-1] - timestamps[0]).nanoseconds / 1e9
                    if time_span > 0:
                        freq = (len(timestamps) - 1) / time_span
                        if freq < self.min_topic_freq:
                            low_freq_topics.append(f"{topic}({freq:.1f}Hz)")
        
        if low_freq_topics:
            return True, False, "频率低: " + "、".join(low_freq_topics)
        
        return True, True, "话题状态正常"
    
    def _flatten_driver_positions(self, driver_msg: DriverPVT) -> np.ndarray:
        """展平驱动器位置"""
        q_values = []
        for limb in driver_msg.limbs:
            for joint in limb.joints:
                q_values.append(joint.q)
        q_array = np.asarray(q_values, dtype=np.float32)
        if q_array.shape[0] < 31:
            raise ValueError("DriverPVT joint array shorter than 31 elements.")
        return q_array[12:]
    
    def _extract_end_pose(self, end_msg: EndPos) -> np.ndarray:
        """提取末端位姿"""
        pose_l = np.asarray(end_msg.ee_pose_l[:6], dtype=np.float32)
        pose_r = np.asarray(end_msg.ee_pose_r[:6], dtype=np.float32)
        return np.concatenate([pose_l, pose_r], axis=0)
    
    def _decode_image(self, msg: CompressedImage) -> np.ndarray:
        """解码压缩图像"""
        np_arr = np.frombuffer(msg.data, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        return img
    
    def _warn_throttled(self, key: str, message: str, interval: float = 2.0):
        """限流警告"""
        now = time.time()
        last = self._last_warn_time.get(key, 0.0)
        if now - last >= interval:
            self.get_logger().warn(message)
            self._last_warn_time[key] = now
    
    def get_observation_for_gr00t(self) -> Optional[Dict[str, Any]]:
        """
        获取观测数据 - 转换为GR00T格式
        从ACT的数据格式转换到GR00T期望的格式
        ✅ 添加线程安全保护
        """
        # 检查话题频率
        has_data, freq_ok, freq_msg = self._check_topics_frequency()
        if not has_data:
            self._warn_throttled("freq_missing", f"话题检查失败: {freq_msg}")
            return None
        
        if not freq_ok:
            self._warn_throttled("freq_low", f"话题频率告警: {freq_msg}")
        
        # ✅ 线程安全：获取最新数据快照
        with self._lock:
            # 检查数据完整性
            if not all(len(deque_) > 0 for deque_ in [
                self.driver_pvt_deque,
                self.end_pos_deque,
                *self.img_deques.values(),
            ]):
                return None
            
            # ✅ 优化：复制消息对象引用（参考第一份代码）
            driver_msg = self.driver_pvt_deque[-1]
            end_pos_msg = self.end_pos_deque[-1]
            msg_imgs = {name: d[-1] for name, d in self.img_deques.items()}
        
        try:
            # 处理状态数据
            driver_slice = self._flatten_driver_positions(driver_msg)
            end_pose = self._extract_end_pose(end_pos_msg)
            
            # 合并状态: driver_slice[:-7] + end_pose + driver_slice[-7:]
            state = np.concatenate([
                driver_slice[:-7], 
                end_pose, 
                driver_slice[-7:]
            ], axis=0).astype(np.float32)
            
            if state[-2] > 90:
                state[-2] = 0
            if state[-1] > 90:
                state[-1] = 0
            
            # 处理图像数据
            images = {}
            for name, msg in msg_imgs.items():
                img = self._decode_image(msg)
                # 调整分辨率为GR00T期望的尺寸
                if img.shape[:2] != (480, 640):
                    img = cv2.resize(img, (640, 480))
                images[name] = img
            
            # 转换为GR00T格式
            obs = {
                # 图像数据
                "observation.images.camera_h": images["front"],
                "observation.images.camera_l": images["left"],
                "observation.images.camera_r": images["right"],
                # 状态数据 
                "observation.state": state.astype(np.float64),
                # 任务描述
                "prompt": self.prompt,
            }
            
            return obs
            
        except Exception as exc:
            self.get_logger().error(f"构建观测数据错误: {exc}")
            import traceback
            traceback.print_exc()
            return None
    
    def publish_actions(self, action: np.ndarray):
        """
        发布动作 - 保持ACT的发布逻辑
        将GR00T返回的融合动作转换为CmdUpper消息
        """
        action_array = np.asarray(action, dtype=np.float32).flatten()
        expected_dim = 16
        
        if action_array.shape[0] < expected_dim:
            self.get_logger().warn(
                f"动作维度不足: 当前 {action_array.shape[0]}, 期望至少 {expected_dim}, 丢弃本次发布"
            )
            return
        
        # 构造CmdUpper消息 - 保持ACT的消息格式
        msg = CmdUpper()
        msg.in_charge = 1
        msg.filt_level = 1
        msg.arm_mode = 3
        msg.finger_mode = 3
        msg.neck_mode = 3
        msg.lumbar_mode = 3
        msg.arm_fm_left = [0., 0., 0., 0., 0., 0.]
        msg.arm_fm_right = [0., 0., 0., 0., 0., 0.]
        msg.neck_q = [-0.1, 0.7]
        msg.waist_q = [0.0, 0.0, 0.0]
        # 左臂位置
        msg.arx_pos_left = action_array[0:7].tolist()
        # 右臂位置
        msg.arx_pos_right = action_array[7:14].tolist()
        # 手指
        left_finger = float(action_array[-2])
        right_finger = float(action_array[-1])
        msg.hand_q_left = [left_finger]
        msg.hand_q_right = [right_finger]
        
        self.cmd_upper.publish(msg)


class act_PolicyClient:
    """act推理客户端包装器 (适配 LeRobot gRPC)"""
    
    def __init__(self, host: str, port: int, model_path: str = None, device: str = "cuda"):
        self.logger = logging.getLogger("actPolicyClient")
        self.host = host
        self.port = port
        self.model_path = model_path
        self.device = device
        self.client = None
        
        try:
            self.logger.info(f"正在连接 gRPC 服务器: {host}:{port}")
            self.client = InferenceClient(f"{host}:{port}")
            
            # 只有当指定了模型路径时才配置Server
            if self.model_path:
                self.logger.info(f"配置服务器: model={self.model_path}, device={device}")
                status = self.client.configure(
                    mode="model",
                    model_path=self.model_path,
                    device=device,
                    policy_type="act"
                )
                
                if not status.is_ready:
                     self.logger.error(f"服务器配置失败: {status.message}")
                else:
                     self.logger.info(f"服务器就绪: {status.message}")
            else:
                 # 检查服务器状态
                 try:
                     status = self.client.get_status()
                     self.logger.info(f"已连接服务器. 状态: {status.message}, 就绪: {status.is_ready}")
                 except Exception:
                     self.logger.warn("连接服务器成功，但这可能是一个lazy connection")

        except Exception as e:
            self.logger.error(f"初始化 gRPC 客户端失败: {e}")
            self.client = None
    
    def infer(self, observation: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        调用gRPC推理
        返回格式与ACT客户端兼容: {"actions": ndarray, "chunk_size": int}
        """
        if not self.client:
            return None
            
        try:
            # 1. 提取关节状态 "observation.state"
            state = observation.get("observation.state", [])
            if isinstance(state, np.ndarray):
                state_list = state.tolist()
            else:
                state_list = list(state)
                
            # 2. 提取并编码图像 "observation.images.xxx"
            images = []
            for key, value in observation.items():
                if key.startswith("observation.images."):
                    camera_name = key.replace("observation.images.", "")
                    # value是RGB numpy数组 (RosOperator产生的)
                    if isinstance(value, np.ndarray):
                        # cv2.imencode 需要 BGR
                        img_bgr = cv2.cvtColor(value, cv2.COLOR_RGB2BGR)
                        success, encoded_img = cv2.imencode('.jpg', img_bgr)
                        if success:
                            images.append({
                                'name': camera_name,
                                'data': encoded_img.tobytes(),
                                'encoding': 'jpg'
                            })
            
            # 3. 提取Prompt
            prompt = observation.get("prompt", "")
            
            # 4. 调用 gRPC PredictChunk
            action_chunk = self.client.predict_chunk(
                joint_positions=state_list,
                images=images,
                extra_state=prompt
            )
            
            # 如果返回None或错误
            if not action_chunk or action_chunk.status != 0: 
                pass

            if not action_chunk.actions:
                print(action_chunk.error_message)
                return None

            # 转换为本地格式
            actions_list = [step.values for step in action_chunk.actions]
            actions_np = np.array(actions_list, dtype=np.float32)
            
            return {
                "actions": actions_np,
                "chunk_size": action_chunk.chunk_size
            }
            
        except Exception as exc:
            self.logger.error(f"推理请求失败: {exc}")
            return None
    
    def close(self):
        """关闭连接"""
        if self.client:
            self.client.close()


def parse_args():
    parser = argparse.ArgumentParser(description="GR00T ROS2推理节点 (ACT架构)")
    parser.add_argument("--inference_time", type=int, default=-1,
                       help="推理时间(秒), -1表示无限")
    parser.add_argument("--rate", type=float, default=10.0,
                       help="发布频率 (Hz)")
    parser.add_argument("--host", type=str, default="192.168.1.226",
                       help="GR00T服务器地址")
    parser.add_argument("--port", type=int, default=50051,
                       help="GR00T服务器端口")
    parser.add_argument("--model", type=str, default="/workspace/checkpoints/qingloong_ACT/PencilsPutInThePencilHolder/100000/pretrained_model",
                       help="模型路径 (可选)")
    parser.add_argument("--device", type=str, default="cuda",
                       help="推理设备 (默认: cuda)")
    parser.add_argument("--pos_lookahead_step", type=int, default=30,
                       help="推理间隔步数")
    parser.add_argument("--temporal_agg_k", type=float, default=0.01,
                       help="时间聚合系数")
    parser.add_argument("--disable_temporal_agg", action="store_true",
                       help="禁用时间聚合")
    parser.add_argument("--prompt", type=str,
                       default="Organize the clothes on the table, flatten and fold them.",
                       help="任务描述")
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 计算总步数
    if args.inference_time == -1:
        total_steps = float("inf")
        LOGGER.info("推理模式：无限推理，直到手动停止")
    else:
        total_steps = int(args.inference_time * args.rate)
        LOGGER.info(f"推理模式：限时推理 {args.inference_time} 秒，预计 {total_steps} 步")
    
    # 初始化ROS2
    rclpy.init()
    node = RosOperator(rate_hz=args.rate, prompt=args.prompt)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    
    # ✅ 新增：启动ROS回调处理线程（参考第一份代码）
    ros_thread = threading.Thread(target=executor.spin, daemon=True)
    ros_thread.start()
    LOGGER.info("✓ ROS回调线程已启动")
    
    # 初始化动作融合管理器
    fusion = ActionFusionManager(
        pos_lookahead_step=args.pos_lookahead_step,
        temporal_agg_k=args.temporal_agg_k,
        use_temporal_agg=not args.disable_temporal_agg,
    )
    
    # 初始化act客户端
    client: Optional[act_PolicyClient] = None
    try:
        client = act_PolicyClient(
            host=args.host, 
            port=args.port,
            model_path=args.model,
            device=args.device
        )
        
        start_time = time.time()
        step_count = 0
        
        LOGGER.info("=" * 60)
        LOGGER.info("开始机器人控制循环")
        LOGGER.info(f"  控制频率: {args.rate:.1f} Hz")
        LOGGER.info(f"  act服务器: {args.host}:{args.port}")
        LOGGER.info(f"  推理间隔: 每 {args.pos_lookahead_step} 步")
        LOGGER.info(f"  推理频率: {args.rate/args.pos_lookahead_step:.2f} Hz")
        LOGGER.info(f"  时间聚合: {'启用' if not args.disable_temporal_agg else '禁用'}")
        LOGGER.info(f"  最小话题频率: {node.min_topic_freq} Hz")
        LOGGER.info("=" * 60)
        
        loop_period = 1.0 / max(args.rate, 1e-6)
        
        while rclpy.ok() and step_count < total_steps:
            loop_start = time.perf_counter()
            
            # ✅ 移除：不再在主循环中调用spin_once（已在独立线程处理）
            # executor.spin_once(timeout_sec=0.0)
            
            # 获取观测数据
            observation = node.get_observation_for_gr00t()
            
            # 判断是否需要推理
            if observation and fusion.should_request_inference(step_count):
                t0 = time.time()
                action_result = client.infer(observation)
                t1 = time.time()
                
                if action_result and "actions" in action_result:
                    fusion.add_chunk(
                        start_step=step_count,
                        actions=action_result["actions"],
                        chunk_size=action_result.get("chunk_size"),
                    )
                    info = fusion.info(step_count)
                    LOGGER.info(
                        f"步骤 {step_count}: 推理完成 ({(t1-t0)*1000:.1f}ms) | "
                        f"缓存={info['stored_inferences']}, 可用={info['available_actions']}"
                    )
                else:
                    node.get_logger().warn("从GR00T服务器获取动作失败")
            
            # 获取融合后的动作并发布
            action = fusion.get_action(step_count)
            if action is not None:
                if fusion.action_dim and action.shape[0] > fusion.action_dim:
                    action = action[:fusion.action_dim]
                node.publish_actions(action)
                step_count += 1
            else:
                if step_count % 30 == 0:
                    node.get_logger().warn("当前步没有可用动作，等待推理")
            
            # 控制循环频率
            elapsed = time.perf_counter() - loop_start
            remaining = loop_period - elapsed
            if remaining > 0:
                time.sleep(remaining)
                # ✅ 移除：不再调用executor.spin_once
        
        elapsed_time = time.time() - start_time
        LOGGER.info(
            f"推理完成: 总耗时 {elapsed_time:.2f} 秒, 总步数 {step_count}, "
            f"平均频率 {step_count/elapsed_time if elapsed_time > 0 else 0.0:.2f} Hz"
        )
    
    except KeyboardInterrupt:
        LOGGER.info("\n手动停止推理...")
    except Exception as exc:
        LOGGER.exception(f"发生错误: {exc}")
    finally:
        if client is not None:
            client.close()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()