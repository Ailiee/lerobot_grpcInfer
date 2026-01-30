# -*- coding: utf-8 -*-
"""
LeRobot 推理客户端 (精简版)
运行环境: 机器人侧 (Python 环境)

通过 gRPC 连接远程推理服务器获取 action
配置方式: Client 连接时通过 Configure() 指定模型/数据集

支持推理日志记录:
    启用 --enable-logging 参数可记录全部推理信息 (state, action, image)
    日志保存在 --log-dir 指定的目录下
"""

import os
import sys
import time
import signal
import logging
from collections import deque
from typing import List, Optional, Iterator, Callable, Dict
import numpy as np

import grpc

# 添加项目路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

# 导入生成的 protobuf 代码
try:
    from src.generated import lerobot_inference_pb2 as pb2
    from src.generated import lerobot_inference_pb2_grpc as pb2_grpc
except ImportError:
    try:
        from generated import lerobot_inference_pb2 as pb2
        from generated import lerobot_inference_pb2_grpc as pb2_grpc
    except ImportError:
        pb2 = None
        pb2_grpc = None
        print("警告: 未找到 protobuf 生成文件，请先运行 scripts/generate_proto.sh")

# 导入通用模块
from src.common.config import ClientConfig, ActionConfig
from src.common.constants import GRPC_MAX_MESSAGE_LENGTH

logger = logging.getLogger("lerobot_inference.client")

class ActionChunkManager:
    """
    Action Chunk 管理器
    
    在 Client 端管理 action queue，实现：
    1. 从 Server 获取完整的 action chunk
    2. 在本地逐步消费 action
    3. 当 queue 用完时，自动请求新的 chunk
    
    这种方式减少了网络调用频率，适用于 action chunking 策略 (ACT, Diffusion 等)
    
    Example:
        >>> # 创建 chunk 管理器
        >>> chunk_manager = ActionChunkManager(
        ...     client=inference_client,
        ...     n_action_steps=50  # 每个 chunk 使用的 action 数量
        ... )
        >>> 
        >>> # 在控制循环中使用
        >>> for frame_idx in range(1000):
        ...     # 获取下一个 action (自动管理 chunk)
        ...     action = chunk_manager.get_action(
        ...         joint_positions=current_state,
        ...         images=images,
        ...         episode_id=0,
        ...         frame_index=frame_idx
        ...     )
        ...     if action is None:
        ...         break
        ...     # 发送到机器人...
    """
    
    def __init__(
        self,
        client: "InferenceClient",
        n_action_steps: Optional[int] = None,
        auto_refill_threshold: float = 0.0
    ):
        """
        初始化 Action Chunk 管理器
        
        Args:
            client: InferenceClient 实例
            n_action_steps: 每个 chunk 实际使用的 action 数量
                           如果为 None，使用 Server 返回的完整 chunk
                           如果小于 chunk_size，只使用前 n_action_steps 个 action
            auto_refill_threshold: 自动补充阈值 (0.0-1.0)
                                   当 queue 剩余比例低于此值时提前获取新 chunk
                                   0.0 表示用完才请求
        """
        self.client = client
        self.n_action_steps = n_action_steps
        self.auto_refill_threshold = auto_refill_threshold
        
        # Action queue
        self._action_queue: deque = deque()
        self._chunk_size = 0  # Server 返回的 chunk 大小
        self._action_dim = 0
        
        # 状态
        self._current_chunk_start_frame = 0
        self._actions_consumed = 0  # 当前 chunk 已消费的 action 数
        self._total_actions_consumed = 0  # 总共消费的 action 数
        self._is_terminal = False
        
        logger.info(f"ActionChunkManager 初始化: n_action_steps={n_action_steps}, "
                   f"auto_refill_threshold={auto_refill_threshold}")
    
    @property
    def queue_size(self) -> int:
        """当前 queue 中的 action 数量"""
        return len(self._action_queue)
    
    @property
    def chunk_size(self) -> int:
        """Server 返回的 chunk 大小"""
        return self._chunk_size
    
    @property
    def action_dim(self) -> int:
        """Action 维度"""
        return self._action_dim
    
    @property
    def is_empty(self) -> bool:
        """Queue 是否为空"""
        return len(self._action_queue) == 0
    
    @property
    def is_terminal(self) -> bool:
        """Episode 是否结束"""
        return self._is_terminal and self.is_empty
    
    def reset(self):
        """重置状态"""
        self._action_queue.clear()
        self._actions_consumed = 0
        self._total_actions_consumed = 0
        self._is_terminal = False
        self._current_chunk_start_frame = 0
        self._last_action_triggered_inference = False  # 上次 get_action 是否触发了新的推理
        logger.debug("ActionChunkManager 已重置")
    
    def _should_refill(self) -> bool:
        """检查是否需要补充 action"""
        if self._is_terminal:
            return False
        if self._chunk_size == 0:
            return True  # 首次请求
        
        effective_size = self.n_action_steps or self._chunk_size
        remaining_ratio = len(self._action_queue) / effective_size
        return remaining_ratio <= self.auto_refill_threshold
    
    def _fetch_chunk(
        self,
        joint_positions: List[float],
        episode_id: int,
        frame_index: int,
        images: Optional[List[dict]] = None
    ) -> bool:
        """
        从 Server 获取新的 action chunk
        
        Returns:
            是否成功获取
        """
        logger.debug(f"请求新的 action chunk, frame_index={frame_index}")
        
        try:
            chunk_response = self.client.predict_chunk(
                joint_positions=joint_positions,
                episode_id=episode_id,
                frame_index=frame_index,
                images=images
            )
            
            if chunk_response.status == pb2.EPISODE_END:
                logger.info("Episode 结束")
                self._is_terminal = True
                return False
            
            if chunk_response.status != pb2.OK:
                logger.error(f"获取 chunk 失败: {chunk_response.error_message}")
                return False
            
            # 更新 chunk 信息
            self._chunk_size = chunk_response.chunk_size
            self._action_dim = chunk_response.action_dim
            self._current_chunk_start_frame = frame_index
            
            # 清空旧的 queue 并添加新的 actions
            self._action_queue.clear()
            self._actions_consumed = 0
            
            # 确定实际使用的 action 数量
            n_to_use = self.n_action_steps if self.n_action_steps else self._chunk_size
            n_to_use = min(n_to_use, len(chunk_response.actions))
            
            for i in range(n_to_use):
                action = list(chunk_response.actions[i].values)
                self._action_queue.append(action)
            
            logger.debug(f"获取到 chunk: size={self._chunk_size}, "
                        f"使用={n_to_use}, dim={self._action_dim}")
            
            return True
            
        except Exception as e:
            logger.error(f"获取 chunk 异常: {e}")
            return False
    
    def get_action(
        self,
        joint_positions: List[float],
        episode_id: int = 0,
        frame_index: int = 0,
        images: Optional[List[dict]] = None
    ) -> Optional[List[float]]:
        """
        获取下一个 action
        
        自动管理 chunk 请求:
        - 如果 queue 为空，请求新的 chunk
        - 如果到达 auto_refill_threshold，提前请求
        
        Args:
            joint_positions: 当前关节位置
            episode_id: episode 索引
            frame_index: 当前帧索引
            images: 图像列表
        
        Returns:
            action 列表，如果 episode 结束返回 None
        """
        # 重置推理标志
        self._last_action_triggered_inference = False
        
        # 检查是否需要获取新 chunk
        if self.is_empty or self._should_refill():
            # 计算请求 chunk 的起始帧
            chunk_frame = self._current_chunk_start_frame + self._actions_consumed
            if self.is_empty:
                chunk_frame = frame_index
            
            if self._fetch_chunk(joint_positions, episode_id, chunk_frame, images):
                # 成功获取新 chunk，标记为推理帧
                self._last_action_triggered_inference = True
            else:
                if self._is_terminal and not self.is_empty:
                    pass  # 还有剩余 action，继续消费
                elif self.is_empty:
                    return None
        
        # 从 queue 中取出 action
        if self.is_empty:
            return None
        
        action = self._action_queue.popleft()
        self._actions_consumed += 1
        self._total_actions_consumed += 1
        
        return action
    
    def peek_action(self) -> Optional[List[float]]:
        """查看下一个 action (不移除)"""
        if self.is_empty:
            return None
        return list(self._action_queue[0])
    
    def get_remaining_actions(self) -> List[List[float]]:
        """获取所有剩余的 actions"""
        return [list(a) for a in self._action_queue]
    
    @property
    def last_action_triggered_inference(self) -> bool:
        """上次 get_action() 是否触发了新的模型推理"""
        return self._last_action_triggered_inference


class InferenceClient:
    """
    gRPC 推理客户端
    
    负责与远程推理服务器通信
    """
    
    def __init__(
        self, 
        server_address: str = "localhost:50051", 
        timeout: float = 10.0
    ):
        self.server_address = server_address
        self.timeout = timeout
        self.channel = None
        self.stub = None
        self._connected = False
        
        self._connect()
    
    def _connect(self):
        """连接到服务器"""
        if pb2 is None or pb2_grpc is None:
            raise RuntimeError("未找到 protobuf 生成文件")
        
        logger.info(f"连接推理服务器: {self.server_address}")
        
        self.channel = grpc.insecure_channel(
            self.server_address,
            options=[
                ('grpc.max_send_message_length', GRPC_MAX_MESSAGE_LENGTH),
                ('grpc.max_receive_message_length', GRPC_MAX_MESSAGE_LENGTH),
                ('grpc.keepalive_time_ms', 10000),
                ('grpc.keepalive_timeout_ms', 5000),
            ]
        )
        self.stub = pb2_grpc.LeRobotInferenceServiceStub(self.channel)
        
        try:
            grpc.channel_ready_future(self.channel).result(timeout=self.timeout)
            self._connected = True
            logger.info(f"已连接到推理服务器")
        except grpc.FutureTimeoutError:
            raise ConnectionError(f"无法连接到服务器: {self.server_address}")
    
    @property
    def is_connected(self) -> bool:
        return self._connected
    
    def get_status(self) -> "pb2.ServiceStatus":
        """获取服务状态"""
        return self.stub.GetStatus(pb2.Empty())
    
    def configure(
        self,
        mode: str,
        model_path: str = "",
        dataset_path: str = "",
        device: str = "cuda",
        policy_type: str = "",
        action_config: Optional[ActionConfig] = None
    ) -> "pb2.ServiceStatus":
        """
        配置 Server 使用的模型/数据集
        
        Args:
            mode: "model" 或 "dataset"
            model_path: 模型路径或 HuggingFace repo id (mode="model" 时)
            dataset_path: 数据集路径 (mode="dataset" 时)
            device: 推理设备
            policy_type: 策略类型 (可选)
            action_config: Action 输出配置
        """
        config = pb2.PolicyConfig(
            mode=mode,
            model_path=model_path,
            dataset_path=dataset_path,
            device=device,
            policy_type=policy_type
        )
        
        if action_config:
            config.action_config.CopyFrom(pb2.ActionOutputConfig(
                enable_chassis=action_config.enable_chassis,
                enable_head=action_config.enable_head,
                enable_torso=action_config.enable_torso
            ))
        
        return self.stub.Configure(config)
    
    @staticmethod
    def encode_image(image, camera_name: str = "cam", encoding: str = "jpeg", quality: int = 85) -> dict:
        """
        将图像编码为可发送的格式
        
        Args:
            image: PIL Image, numpy array (H, W, C), 或 bytes
            camera_name: 相机名称 (e.g., "cam_left", "cam_right", "cam_wrist")
            encoding: 编码格式 ("jpeg", "png", "raw")
            quality: JPEG 质量 (1-100)
            
        Returns:
            dict: 可传递给 predict() 的图像字典
            
        Example:
            >>> from PIL import Image
            >>> img = Image.open("camera.jpg")
            >>> encoded = client.encode_image(img, "cam_left", "jpeg")
            >>> # 传递给 Chunk Manager 或直接调用 predict_chunk
            >>> # action = client.predict_chunk(joint_positions, images=[encoded])
        """
        import io
        from PIL import Image as PILImage
        
        # 转换为 PIL Image
        if isinstance(image, np.ndarray):
            # numpy array (H, W, C) -> PIL
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)
            pil_image = PILImage.fromarray(image)
        elif isinstance(image, bytes):
            # 已经是编码后的数据
            return {
                'name': camera_name,
                'data': image,
                'width': 0,
                'height': 0,
                'encoding': encoding
            }
        elif hasattr(image, 'mode'):  # PIL Image
            pil_image = image
        else:
            raise ValueError(f"不支持的图像类型: {type(image)}")
        
        width, height = pil_image.size
        
        # 编码
        if encoding.lower() in ['jpeg', 'jpg']:
            buffer = io.BytesIO()
            pil_image.convert('RGB').save(buffer, format='JPEG', quality=quality)
            data = buffer.getvalue()
        elif encoding.lower() == 'png':
            buffer = io.BytesIO()
            pil_image.save(buffer, format='PNG')
            data = buffer.getvalue()
        elif encoding.lower() == 'raw':
            data = pil_image.convert('RGB').tobytes()
        else:
            raise ValueError(f"不支持的编码格式: {encoding}")
        
        return {
            'name': camera_name,
            'data': data,
            'width': width,
            'height': height,
            'encoding': encoding
        }
    
    def predict_chunk(
        self,
        joint_positions: List[float],
        episode_id: int = 0,
        frame_index: int = 0,
        images: Optional[List[dict]] = None,
        extra_state: str = ""
    ) -> "pb2.ActionChunk":
        """
        Chunk 推理 - 一次性获取完整的 action chunk
        
        适用于 action chunking 策略 (ACT, Diffusion 等)
        Server 返回完整的 action chunk，Client 在本地消费
        
        Args:
            joint_positions: 当前关节位置
            episode_id: episode 索引
            frame_index: 帧索引 (chunk 的起始帧)
            images: 图像列表，使用 encode_image() 编码
            extra_state: 额外状态信息 (JSON)
        
        Returns:
            ActionChunk 响应，包含多个 action
            
        Example:
            >>> # 获取 action chunk
            >>> chunk = client.predict_chunk(joint_positions=[0.0] * 22, frame_index=0)
            >>> print(f"Chunk size: {chunk.chunk_size}, Action dim: {chunk.action_dim}")
            >>> 
            >>> # 逐步消费 chunk 中的 action
            >>> for action_step in chunk.actions:
            ...     action = list(action_step.values)
            ...     # 发送到机器人...
        """
        obs = pb2.Observation(
            joint_positions=joint_positions,
            timestamp=time.time(),
            episode_id=episode_id,
            frame_index=frame_index,
            extra_state=extra_state
        )
        
        if images:
            for img in images:
                obs.images.append(pb2.ImageData(
                    camera_name=img.get('name', 'cam'),
                    data=img.get('data', b''),
                    width=img.get('width', 0),
                    height=img.get('height', 0),
                    encoding=img.get('encoding', 'jpeg')
                ))
        
        return self.stub.PredictChunk(obs)
    
    def reset(self) -> "pb2.ServiceStatus":
        """重置推理状态"""
        return self.stub.Reset(pb2.Empty())
    
    def close(self):
        """关闭连接"""
        if self.channel:
            self.channel.close()
            self._connected = False
        logger.info("已断开推理服务器连接")


