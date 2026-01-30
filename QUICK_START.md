# 快速上手指南

## 1. 启动服务

```bash
# Server端（空闲模式，等待Client配置）
python3 -m src.server.inference_server --host 0.0.0.0 --port 50051

# 或指定模型
python3 -m src.server.inference_server --model path/to/model --device cuda
```

## 2. 适配你的机器人（3个关键步骤）

### ① 定义关节维度（constants.py）

```python
# src/common/constants.py
JOINT_DIMS = {
    'arm_left': 7,      # 左臂关节数
    'arm_right': 7,     # 右臂关节数
    'gripper_left': 1,  # 左手爪
    'gripper_right': 1, # 右手爪
    'head': 2,          # 头部
    'torso': 4,         # 腰部
    'chassis': 3        # 底盘（可选）
}
```

### ② 实现机器人接口（继承 RobotController）

```python
# src/client/your_robot_controller.py
class YourRobotController:
    def get_current_joint_positions(self) -> List[float]:
        """读取机器人当前关节位置"""
        # 返回 22 或 25 维向量
        pass
    
    def execute_action(self, action: List[float]):
        """执行动作指令"""
        # 发送到机器人底层
        pass
    
    def get_camera_images(self) -> Dict[str, np.ndarray]:
        """获取相机图像（可选）"""
        return {'cam_head': image_array}
```

### ③ 配置维度（config/default.json）

```json
{
  "client": {
    "state_includes_chassis": false,  // 22维 or 25维
    "execute_chassis": false          // 是否控制底盘
  }
}
```

## 3. 运行推理

```python
# 客户端代码示例
from src.client.inference_client import InferenceClient

client = InferenceClient('localhost:50051')

# 配置Server
client.configure(
    mode='model',
    model_path='path/to/model',
    device='cuda'
)

# 推理循环
while True:
    obs = get_robot_observation()  # 读取状态+图像
    action = client.predict(obs)   # 推理
    execute_action(action)         # 执行
```

## 不同机器人的差异点

| 机器人类型 | 关节维度 | 需修改文件 |
|-----------|---------|-----------|
| Astribot | 22/25维 | ✅ 已实现 |
| 你的机器人 | ?维 | ① constants.py<br>② your_robot_controller.py |

## 数据格式

```
Observation → Server:
  joint_positions: [arm_left(7), arm_right(7), gripper_left(1), 
                    gripper_right(1), head(2), torso(4), chassis(3)?]
  images: [{camera_name, data(JPEG)}]

Action ← Server:
  values: [相同维度的关节目标位置]
```
