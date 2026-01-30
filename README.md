# LeRobot gRPC Inference

 gRPC 的通用 LeRobot 推理框架。

## 架构概览

```

                                  系统架构                                            │

                                                                                     │
  ┌───────────────────────────────┐         ┌───────────────────────────────────┐   │
  │      Client (机器人侧)          │  gRPC   │        Server (LeRobot)            │   │
  │      Python / ROS / Any      │ ◄─────► │        Python 3.10+               │   │
  └───────────────────────────────┘         └───────────────────────────────────┘   │
                                                                                     │
  ┌───────────────────────────────┐         ┌───────────────────────────────────┐   │
  │ • InferenceClient             │  ────►  │ • LeRobotModelInference           │   │
  │   - gRPC 封装                  │  Image  │   - 模型加载 (from_pretrained)     │   │
  │   - 自动重连                   │  State  │   - 预处理/后处理                   │   │
  │   - 图像编码                   │         │   - select_action 推理             │   │
  │                               │         │   - **PredictChunk** 核心服务      │   │
  │                               │  ◄────  │                                    │   │
  │ • ActionChunkManager          │ Action  │ • DatasetLoader                    │   │
  │   - 本地消费 Chunk            │  Chunk  │   - Parquet 数据加载               │   │
  │   - 自动预取下一块 Chunk        │         │   - V2.0 格式支持                  │   │
  │                               │         │                                    │   │
  └───────────────────────────────┘         └───────────────────────────────────┘   │
                                                                                     │

```

## 核心特性

- ✅ **纯净的推理服务**: 专注于模型推理，剥离具体机器人控制逻辑。
- ✅ **Action Chunking**: 针对 ACT/Diffusion 等策略的一块一块推理模式进行了优化。
- ✅ **V2.0 数据格式**: 支持标准 V2.0 数据集格式。
- ✅ **动态配置**: Server 以空闲模式启动，支持 Client 运行时连接并加载不同的模型。
- ✅ **图像传输支持**: 原生支持 JPEG/PNG 压缩图像传输。

## 目录结构

```
lerobot_grpc_inference/
 proto/                          # Protocol Buffers定义
   └── lerobot_inference.proto
 src/
   ├── server/                     # Server端
   │   └── inference_server.py    # gRPC服务实现 (核心: PredictChunk)
   ├── client/                     # Client端
   │   └── inference_client.py    # 通用 Client 库 (InferenceClient, ActionChunkManager)
   ├── common/
   └── generated/
 scripts/
 output/
```

## 快速开始

### 1. 启动 Server (GPU 机器)

```bash
# 启动 Server，等待连接 (默认端口 50051)
python -m src.server.inference_server --port 50051 --device cuda
```

### 2. 使用 Client (机器人侧)

.git .gitignore QUICK_START.md README.md config proto requirements-client.txt requirements-server.txt requirements.txt scripts src  setup.py  `InferenceClient`，你可以将其集成到任何机器人控制代码中 (如 ROS 节点)。

#### 基础用法

```python
from src.client.inference_client import InferenceClient, ActionChunkManager

# 1. 连接 Server
client = InferenceClient("192.168.1.100:50051")

# 2. 配置 Server 加载模型
client.configure(
    mode="model",
    model_path="path/to/your/model",  # 或 HuggingFace Hub ID
    device="cuda"
)

# 3. 创建 Chunk 管理器 (自动处理 Action 缓存和预取)
chunk_manager = ActionChunkManager(client)

# 4. 控制循环
while True:
    # 获取机器人当前状态
    current_joint_pos = robot.get_joints() # [j1, j2, ...]
    
    # 获取图像并编码
    img_bytes = client.encode_image(camera_image, "camera_name")
    
    # 获取 Action (ChunkManager 会自动请求 Server)
    action = chunk_manager.get_action(
        joint_positions=current_joint_pos,
        images=[img_bytes],
    )
    
    if action is None:
        break
        
    # 执行 Action
    robot.move(action)
```

## gRPC 接口说明

push **PredictChunk** 接口，适应现代 Action Chunking 策略。

```protobuf
service LeRobotInferenceService {
    // 配置加载模型
    rpc Configure(PolicyConfig) returns (ServiceStatus);
    
    // 核心推理接口: 发送当前观测，返回完整的 Action Chunk (例如 100 步)
    rpc PredictChunk(Observation) returns (ActionChunk);
    
    // 重置/查询状态
    rpc Reset(Empty) returns (ServiceStatus);
    rpc GetStatus(Empty) returns (ServiceStatus);
}
```

## 客户端集成示例 (ROS2 / qingloong)

 `src/client/qingloong_inferenceClient.py` 作为集成示例。

ls
1. **替换** 原有的 Websocket/HTTP 请求逻辑为 `InferenceClient` 调用。
2. **替换** 原有的 Action 队列逻辑为 `ActionChunkManager`。
3. **图像处理**: Client 负责采集图像并使用 `encode_image` 编码为 JPEG 发送。
4. **命名**: 确保发送的图像名称 (`camera_name`) 与模型训练时的名称一致。
