# 多模态图像内容提取服务

基于Qwen2.5-VL-32B模型和FastAPI的图像内容提取服务，可将图片中的内容转换为结构化JSON格式。

## 功能特点

- 支持多模态输入（图片+文本提示）
- 返回标准JSON格式结果
- 自动保存上传图片到本地目录
- 提供两个版本的服务实现（server.py和server2.py）

## 系统要求

- GPU环境（CUDA 11.8）
- Python 3.9
- 依赖库见requirements.txt

## 安装部署

### Docker方式

```bash
docker build -t image-extract .
docker run -p 20250:20250 -p 20251:20251 --gpus all image-extract
```

### 手动安装

1. 安装Python依赖：
```bash
pip install -r requirements.txt
pip install torch==2.2.2+cu118 torchvision==0.17.2+cu118 --index-url https://download.pytorch.org/whl/cu118
```

2. 下载模型到指定目录：
```bash
mkdir -p /...
# 下载Qwen2.5-VL-32B-Instruct-AWQ模型到此目录
```

## API文档

### server.py (基础版)

- 接口地址：`POST /image_extract`
- 请求参数：
  - `image`: 上传的图片文件
  - `prompt`: 文本提示（可选，默认："提取图片中的内容，并以json格式返回"）

### server2.py (增强版)

- 接口地址：`POST /image_extract`
- 请求参数（JSON格式）：
  - `image_base64`: 图片的base64编码
  - `filename`: 文件名（用于确定MIME类型）
  - `prompt`: 文本提示（可选，默认："请提取图片中的主要信息，并以标准JSON格式返回,语言为中文"）

## 使用示例

```python
import base64
import requests

with open("test.jpg", "rb") as f:
    b64_str = base64.b64encode(f.read()).decode("utf-8")

payload = {
    "image_base64": b64_str,
    "filename": "test.jpg",
    "prompt": "请描述图片中的主要内容"
}

response = requests.post("http://localhost:20251/image_extract", json=payload)
print(response.json())
```

## 启动服务

```bash
# 启动基础版服务（端口20250）
python server.py

# 启动增强版服务（端口20251） 
python server2.py
```

## 测试

项目包含test.py测试脚本，可直接运行测试接口：
```bash
python test.py
```

## 项目结构

```
.
├── Dockerfile
├── README.md
├── requirements.txt
├── server.py        # 基础版服务
├── server2.py       # 增强版服务
├── test.py          # 测试脚本
└── pic/             # 示例图片目录
    └── R-C.jpg
