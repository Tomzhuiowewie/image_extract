from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from modelscope import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch,re,json
import base64
import mimetypes
from pydantic import BaseModel
from langchain_core.output_parsers import JsonOutputParser
import os
from datetime import datetime
from pathlib import Path

app = FastAPI()

# 模型和处理器初始化（只加载一次）
model_id = "/home/dyyuser/models/Qwen2.5-VL-32B-Instruct-AWQ"
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_id)

# 清理模型输出中的 markdown 包裹
def clean_json_output(text: str) -> str:
    text = text.strip()
    if text.startswith("```json"):
        text = re.sub(r"^```json\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


# 工具函数：拼接为 data_url
def to_data_url(base64_str: str, filename: str) -> str:
    mime_type, _ = mimetypes.guess_type(filename)
    if mime_type is None:
        mime_type = "image/png"
    return f"data:{mime_type};base64,{base64_str}"

# 请求体模型
class ImageRequest(BaseModel):
    image_base64: str  # 不带 data:image/... 头
    filename: str = "image.jpg"  # 用于猜 MIME 类型
    prompt: str = "请提取图片中的主要信息，并以标准 JSON 格式返回,语言为中文"

@app.post("/image_extract")
async def analyze_image(req:ImageRequest):
    try:
        # 创建本地图片保存目录
        save_dir = Path("./saved_images")
        save_dir.mkdir(parents=True, exist_ok=True)
        # 保存图片为本地文件
        image_data = base64.b64decode(req.image_base64)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = save_dir / f"{timestamp}_{req.filename}"
        with open(file_path, "wb") as f:
            f.write(image_data)
        # 打印或记录文件保存路径
        print(f"图片已保存: {file_path}")
        # 将图片转为 data_url 格式
        
        data_url = to_data_url(req.image_base64, req.filename)

        # 构造多模态输入消息
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": data_url},
                    {"type": "text", "text": req.prompt}
                ],
            }
        ]

        # 转换为模型可用的输入
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        ).to("cuda")

        # 推理
        generated_ids = model.generate(**inputs, max_new_tokens=512)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        # 清理和解析为 json
        cleaned = clean_json_output(output_text)
        parser = JsonOutputParser()
        json_data = parser.parse(cleaned)

        return {"result": json_data}
    
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=20251)