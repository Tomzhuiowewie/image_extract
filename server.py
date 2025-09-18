from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from modelscope import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch
import base64
import mimetypes
from pydantic import BaseModel

app = FastAPI()

# 模型和处理器初始化（只加载一次）
model_id = "/home/dyyuser/models/Qwen2.5-VL-32B-Instruct-AWQ"
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_id)

# 工具函数：将上传图像转为 base64 + data_url
def image_bytes_to_data_url(file_bytes: bytes, filename: str):
    mime_type, _ = mimetypes.guess_type(filename)
    base64_image = base64.b64encode(file_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{base64_image}"

@app.post("/image_extract")
async def analyze_image(
    image: UploadFile = File(...),
    prompt: str = Form("提取图片中的内容，并以json格式返回")
):
    try:
        # 将图片转为 data_url 格式
        file_bytes = await image.read()
        data_url = image_bytes_to_data_url(file_bytes, image.filename)

        # 构造多模态输入消息
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": data_url},
                    {"type": "text", "text": prompt}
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
        )

        return {"result": output_text[0].strip()}
    
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=20250)