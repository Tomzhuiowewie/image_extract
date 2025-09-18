import base64
import requests

with open(r"/home/dyyuser/hz/image_extract/2.jpg", "rb") as f:
    b64_str = base64.b64encode(f.read()).decode("utf-8")
# print(b64_str)

payload = {
    "image_base64": b64_str,
    "filename": "test.png"
}

res = requests.post("http://localhost:20251/image_extract", json=payload)
print(res.json())
