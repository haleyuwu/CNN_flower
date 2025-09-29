import io
import json
import base64
from pathlib import Path

import numpy as np
from PIL import Image
from flask import Flask, render_template, request

from tensorflow.keras.models import load_model

# ====== Config ======
APP_ROOT = Path(__file__).parent.resolve()
MODEL_PATH = APP_ROOT / "model.h5"
LABELS_PATH = APP_ROOT / "labels.json"
ALLOWED_EXTS = {"jpg", "jpeg", "png", "webp"}

# ====== Load once ======
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Không thấy {MODEL_PATH}. Hãy train và đặt model.h5 cạnh app.py")
if not LABELS_PATH.exists():
    raise FileNotFoundError(f"Không thấy {LABELS_PATH}. Hãy train và đặt labels.json cạnh app.py")

model = load_model(MODEL_PATH, compile=False)
with open(LABELS_PATH, "r", encoding="utf-8") as f:
    CLASS_NAMES = json.load(f)

# Lấy kích thước ảnh từ input shape của model (mặc định 224 nếu None)
try:
    IMG_SIZE = int(model.input_shape[1] or 224)
except Exception:
    IMG_SIZE = 224

app = Flask(__name__)

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTS

def pil_to_data_uri(pil_img: Image.Image, fmt="PNG") -> str:
    """Đổi PIL image thành data URI để nhúng thẳng vào HTML."""
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/{fmt.lower()};base64,{b64}"

def prepare_image(file_storage):
    """Đọc file upload → PIL → resize → numpy batch (1,H,W,3). Đồng thời trả data_uri để hiển thị."""
    raw = file_storage.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")

    # tạo ảnh preview kích thước hiển thị (giữ tỉ lệ, max chiều 640)
    preview = img.copy()
    preview.thumbnail((640, 640))
    preview_uri = pil_to_data_uri(preview, fmt="JPEG")

    # ảnh cho model
    img_resized = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img_resized, dtype=np.float32)  # EfficientNet preprocess đã nằm trong model
    arr = np.expand_dims(arr, axis=0)  # (1, H, W, 3)
    return arr, preview_uri

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("file")
    if not file or file.filename == "":
        return render_template("index.html", error="Vui lòng chọn một ảnh hoa để dự đoán.")

    if not allowed_file(file.filename):
        return render_template("index.html", error="Định dạng không hỗ trợ. Hãy dùng JPG/PNG/WebP.")

    try:
        x, preview_uri = prepare_image(file)
        probs = model.predict(x, verbose=0)[0]  # shape: (num_classes,)
        # Sắp xếp top-3
        idx_sorted = np.argsort(probs)[::-1]
        top3 = []
        for i in idx_sorted[:3]:
            top3.append({
                "label": CLASS_NAMES[i],
                "prob": float(probs[i]),
                "percent": int(round(probs[i] * 100)),
            })

        top1 = top3[0]
        result = {
            "label": top1["label"],
            "percent": top1["percent"],
            "top3": top3,
        }
        return render_template("index.html", result=result, preview_uri=preview_uri)
    except Exception as e:
        return render_template("index.html", error=f"Lỗi xử lý ảnh/model: {e}")

if __name__ == "__main__":
    # Chạy: python app.py  (mặc định http://127.0.0.1:5000)
    app.run(host="0.0.0.0", port=5000, debug=True)
