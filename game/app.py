import base64
import binascii
import io
import json
from pathlib import Path
import numpy as np
from flask import Flask, jsonify, render_template, request
from keras.models import load_model
from PIL import Image, UnidentifiedImageError

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "results"
MODEL_PATH = MODEL_DIR / "model_50.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

CHINESE_NAMES = {
    "airplane": "飛機",
    "apple": "蘋果",
    "bird": "鳥",
    "butterfly": "蝴蝶",
    "car": "汽車",
    "cat": "貓",
    "dog": "狗",
    "fish": "魚",
    "house": "房子",
    "tree": "樹",
    "helicopter": "直升機",
    "giraffe": "長頸鹿",
    "octopus": "章魚",
    "kangaroo": "袋鼠",
    "piano": "鋼琴",
    "penguin": "企鵝",
    "pineapple": "鳳梨",
    "pizza": "披薩",
    "rabbit": "兔子",
    "rainbow": "彩虹",
    "shark": "鯊魚",
    "spider": "蜘蛛",
    "star": "星星",
    "strawberry": "草莓",
    "tiger": "老虎",
    "umbrella": "雨傘",
    "whale": "鯨魚",
    "violin": "小提琴",
    "zebra": "斑馬",
    "train": "火車",
    "toaster": "烤麵包機",
    "toilet": "馬桶",
    "submarine": "潛水艇",
    "sun": "太陽",
    "squirrel": "松鼠",
    "snake": "蛇",
    "snowman": "雪人",
    "skull": "骷髏",
    "sailboat": "帆船",
    "rhinoceros": "犀牛",
    "raccoon": "浣熊",
    "radio": "收音機",
    "monkey": "猴子",
    "moon": "月亮",
    "mountain": "山",
    "mushroom": "蘑菇",
    "lion": "獅子",
    "lighthouse": "燈塔",
    "elephant": "大象",
    "duck": "鴨子",
}

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"找不到 CNN 模型：{MODEL_PATH}\n"
        "請先執行 train_cnn.py，或在 game/app.py 更新 MODEL_DIR。"
    )

if not CLASS_NAMES_PATH.exists():
    raise FileNotFoundError(f"找不到類別清單：{CLASS_NAMES_PATH}")

CLASS_NAMES = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
MODEL = load_model(MODEL_PATH, compile=False)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

def preprocess_drawing(image_bytes):
    #裁出筆畫範圍、等比例縮放並置中到 28×28 灰階畫布。
    with Image.open(io.BytesIO(image_bytes)) as image:
        grayscale = image.convert("L")

    # 遊戲是白底黑線；忽略白色背景，找出實際筆畫的外框。
    pixels = np.asarray(grayscale)
    ink_pixels = np.argwhere(pixels < 250)
    if ink_pixels.size == 0:
        raise ValueError("畫布是空的")

    top, left = ink_pixels.min(axis=0)
    bottom, right = ink_pixels.max(axis=0) + 1
    cropped = grayscale.crop((int(left), int(top), int(right), int(bottom)))

    # 把筆畫最長邊縮到 24 像素，置中後四周約留 2 像素白邊。
    scale = 24 / max(cropped.width, cropped.height)
    resized_width = max(1, round(cropped.width * scale))
    resized_height = max(1, round(cropped.height * scale))
    resized = cropped.resize(
        (resized_width, resized_height), Image.Resampling.LANCZOS
    )

    model_image = Image.new("L", (28, 28), color=255)
    offset = ((28 - resized_width) // 2, (28 - resized_height) // 2)
    model_image.paste(resized, offset)
    return 1.0 - np.asarray(model_image, dtype=np.float32) / 255.0

@app.get("/")
def index():
    return render_template("index.html")

@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image", "")

    if not isinstance(image_data, str) or not image_data.startswith("data:image/"):
        return jsonify({"error": "沒有收到有效的畫布圖片。"}), 400

    try:
        _, encoded_image = image_data.split(",", 1)
        image_bytes = base64.b64decode(encoded_image, validate=True)
        # 依 Quick Draw bitmap 方式縮放、置中，再轉為 0–1 灰階輸入。
        model_input = preprocess_drawing(image_bytes).reshape(1, 28, 28, 1)
    except (ValueError, binascii.Error, UnidentifiedImageError, OSError):
        return jsonify({"error": "圖片讀取失敗，請清除畫布後再試。"}), 400

    scores = MODEL.predict(model_input, verbose=0)[0]
    top_indices = np.argsort(scores)[::-1][:3]
    predictions = [
        {
            "name": CLASS_NAMES[int(index)],
            "display": CHINESE_NAMES.get(CLASS_NAMES[int(index)], CLASS_NAMES[int(index)]),
            "confidence": float(scores[index]),
        }
        for index in top_indices
    ]

    # 傳回模型實際收到的 28×28 圖片，前端以像素方式放大顯示。
    preview_pixels = np.round(np.clip(model_input[0, :, :, 0], 0, 1) * 255).astype(
        np.uint8
    )
    preview = Image.fromarray(preview_pixels)
    preview_buffer = io.BytesIO()
    preview.save(preview_buffer, format="PNG")
    preview_data = "data:image/png;base64," + base64.b64encode(
        preview_buffer.getvalue()
    ).decode("ascii")

    return jsonify({"predictions": predictions, "preview": preview_data})

if __name__ == "__main__":
    print(f"CNN 模型載入完成：{MODEL_PATH}")
    print("遊戲網址：http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
