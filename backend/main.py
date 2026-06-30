# backend/main.py
from pathlib import Path
from flask import Flask, render_template, request, send_from_directory, url_for, redirect, flash
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os

# ----- Paths -----
HERE = Path(__file__).resolve().parent              # .../backend
ROOT = HERE.parent                                  # project root
TEMPLATES_DIR = ROOT / "templates"
MODELS_DIR = ROOT / "models"
UPLOADS_DIR = ROOT / "uploads"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

# ----- Flask app -----
app = Flask(
    __name__,
    template_folder=str(TEMPLATES_DIR),             # so render_template('index.html') works
)
app.config["UPLOAD_FOLDER"] = str(UPLOADS_DIR)
app.secret_key = "change-me"                        # needed if you keep flash()

# ----- Model -----
MODEL_PATH = MODELS_DIR / "model.keras"
model = load_model(str(MODEL_PATH))

# ----- Settings -----
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
CLASS_LABELS = ["pituitary", "glioma", "notumor", "meningioma"]
IMAGE_SIZE = 128

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# ----- Inference helper -----
def predict_tumor(image_path: str):
    img = load_img(image_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)
    idx = int(np.argmax(preds, axis=1)[0])
    conf = float(np.max(preds, axis=1)[0])

    if CLASS_LABELS[idx] == "notumor":
        return "No Tumor", conf
    else:
        return f"Tumor: {CLASS_LABELS[idx]}", conf

# ----- Routes -----
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            flash("No file part.")
            return redirect(request.url)

        file = request.files["file"]
        if file.filename == "":
            flash("No selected file.")
            return redirect(request.url)

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            save_path = UPLOADS_DIR / filename
            file.save(save_path)

            result, confidence = predict_tumor(str(save_path))
            image_url = url_for("get_uploaded_file", filename=filename)

            return render_template(
                "index.html",
                result=result,
                confidence=f"{confidence*100:.2f}%",
                file_path=image_url,
            )
        else:
            flash("Unsupported file type. Please upload a JPG or PNG.")
            return redirect(request.url)

    return render_template("index.html", result=None)

# Serve uploaded images
@app.route("/uploads/<path:filename>")
def get_uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

if __name__ == "__main__":
    # Run from the project root or from backend/ — both will work
    app.run(debug=True)
