"""
Smart Waste Classification System - Flask Backend
---------------------------------------------------
This Flask application serves a web interface where users can upload an image
of waste, and a trained deep-learning model classifies it into one of seven
waste categories (plastic, paper, glass, metal, organic, cardboard, e-waste).

The app loads the trained Keras model and class-name mapping from the model/
directory, preprocesses each uploaded image to match the model's input shape,
runs the prediction, and renders a result page with the predicted category,
confidence percentage, and disposal/recycling recommendations.
"""

import os
import json
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
from PIL import Image, UnidentifiedImageError
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "waste_model.keras")
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "model", "class_names.json")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

# Image size must match what train_model.py uses for training.
IMG_SIZE = (224, 224)

# Allowed file extensions for uploads.
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

# Maximum upload size: 16 MB.
MAX_CONTENT_LENGTH = 16 * 1024 * 1024

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
# Secret key for flash messages (not used for auth, so a static value is fine).
app.secret_key = "smart-waste-classification-secret"

# Ensure the uploads directory exists.
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --------------------------------------------------------------------------- #
# Waste category information (descriptions, disposal methods, recycling tips)
# --------------------------------------------------------------------------- #

WASTE_INFO = {
    "plastic": {
        "title": "Plastic",
        "description": "Plastic waste includes bottles, containers, packaging, and other synthetic polymer items. Plastics take hundreds of years to decompose and can pollute soil and water if not managed properly.",
        "disposal": "Separate plastic items from organic and general waste. Rinse containers to remove food residue. Place them in the designated recyclable plastic bin.",
        "recycling": "Most hard plastics (PET, HDPE) are recyclable. Check the recycling number on the item. Avoid mixing soft plastic film with rigid plastics.",
        "color": "#2563eb",
        "icon": "bottle",
    },
    "paper": {
        "title": "Paper",
        "description": "Paper waste includes newspapers, magazines, office paper, envelopes, and paper bags. Paper is one of the most easily recyclable materials when kept clean and dry.",
        "disposal": "Keep paper dry and separate from wet or organic waste. Place clean paper in the paper recycling bin. Avoid paper contaminated with food or grease.",
        "recycling": "Paper can typically be recycled 5-7 times. Remove plastic windows from envelopes and avoid waxed or coated paper.",
        "color": "#0891b2",
        "icon": "file",
    },
    "glass": {
        "title": "Glass",
        "description": "Glass waste includes bottles, jars, and broken glassware. Glass is 100% recyclable and can be recycled endlessly without loss of quality.",
        "disposal": "Rinse glass containers and remove metal or plastic lids. Place glass in the designated glass recycling container. Handle broken glass carefully.",
        "recycling": "Glass can be recycled infinitely without losing purity. Separate colored glass if your local program requires it.",
        "color": "#0d9488",
        "icon": "glass",
    },
    "metal": {
        "title": "Metal",
        "description": "Metal waste includes aluminum cans, steel tins, foil, and scrap metal. Metals are highly recyclable and retain their properties through repeated recycling.",
        "disposal": "Rinse food cans and remove labels if possible. Crush cans to save space. Place metal items in the metal recycling bin.",
        "recycling": "Aluminum and steel are widely recycled. Recycling aluminum saves 95% of the energy needed to produce new aluminum from raw materials.",
        "color": "#64748b",
        "icon": "metal",
    },
    "organic": {
        "title": "Organic Waste",
        "description": "Organic waste includes food scraps, fruit peels, vegetable leftovers, and garden trimmings. It decomposes naturally and can be composted.",
        "disposal": "Place organic waste in a compost bin or designated organic waste container. Avoid mixing with recyclable or hazardous materials.",
        "recycling": "Composting organic waste produces nutrient-rich soil fertilizer. Many communities offer municipal composting programs.",
        "color": "#16a34a",
        "icon": "leaf",
    },
    "cardboard": {
        "title": "Cardboard",
        "description": "Cardboard waste includes shipping boxes, cereal boxes, and paper packaging. Corrugated cardboard is widely recyclable when kept clean and dry.",
        "disposal": "Flatten cardboard boxes to save space. Remove tape, labels, and staples. Place in the cardboard/paper recycling bin.",
        "recycling": "Cardboard can be recycled up to 7 times. Keep it dry — wet cardboard loses its recycling value.",
        "color": "#a16207",
        "icon": "box",
    },
    "e_waste": {
        "title": "E-Waste",
        "description": "Electronic waste includes old phones, chargers, circuit boards, batteries, and small electronic devices. E-waste contains hazardous materials and must be handled specially.",
        "disposal": "Do NOT throw e-waste in regular trash or recycling bins. Take it to a certified e-waste collection center or electronics retailer with a recycling program.",
        "recycling": "E-waste contains valuable metals (gold, copper, silver) that can be recovered. Always use certified e-waste recyclers to prevent environmental contamination.",
        "color": "#dc2626",
        "icon": "device",
    },
}

# --------------------------------------------------------------------------- #
# Model loading (lazy: load on first request so the app starts quickly)
# --------------------------------------------------------------------------- #

_model = None
_class_names = None


def get_model():
    """Load and cache the Keras model and class names."""
    global _model, _class_names

    if _model is not None and _class_names is not None:
        return _model, _class_names

    # Check that the model file exists.
    if not os.path.exists(MODEL_PATH):
        return None, None

    # Check that the class names file exists.
    if not os.path.exists(CLASS_NAMES_PATH):
        return None, None

    try:
        _model = tf.keras.models.load_model(MODEL_PATH)
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            _class_names = json.load(f)
        print("[INFO] Model and class names loaded successfully.")
        return _model, _class_names
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return None, None


# --------------------------------------------------------------------------- #
# Helper functions
# --------------------------------------------------------------------------- #

def allowed_file(filename):
    """Check if the uploaded file has an allowed extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(image_path):
    """
    Load an image, convert to RGB, resize to IMG_SIZE, and apply MobileNetV2
    preprocessing (scales pixel values to the [-1, 1] range expected by the
    pretrained base model). Returns a batched numpy array suitable for
    model.predict().

    IMPORTANT: This must match the preprocessing used in train_model.py,
    which also calls mobilenet_v2.preprocess_input() on the images.
    """
    img = Image.open(image_path)
    # Convert to RGB (handles RGBA and grayscale images).
    img = img.convert("RGB")
    img = img.resize(IMG_SIZE)

    # Convert to numpy array with float32 values.
    img_array = np.array(img, dtype=np.float32)

    # Apply MobileNetV2 preprocessing (scales to [-1, 1] range).
    img_array = preprocess_input(img_array)

    # Add batch dimension: (H, W, C) -> (1, H, W, C).
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #

@app.route("/")
def index():
    """Render the home page."""
    return render_template("index.html")


@app.route("/classify", methods=["GET"])
def classify_page():
    """Render the classification/upload page."""
    return render_template("classify.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Handle the uploaded image, run prediction, and render the result page.
    This is the main prediction endpoint.
    """
    # --- Validate that a file was uploaded --- #
    if "file" not in request.files:
        flash("No image was selected. Please choose an image file.")
        return redirect(url_for("classify_page"))

    file = request.files["file"]

    if file.filename == "":
        flash("No image was selected. Please choose an image file.")
        return redirect(url_for("classify_page"))

    if not allowed_file(file.filename):
        flash("Unsupported file type. Please upload a JPG, JPEG, PNG, or WEBP image.")
        return redirect(url_for("classify_page"))

    # --- Load the model --- #
    model, class_names = get_model()

    if model is None or class_names is None:
        flash("The AI model is not available. Please train the model first by running 'python train_model.py' with your dataset.")
        return redirect(url_for("classify_page"))

    # --- Save the uploaded image temporarily --- #
    filename = file.filename
    # Sanitize the filename — keep only the base name.
    filename = os.path.basename(filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    try:
        # --- Preprocess and predict --- #
        img_array = preprocess_image(filepath)

        predictions = model.predict(img_array, verbose=0)
        predicted_index = int(np.argmax(predictions[0]))
        confidence = float(np.max(predictions[0])) * 100

        # Map the index to the class name.
        predicted_class = class_names[predicted_index]

        # Get the waste info for this category (fallback if not in dict).
        info = WASTE_INFO.get(
            predicted_class.lower().replace(" ", "_"),
            WASTE_INFO.get(predicted_class.lower(), {
                "title": predicted_class.title(),
                "description": "No description available for this category.",
                "disposal": "Please follow your local waste management guidelines.",
                "recycling": "Consult your local recycling program for details.",
                "color": "#16a34a",
                "icon": "recycle",
            }),
        )

        # Build the top-3 predictions for display.
        top3_indices = np.argsort(predictions[0])[::-1][:3]
        top3 = []
        for idx in top3_indices:
            name = class_names[int(idx)]
            pct = float(predictions[0][int(idx)]) * 100
            top3.append({"name": name.title(), "confidence": round(pct, 1)})

        return render_template(
            "result.html",
            image_filename=filename,
            predicted_category=info["title"],
            confidence=round(confidence, 1),
            description=info["description"],
            disposal=info["disposal"],
            recycling=info["recycling"],
            color=info["color"],
            icon=info["icon"],
            top3=top3,
        )

    except UnidentifiedImageError:
        flash("The uploaded file could not be read as an image. It may be corrupted.")
        return redirect(url_for("classify_page"))
    except Exception as e:
        print(f"[ERROR] Prediction failed: {e}")
        flash("Something went wrong while processing the image. Please try again.")
        return redirect(url_for("classify_page"))


@app.route("/uploads/<filename>")
def serve_upload(filename):
    """Serve uploaded images so they can be displayed in the result page."""
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/about")
def about():
    """Render a simple about page."""
    return render_template("about.html")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    # Preload the model on startup so the first request is fast.
    print("[INFO] Starting Smart Waste Classification System...")
    print("[INFO] Checking for trained model...")
    m, cn = get_model()
    if m is None:
        print("[WARNING] No trained model found. The app will run but predictions will fail.")
        print("[WARNING] Please add a dataset to dataset/train/ and run 'python train_model.py'.")
    app.run(debug=True, host="0.0.0.0", port=5000)
