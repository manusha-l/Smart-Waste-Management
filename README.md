# Smart Waste Classification System

A deep learning-based web application that classifies images of waste items into seven categories — Plastic, Paper, Glass, Metal, Organic Waste, Cardboard, and E-Waste — and provides disposal and recycling recommendations.

Built as a college-level CSE project using **TensorFlow/Keras**, **Flask**, and clean **HTML/CSS/JavaScript**.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Objectives](#2-objectives)
3. [Technologies Used](#3-technologies-used)
4. [Project Structure](#4-project-structure)
5. [Dataset Requirements](#5-dataset-requirements)
6. [Creating a Virtual Environment](#6-creating-a-virtual-environment)
7. [Installing Dependencies](#7-installing-dependencies)
8. [Training the Model](#8-training-the-model)
9. [Running the Flask Application](#9-running-the-flask-application)
10. [Opening in the Browser](#10-opening-in-the-browser)
11. [How the Prediction Pipeline Works](#11-how-the-prediction-pipeline-works)
12. [Possible Future Enhancements](#12-possible-future-enhancements)

---

## 1. Project Overview

The Smart Waste Classification System uses a **Convolutional Neural Network (CNN)** based on **transfer learning with MobileNetV2** to classify waste images. Users upload a photo of a waste item through a web interface, and the system:

- Identifies the waste category
- Shows a confidence percentage
- Provides a description of the waste type
- Recommends the proper disposal method
- Suggests recycling guidelines

The project is designed to be **beginner-friendly**, runs entirely locally in VS Code, and requires no paid cloud services.

---

## 2. Objectives

- Build a working deep learning image classifier for waste management
- Use transfer learning (MobileNetV2) for efficient training on a student's hardware
- Provide a clean, professional web interface for image upload and result display
- Educate users on proper waste disposal and recycling practices
- Create a project that is easy to understand, modify, and demonstrate

---

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.9+ | Programming language |
| TensorFlow / Keras | Deep learning framework |
| MobileNetV2 | Pretrained CNN for transfer learning |
| Flask | Web backend framework |
| HTML / CSS / JavaScript | Frontend |
| Pillow (PIL) | Image loading and preprocessing |
| NumPy | Numerical operations |
| OpenCV (optional) | Advanced image processing if needed |

---

## 4. Project Structure

```
Smart_Waste_Classification/
│
├── app.py                      # Flask backend (web server + prediction)
├── train_model.py              # Model training script (TensorFlow/Keras)
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── model/
│   ├── waste_model.keras       # Trained model (generated after training)
│   └── class_names.json        # Class names mapping (used by app.py)
│
├── dataset/
│   ├── README.md               # Instructions for adding your dataset
│   ├── train/                  # Training images (one subfolder per class)
│   └── validation/             # Validation images (optional)
│
├── uploads/                    # Temporarily stores uploaded images
│
├── templates/
│   ├── index.html              # Home page
│   ├── classify.html           # Image upload / classification page
│   ├── result.html             # Prediction result page
│   └── about.html              # About / project info page
│
└── static/
    ├── style.css               # All styling (environmental green/blue theme)
    └── script.js               # Upload page interactivity (drag-drop, preview)
```

---

## 5. Dataset Requirements

You need a set of labeled waste images organized into folders, **one folder per waste category**. The folder names become the class labels.

### Required Categories (7)

| Folder Name | Waste Type |
|---|---|
| `plastic` | Plastic bottles, containers, packaging |
| `paper` | Newspapers, office paper, paper bags |
| `glass` | Bottles, jars, glassware |
| `metal` | Aluminum cans, steel tins, foil |
| `organic` | Food scraps, fruit peels, garden trimmings |
| `cardboard` | Shipping boxes, cartons, cardboard packaging |
| `e_waste` | Phones, chargers, circuit boards, electronics |

### Directory Structure

**Option A — Train + Validation split (recommended):**

```
dataset/
├── train/
│   ├── plastic/       (100+ images)
│   ├── paper/
│   ├── glass/
│   ├── metal/
│   ├── organic/
│   ├── cardboard/
│   └── e_waste/
└── validation/
    ├── plastic/       (20-30 images)
    ├── paper/
    ├── glass/
    ├── metal/
    ├── organic/
    ├── cardboard/
    └── e_waste/
```

**Option B — Train only (automatic 80/20 split):**

If you don't have a separate validation directory, the training script will automatically hold out 20% of your training images for validation.

### Image Guidelines

- **Format**: JPG, JPEG, or PNG
- **Minimum**: ~100 images per category (more is better)
- **Recommended**: 300-500+ images per category for good accuracy
- **Variety**: Different angles, lighting conditions, and backgrounds

### Where to Find Datasets

1. **Kaggle — Garbage Classification**: https://www.kaggle.com/datasets/mostafaabla/garbage-classification
2. **TrashNet (GitHub)**: https://github.com/garythung/trashnet
3. **Google Dataset Search**: https://datasetsearch.research.google.com/
4. **Take your own photos** using your phone

> See `dataset/README.md` for more details.

---

## 6. Creating a Virtual Environment

A virtual environment keeps the project's dependencies separate from your system Python.

> **Important**: TensorFlow 2.16 requires **Python 3.9, 3.10, or 3.11**. Python 3.12+ is not supported. We recommend **Python 3.10** on Windows for best compatibility. Download it from https://www.python.org/downloads/

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` in your terminal prompt after activation.

---

## 7. Installing Dependencies

Make sure your virtual environment is activated, then run:

```bash
pip install -r requirements.txt
```

This installs Flask, TensorFlow, Pillow, NumPy, and OpenCV.

> **Note**: TensorFlow is a large package (~500 MB). Installation may take a few minutes.

---

## 8. Training the Model

### Step 1: Add Your Dataset

Place your waste images into the `dataset/train/` directory with one subfolder per category (see [Dataset Requirements](#5-dataset-requirements)).

### Step 2: Run the Training Script

```bash
python train_model.py
```

### What the Training Script Does

1. **Scans** `dataset/train/` and automatically detects class names from folder names
2. **Loads** all images, resizes them to 224×224 pixels
3. **Applies data augmentation** (random flips, rotations, zoom, contrast) to training images
4. **Normalizes** pixel values using MobileNetV2's preprocessing function
5. **Builds** a transfer-learning model on top of frozen MobileNetV2
6. **Phase 1 — Feature extraction**: Trains the new classification head (up to 15 epochs)
7. **Phase 2 — Fine-tuning**: Unfreezes the top 30 layers of MobileNetV2 and trains for 10 more epochs with a lower learning rate
8. **Evaluates** the model on the validation set and prints the accuracy
9. **Saves** the trained model to `model/waste_model.keras`
10. **Saves** class names to `model/class_names.json`

### Training Output Example

```
[INFO] Found 7 classes: ['cardboard', 'e_waste', 'glass', 'metal', 'organic', 'paper', 'plastic']
[INFO] Building transfer-learning model with MobileNetV2...
[INFO] Phase 1: Feature extraction training...
...
==================================================
  Validation Loss:     0.3421
  Validation Accuracy: 91.27%
==================================================
[INFO] Model saved to: model/waste_model.keras
[INFO] Class names saved to: model/class_names.json
```

> **Important**: The script reports the *actual* validation accuracy. It does not fake or hard-code any accuracy values.

### Training Tips

- **Use a GPU** if available (TensorFlow automatically detects CUDA GPUs)
- **More images per class** generally means higher accuracy
- **Balance your dataset** — try to have a similar number of images per category
- If accuracy is low, try increasing `EPOCHS` in `train_model.py`

---

## 9. Running the Flask Application

After training the model (or if you already have a trained model in `model/`), start the web app:

```bash
python app.py
```

You should see:

```
[INFO] Starting Smart Waste Classification System...
[INFO] Model and class names loaded successfully.
 * Running on http://0.0.0.0:5000
```

> If no model is found, the app still starts but predictions will show a friendly error message instructing you to train the model first.

---

## 10. Opening in the Browser

Once the Flask server is running, open your web browser and go to:

```
http://localhost:5000
```

### Using the Application

1. **Home Page** — Read the project description and click **"Start Classification"**
2. **Classification Page** — Drag & drop or browse to select a waste image, then click **"Classify Waste"**
3. **Result Page** — View the predicted category, confidence percentage, waste description, disposal method, and recycling suggestion
4. Click **"Classify Another Image"** to try again

---

## 11. How the Prediction Pipeline Works

Here is the full journey of an image from the frontend to the prediction result:

```
[Browser/Frontend]                    [Flask Backend]                    [AI Model]
      |                                      |                              |
      |  1. User selects an image            |                              |
      |  2. JavaScript shows a preview        |                              |
      |  3. User clicks "Classify Waste"      |                              |
      |                                      |                              |
      |  4. POST /predict (multipart/form)   |                              |
      |  ---- image file ---->               |                              |
      |                                      |                              |
      |                               5. Flask validates file extension    |
      |                               6. Flask saves image to uploads/     |
      |                               7. Flask loads the Keras model       |
      |                               8. Pillow opens the image            |
      |                               9. Convert to RGB                    |
      |                              10. Resize to 224×224                  |
      |                              11. Apply MobileNetV2 preprocessing    |
      |                                  (scales pixels to [-1, 1] range)  |
      |                              12. Add batch dimension (1,224,224,3) |
      |                                      |                              |
      |                                      |  13. model.predict(img)  --->|
      |                                      |  14. Returns probabilities   |
      |                                      |       for each class         |
      |                                      |  <---- predictions ----      |
      |                                      |                              |
      |                               15. argmax → predicted class index   |
      |                               16. max → confidence percentage      |
      |                               17. Look up class name from JSON     |
      |                               18. Look up waste info (disposal,    |
      |                                   recycling tips)                  |
      |                               19. Render result.html with all data |
      |                                      |                              |
      |  <---- HTML response ----            |                              |
      |                                      |                              |
      |  20. Browser displays:               |                              |
      |      - Uploaded image                |                              |
      |      - Predicted category            |                              |
      |      - Confidence %                  |                              |
      |      - Disposal recommendation       |                              |
      |      - Recycling suggestion          |                              |
```

### Summary in Words

1. The user uploads an image on the **classification page**
2. The browser sends the image to Flask via a **POST request**
3. Flask **validates** the file type (JPG, JPEG, PNG, WEBP) and saves it temporarily
4. Flask **preprocesses** the image: converts to RGB, resizes to 224×224, and applies MobileNetV2 preprocessing (scales pixels to the [-1, 1] range)
5. The preprocessed image is passed to the **trained Keras model** (`model.predict()`)
6. The model outputs a **probability for each waste category**
7. Flask picks the **highest probability** as the prediction and converts it to a confidence percentage
8. Flask looks up the **disposal method and recycling tips** for that category
9. The **result page** is rendered with the image, prediction, confidence, and recommendations
10. The user can click **"Classify Another Image"** to start over

---

## 12. Possible Future Enhancements

| Enhancement | Description |
|---|---|
| **More waste categories** | Add textiles, hazardous waste, construction waste, etc. |
| **Object detection** | Use YOLO or SSD to detect and classify multiple items in one image |
| **Mobile app** | Build a React Native or Flutter app for on-the-go classification |
| **Real-time camera** | Add live webcam feed classification using OpenCV |
| **Multi-language support** | Add translations for disposal instructions |
| **User feedback loop** | Let users correct wrong predictions to improve the dataset |
| **Cloud deployment** | Deploy on Render, Railway, or AWS for public access |
| **Batch classification** | Allow uploading multiple images at once |
| **Model comparison** | Compare MobileNetV2 with EfficientNet, ResNet, or custom CNN |
| **Confidence threshold** | Show a "low confidence" warning if the model is unsure |
| **Recycling locator** | Integrate with maps API to find nearby recycling centers |
| **Dataset augmentation** | Use more advanced augmentation (MixUp, CutMix) for better accuracy |

---

## Quick Start Summary

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your dataset to dataset/train/<category>/

# 4. Train the model
python train_model.py

# 5. Run the web app
python app.py

# 6. Open in browser
# http://localhost:5000
```

---

## License

This project is created for educational purposes as a college CSE project. Feel free to use and modify it for your own learning.
