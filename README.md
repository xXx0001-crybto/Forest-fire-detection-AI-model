# 🔥 IgnisVision: Real-Time Forest Fire Detection

IgnisVision is a deep learning computer vision pipeline designed to detect forest fires in real-time. It leverages **Transfer Learning (MobileNetV2)** via PyTorch for fast, efficient binary classification, and utilizes **Grad-CAM (Gradient-weighted Class Activation Mapping)** to provide visual explainability of the model's predictions. The project is wrapped in a **FastAPI** backend with an intuitive HTML/JS user interface.

>**Note for the Professor / Evaluator:**
> This repository already contains a fully pre-trained model file (`models/best_model.pth`). **You do not need to download the Kaggle dataset or retrain the model.** You can simply install the dependencies and launch the server immediately to evaluate the Grad-CAM web UI! Jump directly to the **"Quick Start for Evaluators"** section below.

---

## 🌟 Key Features
- **Efficient Architecture**: Uses `MobileNetV2` fine-tuned with a custom Dense + Dropout classifier head.
- **Automated Augmentations**: The PyTorch DataLoader implements random rotations, color jittering, and horizontal flipping to prevent overfitting.
- **Training Optimizations**: Includes a robust training loop with loss tracking, accuracy metrics, and **Early Stopping** to capture the best model weights dynamically.
- **Visual Explainability**: The `pytorch-grad-cam` library intercepts the final convolutional layer to generate highly localized heatmaps (showing exactly *where* the model sees the fire).
- **FastAPI UI**: A local web server architecture to upload images and seamlessly view the model's heatmap overlays.

---

## 🚀 Quick Start for Evaluators

**1. Create a Virtual Environment (Optional but Recommended)**
```bash
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Mac/Linux
```

**2. Install Dependencies**
```bash
pip install -r requirements.txt
```

**3. Launch the Web Interface**
Since the `best_model.pth` is already saved in the repository, you can skip the training script and immediately launch the background server:
```bash
uvicorn api.main:app --reload
```

**4. Detect Fires!**
Open your web browser and navigate to:
```text
http://127.0.0.1:8000
```
Upload an image of a forest or fire. The API will process it through the pre-trained Inference Engine, generate a colored Grad-CAM heatmap mask on top of the original image, and render it in your browser along with the confidence score!

---

## ⚙️ For Developers: Retraining the Model

If you wish to download the raw data and train the weights from scratch:

**1. Setup Data:** Extract the Kaggle dataset so images sit inside `data/train` and `data/val` folders. 
**2. Train the Model:**
Run the training loop:
```bash
python train.py
```
> *The model will iterate over the dataset until it hits the early stopping criteria, and save the new best weights to `models/best_model.pth`.*
