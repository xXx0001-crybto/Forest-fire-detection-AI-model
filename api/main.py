import os
import sys
import io
import base64
import torch
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

# Ensure parent directory is in path to import from sibling files
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grad_cam import load_inference_model, process_image_and_get_cam

app = FastAPI(title="IgnisVision API")

# Setup Template Rendering
templates = Jinja2Templates(directory=os.path.join(os.path.dirname(__file__), "templates"))

# Global model variables
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "best_model.pth")

@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        print("Loading Pre-trained Model...")
        model = load_inference_model(MODEL_PATH, device)
    else:
        print(f"Warning: Model not found at {MODEL_PATH}. Prediction endpoints will fail. Train the model first!")

@app.get("/", response_class=HTMLResponse)
async def serve_ui(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        return {"error": "Model not trained or not found. Please run train.py first."}

    # Read image bytes
    contents = await file.read()
    image_bytes = io.BytesIO(contents)
    
    # Process image, get predictions and heatmap
    prediction_label, confidence_pct, heatmap_img = process_image_and_get_cam(model, image_bytes, device)

    # Encode Heatmap Image to Base64 to return in JSON
    buffered = io.BytesIO()
    heatmap_img.save(buffered, format="JPEG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")

    return {
        "prediction": prediction_label,
        "confidence": confidence_pct,
        "heatmap": img_str
    }
