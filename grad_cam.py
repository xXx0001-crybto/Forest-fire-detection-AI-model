import torch
import cv2
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms
from PIL import Image

def load_inference_model(model_path: str, device: torch.device):
    from model import IgnisMobileNet
    model = IgnisMobileNet(num_classes=1, freeze_features=False)
    # Load weights
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    return model

def process_image_and_get_cam(model, image_path_or_bytes, device):
    """
    Processes an image, gets the prediction, and generates a Grad-CAM heatmap.
    """
    if isinstance(image_path_or_bytes, str):
        img_pil = Image.open(image_path_or_bytes).convert("RGB")
    else:
        img_pil = Image.open(image_path_or_bytes).convert("RGB")

    # Resize exactly as in training
    img_pil_resized = img_pil.resize((224, 224))
    img_np = np.array(img_pil_resized) / 255.0  # Normalize to [0, 1] for Grad-CAM util

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    input_tensor = transform(img_pil_resized).unsqueeze(0).to(device)

    # Make Prediction
    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.sigmoid(output).item()
        # ImageFolder sorts labels alphabetically: 0='fire', 1='no_fire'.
        # Since BCE loss trains 1 towards positive prob, prob > 0.5 is no_fire
        prediction_label = "No Fire" if prob > 0.5 else "Fire"
        confidence = prob if prob > 0.5 else (1 - prob)

    # Determine confidence percentage
    confidence_pct = round(confidence * 100, 2)

    # Initialize Grad-CAM
    # For MobileNetV2, the target layer is typically the last convolutional block
    target_layers = [model.backbone.features[-1]]
    
    # We use ClassifierOutputTarget(0) since we only have 1 active class output for BCE
    cam = GradCAM(model=model, target_layers=target_layers)
    targets = [ClassifierOutputTarget(0)]
    
    # Generate CAM
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
    grayscale_cam = grayscale_cam[0, :]
    
    # Overlay heatmap on original image
    visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)
    
    # Convert numpy array back to PIL Image to return
    result_img = Image.fromarray(visualization)

    return prediction_label, confidence_pct, result_img
