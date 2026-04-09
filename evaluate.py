import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from dataset import get_data_loaders
from model import IgnisMobileNet
from tqdm import tqdm

def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on device: {device}")
    
    model_path = os.path.join("models", "best_model.pth")
    if not os.path.exists(model_path):
        print("Model not found! Train the model first.")
        return

    # Load Model
    model = IgnisMobileNet(num_classes=1, freeze_features=False)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    # Load Data (we only need the validation loader for metrics)
    _, val_loader, classes = get_data_loaders(data_dir="data", batch_size=32)
    
    all_preds = []
    all_labels = []

    print("Running evaluation on the validation set...")
    with torch.no_grad():
        for inputs, labels in tqdm(val_loader, desc="Evaluating"):
            inputs = inputs.to(device)
            labels = labels.to(device).float()
            
            outputs = model(inputs)
            prob = torch.sigmoid(outputs).squeeze()
            
            if prob.dim() == 0:
                prob = prob.unsqueeze(0)
                
            preds = (prob > 0.5).float()
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # 1. Classification Report (Precision, Recall, F1-Score)
    print("\n" + "="*50)
    print("CLASSIFICATION REPORT")
    print("="*50)
    print(classification_report(all_labels, all_preds, target_names=["Fire", "No Fire"]))
    print("="*50)

    # 2. Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # 3. Plotting the Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', 
                xticklabels=["Fire", "No Fire"], 
                yticklabels=["Fire", "No Fire"])
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.title('IgnisVision Confusion Matrix')
    
    plot_path = "confusion_matrix.png"
    plt.savefig(plot_path)
    print(f"\nSaved Confusion Matrix plot to '{plot_path}'")
    plt.close()

if __name__ == "__main__":
    evaluate_model()
