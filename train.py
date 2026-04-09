import os
import torch
import torch.nn as nn
import torch.optim as optim
from dataset import get_data_loaders
from model import IgnisMobileNet
from tqdm import tqdm

def train_model(data_dir: str, epochs: int = 20, batch_size: int = 32, patience: int = 5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    try:
        train_loader, val_loader, classes = get_data_loaders(data_dir, batch_size)
    except FileNotFoundError as e:
        print(f"Data loading failed: {e}")
        return

    print(f"Classes found: {classes}")
    
    # We use num_classes=1 for Binary Classification with BCEWithLogitsLoss
    model = IgnisMobileNet(num_classes=1, freeze_features=True).to(device)
    
    # Use BCEWithLogitsLoss instead of BCELoss (it combines Sigmoid + BCE for stability)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    best_val_loss = float('inf')
    early_stop_counter = 0
    save_path = "models/best_model.pth"

    for epoch in range(epochs):
        # --- Training Phase ---
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for inputs, labels in train_bar:
            inputs = inputs.to(device)
            # Binary labels require float type
            labels = labels.to(device).float().unsqueeze(1)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            # Sigmoid is applied here just to get the prediction (threshold 0.5)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            train_bar.set_postfix({'loss': running_loss/total, 'acc': correct/total})

        # --- Validation Phase ---
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")
            for inputs, labels in val_bar:
                inputs = inputs.to(device)
                labels = labels.to(device).float().unsqueeze(1)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                preds = (torch.sigmoid(outputs) > 0.5).float()
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                
                val_bar.set_postfix({'loss': val_loss/val_total, 'acc': val_correct/val_total})
        
        avg_val_loss = val_loss/len(val_loader)
        print(f"Validation Loss: {avg_val_loss:.4f} | Validation Acc: {(val_correct/val_total):.4f}")
        
        # --- Early Stopping ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            early_stop_counter = 0
            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"[*] Improved! Model saved to {save_path}")
        else:
            early_stop_counter += 1
            print(f"No improvement. Early Stop Counter: {early_stop_counter}/{patience}")
            if early_stop_counter >= patience:
                print("Early stopping triggered! Training halted.")
                break

if __name__ == "__main__":
    # Ensure this points to the right local absolute/relative path
    # Assuming user placed dataset in c:\Users\ridha\LLM_project\ignis_vision\data\
    train_model(data_dir="data", epochs=20)
