import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import SleepHiT
from data import LifestyleLoader, UCDDataset

def train_loso(epochs=1, batch_size=32, fast_dev_run=True):
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
        
    print(f"Using device: {device}")
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    processed_dir = os.path.join(base_dir, "dataset", "processed")
    lifestyle_csv_path = os.path.join(base_dir, "dataset", "sleep-lifestyle", "Sleep_health_and_lifestyle_dataset.csv")
    models_dir = os.path.join(base_dir, "dataset", "saved_weights")
    os.makedirs(models_dir, exist_ok=True)
    
    lifestyle_loader = LifestyleLoader(lifestyle_csv_path)
    num_lifestyle_features = len(lifestyle_loader.features)
    
    pt_files = glob.glob(os.path.join(processed_dir, "*_processed.pt"))
    subjects = [os.path.basename(f).replace('_processed.pt', '') for f in pt_files]
    
    if not subjects:
        print(f"No processed data found in {processed_dir}. Run preprocess_pipeline.py first!")
        return

    print(f"Found {len(subjects)} subjects for LOSO validation.")
    
    fold_metrics = []
    best_overall_acc = 0.0
    
    for fold, test_subject in enumerate(subjects):
        print(f"\n{'='*40}")
        print(f"Fold {fold+1}/{len(subjects)} - Held-out Subject: {test_subject}")
        print(f"{'='*40}")
        
        train_dataset = UCDDataset(processed_dir, lifestyle_loader, target_subject=test_subject, is_training=True)
        test_dataset = UCDDataset(processed_dir, lifestyle_loader, target_subject=test_subject, is_training=False)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        if len(train_dataset) == 0 or len(test_dataset) == 0:
            print(f"Skipping {test_subject} due to missing valid tensor segments.")
            continue
            
        model = SleepHiT(num_lifestyle_features=num_lifestyle_features, freeze_ast=True)
        model.to(device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-4)
        
        for epoch in range(epochs):
            model.train()
            total_loss = 0
            
            for i, (audio, physio, lifestyle, labels) in enumerate(train_loader):
                audio, physio, lifestyle, labels = audio.to(device), physio.to(device), lifestyle.to(device), labels.to(device)
                
                optimizer.zero_grad()
                logits = model(audio, physio, lifestyle)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                
                if fast_dev_run and i % 5 == 0:
                    print(f"   Batch {i}/{len(train_loader)} | Loss: {loss.item():.4f}")
                
            avg_loss = total_loss / len(train_loader)
            print(f" Epoch {epoch+1}/{epochs} | Avg Loss: {avg_loss:.4f}")
            
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for audio, physio, lifestyle, labels in test_loader:
                audio, physio, lifestyle, labels = audio.to(device), physio.to(device), lifestyle.to(device), labels.to(device)
                
                logits = model(audio, physio, lifestyle)
                predictions = torch.argmax(logits, dim=1)
                
                correct += (predictions == labels).sum().item()
                total += labels.size(0)
                
        accuracy = (correct / total) * 100 if total > 0 else 0
        print(f" => Test Accuracy on {test_subject}: {accuracy:.2f}%")
        fold_metrics.append(accuracy)
        
        if accuracy > best_overall_acc:
            best_overall_acc = accuracy
            save_path = os.path.join(models_dir, "sleep_hit_best.pth")
            torch.save(model.state_dict(), save_path)
            print(f"   [!] New best model saved to {save_path}")
            
        if fast_dev_run:
            print("\n[Fast Dev Run] Breaking after 1 fold for quick review.")
            break
        
    if fold_metrics:
        avg_acc = sum(fold_metrics) / len(fold_metrics)
        print(f"\n{'='*40}")
        print(f"Overall Cross-Validation Accuracy: {avg_acc:.2f}%")
        print(f"{'='*40}")

if __name__ == "__main__":
    # Full clinical validation loop (25 folds)
    train_loso(epochs=5, batch_size=32, fast_dev_run=False)
