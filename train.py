import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from model import STGCN_Model

# --- CONFIGURATION ---
DATA_DIR = r"D:\PROJECT\Pose_Correction\processed_data"
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EPOCHS = 50 # Paper mentions convergence around 45 epochs
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class PoseDataset(Dataset):
    def __init__(self, file_paths, labels):
        self.file_paths = file_paths
        self.labels = labels

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        # Load .npy file
        # Expected shape: (C, T, V, M)
        data = np.load(self.file_paths[idx])
        # Convert to float32 tensor
        data = torch.tensor(data, dtype=torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return data, label

def load_dataset(root_dir):
    file_paths = []
    labels = []
    
    # Structure: root/Ex1/correct/*.npy
    # Iterate over all exercises
    for ex_folder in os.listdir(root_dir):
        ex_path = os.path.join(root_dir, ex_folder)
        if not os.path.isdir(ex_path): continue
            
        # Iterate over labels (correct/incorrect)
        for label_str in ['correct', 'incorrect']:
            label_path = os.path.join(ex_path, label_str)
            if not os.path.isdir(label_path): continue
                
            # Class mapping: correct=1, incorrect=0
            # Paper uses binary classification for correctness
            label_int = 1 if label_str == 'correct' else 0
            
            files = glob.glob(os.path.join(label_path, "*.npy"))
            for f in files:
                file_paths.append(f)
                labels.append(label_int)
                
    return file_paths, labels

def main():
    print(f"Using device: {DEVICE}")
    
    # 1. Prepare Data
    files, labels = load_dataset(DATA_DIR)
    
    if len(files) == 0:
        print("No data found! Check your processed_data folder.")
        return

    # Split 80% Train, 20% Test (Section X-A of paper)
    train_files, test_files, train_labels, test_labels = train_test_split(
        files, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    train_dataset = PoseDataset(train_files, train_labels)
    test_dataset = PoseDataset(test_files, test_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"Data Loaded: {len(train_dataset)} Training, {len(test_dataset)} Testing samples.")

    # 2. Initialize Model
    # Paper uses Adam optimizer (1e-3) and Cross Entropy Loss
    model = STGCN_Model(num_classes=2, in_channels=3).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    best_acc = 0.0

    # 3. Training Loop
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for data, targets in loop:
            data, targets = data.to(DEVICE), targets.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            
            loop.set_postfix(loss=loss.item())

        train_acc = 100 * correct / total
        
        # 4. Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for data, targets in test_loader:
                data, targets = data.to(DEVICE), targets.to(DEVICE)
                outputs = model(data)
                _, predicted = torch.max(outputs.data, 1)
                val_total += targets.size(0)
                val_correct += (predicted == targets).sum().item()
        
        val_acc = 100 * val_correct / val_total
        print(f"Epoch {epoch+1} -> Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%")
        
        # Save Best Model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_stgcn.pth")
            print(">>> New Best Model Saved!")

    print("Training Complete.")

if __name__ == "__main__":
    main()