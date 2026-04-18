import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import os
import glob
import joblib

# =========================
# 1. LOAD AND MERGE ALL AIGs
# =========================
all_merged_data = []

# Find all subfolders inside the 'data' directory
aig_folders = glob.glob("data/*/") 

for folder in aig_folders:
    cut_path = os.path.join(folder, "cut_delays.csv")
    node_path = os.path.join(folder, "node_embeddings.csv")
    
    # Skip if folder doesn't have both files
    if not (os.path.exists(cut_path) and os.path.exists(node_path)):
        continue
        
    # Load data for this specific AIG
    cuts = pd.read_csv(cut_path)
    nodes = pd.read_csv(node_path)
    
    # Remove dummy root row
    nodes = nodes.iloc[1:].reset_index(drop=True)
    
    # Merge locally
    merged = cuts.merge(nodes, left_on="root_idx", right_on="node_idx", how="left")
    
    # Drop structural IDs (they mean nothing across different AIGs)
    # Be sure to drop any l1_idx, l2_idx etc., if you aren't using them as features!
    columns_to_drop = ["node_idx", "cut_idx", "root_idx", "l1_idx", "l2_idx", "l3_idx", "l4_idx", "l5_idx"]
    merged = merged.drop(columns=columns_to_drop, errors="ignore")
    
    all_merged_data.append(merged)

# Concatenate all AIGs into one master DataFrame
data = pd.concat(all_merged_data, ignore_index=True)

print(f"Loaded {len(aig_folders)} AIGs. Total rows: {len(data)}")

# =========================
# 2. CREATE CLASSES (5 bins)
# =========================
# Lower delay = better → class 0 best

#If your dataset has a massive clump of identical values (for example, 50% of your data is exactly 2.0), 
# pd.qcut panics. It wants to put 25% of the data in Bin 1 and 25% in Bin 2. 
# But because 50% of the data is the exact same number, it tries to draw the boundary line 
# for Bin 1 and Bin 2 at the exact same value (2.0).

#Pandas won't allow a bin to start and end on the same number, 
# which is why you must use duplicates='drop' to tell it: 
# "If two boundaries land on the same number, just merge those bins together."
num_classes = 5
data["delay_class"] = pd.qcut(data["delay"], q=num_classes, labels=False, duplicates='drop')

num_classes = data["delay_class"].nunique()
print(f"Successfully binned data into {num_classes} classes.")

# Remove the truth table columns from your dataset before training so the model only learns from structural features.
columns_to_drop = ["canon_tt_0", "canon_tt_1"]
data = data.drop(columns=columns_to_drop, errors="ignore")

# Features & labels
X = data.drop(columns=["delay", "delay_class"])
y = data["delay_class"]
print(X.columns.tolist())

# =========================
# 3. NORMALIZATION
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

np.savetxt("scaler.txt", np.vstack([scaler.mean_, scaler.scale_]))

# =========================
# 4. TRAIN / TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# =========================
# 5. DATASET CLASS
# =========================
class CutDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y.values, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_dataset = CutDataset(X_train, y_train)
test_dataset = CutDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64)

# =========================
# 6. MODEL (MLP)
# =========================
class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.model(x)

model = MLP(X_train.shape[1])

# =========================
# 7. TRAINING SETUP
# =========================
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# =========================
# 8. TRAINING LOOP
# =========================
epochs = 25

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

# =========================
# 9. EVALUATION
# =========================
model.eval()
y_pred = []
y_true = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        outputs = model(X_batch)
        preds = torch.argmax(outputs, dim=1)

        y_pred.extend(preds.numpy())
        y_true.extend(y_batch.numpy())

# =========================
# 10. METRICS
# =========================
acc = accuracy_score(y_true, y_pred)

print("\n===== Classification Results =====")
print(f"Accuracy: {acc:.4f}\n")

print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(y_true, y_pred))

# =========================
# 11. SAVE MODEL & SCALER
# =========================

# Save the scaler
joblib.dump(scaler, "scaler.pkl")

# Save the PyTorch model weights (state_dict is the recommended way)
torch.save(model.state_dict(), "mlp_delay_model.pth")

# Save the number of input features and classes (optional, but highly recommended 
# so you don't have to hardcode them in script ABC)
config = {
    "input_dim": X_train.shape[1],
    "num_classes": num_classes
}
joblib.dump(config, "model_config.pkl")

print("Successfully saved model weights, scaler, and config!")

