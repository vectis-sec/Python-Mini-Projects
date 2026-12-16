import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import os

#Fix reproducibility for weight initialization
torch.manual_seed(42)

#The Model
class LinearRegression(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.net = nn.Linear(in_features, 1)
        nn.init.normal_(self.net.weight, std=0.01)
        nn.init.zeros_(self.net.bias)

    def forward(self, X):
        return self.net(X)


os.makedirs('data', exist_ok=True)
data = pd.read_csv(os.path.join('data','House Price Prediction Dataset.csv'))
targets = data['Price']
inputs = data.drop(columns=['Price','Id'])

#One-hot encodes categorical text columns
inputs = pd.get_dummies(inputs, dummy_na=True, dtype=float)

#Shuffling row indices reproducibly and split 80% train / 20% val
np.random.seed(42)
indices = np.random.permutation(len(inputs))
split_idx = int(0.8 * len(inputs))

train_idx, val_idx = indices[:split_idx], indices[split_idx:]

X_train = inputs.iloc[train_idx].copy()
y_train = targets.iloc[train_idx].copy()
X_val = inputs.iloc[val_idx].copy()
y_val = targets.iloc[val_idx].copy()

#Impute missing values using ONLY X_train's means
train_means = X_train.mean(numeric_only=True)
X_train = X_train.fillna(train_means)
X_val = X_val.fillna(train_means)

#Standardizing numeric columns using ONLY X_train's mean & std
num_cols = ['Area', 'Bedrooms', 'Bathrooms', 'Floors', 'YearBuilt']
mu = X_train[num_cols].mean()
sigma = X_train[num_cols].std()
X_train[num_cols] = (X_train[num_cols] - mu) / sigma
X_val[num_cols] = (X_val[num_cols] - mu) / sigma

#Convert features to float32 tensors
X_train_t = torch.tensor(X_train.to_numpy(dtype='float32'))
X_val_t = torch.tensor(X_val.to_numpy(dtype='float32'))

#Convert targets to float32 column tensors (N, 1) and take the natural log
y_train_t = torch.log(torch.tensor(y_train.to_numpy(dtype='float32'))).reshape(-1,1)
y_val_t = torch.log(torch.tensor(y_val.to_numpy(dtype='float32'))).reshape(-1,1)

#Group training data into small shuffled minibatches(32 houses)
train_dataset = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

in_features = X_train_t.shape[1]
model = LinearRegression(in_features)

#The Loss Function
loss_fn = nn.MSELoss()

#The Optimizer
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

#The Training Loop
num_epochs=50
train_losses=[]
val_losses=[]

for epoch in range(num_epochs):
    model.train()
    batch_loss_sum = 0.0
    num_batches = 0
    for Xb, yb in train_loader:
        y_hat = model(Xb)
        loss = loss_fn(y_hat, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        batch_loss_sum += loss.item()
        num_batches += 1
    avg_train_loss = batch_loss_sum / num_batches
    train_losses.append(avg_train_loss)

    # --- Validation Phase ---
    model.eval()
    with torch.no_grad():
        val_preds = model(X_val_t)
        val_loss = loss_fn(val_preds, y_val_t).item()
        val_losses.append(val_loss)

    if (epoch + 1) % 10 == 0 or epoch == 0:
        val_log_rmse = val_loss ** 0.5
        print(f"Epoch {epoch+1:02d}/{num_epochs} | Train MSE: {avg_train_loss:.4f} | Val MSE: {val_loss:.4f} | Val Log-RMSE: {val_log_rmse:.4f}")

# --- Sample Real-Price Predictions vs Actual ---
model.eval()
with torch.no_grad():
    sample_preds = torch.exp(model(X_val_t[:5])).squeeze()
    sample_actual = torch.exp(y_val_t[:5]).squeeze()

print("\nFirst 5 Validation Houses (Predicted vs Actual Price):")
for pred, actual in zip(sample_preds, sample_actual):
    print(f"Predicted: {pred.item():10.2f} | Actual: {actual.item():10.2f}")

# --- Plot Loss Curves ---
plt.figure(figsize=(8, 4))
plt.plot(range(1, num_epochs + 1), train_losses, label='Train Log-MSE')
plt.plot(range(1, num_epochs + 1), val_losses, label='Val Log-MSE')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss (log scale)')
plt.yscale('log')
plt.legend()
plt.title('Linear Regression Baseline Convergence')
plt.tight_layout()
plt.show()
