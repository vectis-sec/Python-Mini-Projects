# House Price Predictor (Plain PyTorch Baseline)

A from-scratch linear regression baseline built in plain PyTorch (`nn.Module`, `TensorDataset`, `DataLoader`) without high-level wrappers.

## Setup & Run
```bash
cd house-price-predictor
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# Linux / macOS / WSL: source venv/bin/activate
pip install -r requirements.txt
python baseline.py
