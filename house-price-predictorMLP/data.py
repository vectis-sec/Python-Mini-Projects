from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
import os

def cleanQuirks(data):
    data = data.dropna(subset=['Price'])
    data = data[data['Price'] > 0].drop_duplicates().reset_index(drop = True)
    
    targets = data['Price']
    inputs = data.drop(columns=['Price','Unnamed: 0'], errors = 'ignore')
    binary_cols = ['Resale','MaintenanceStaff','Gymnasium','SwimmingPool','LandscapedGardens','JoggingTrack','RainWaterHarvesting','IndoorGames','ShoppingMall','Intercom','SportsFacility','ATM','ClubHouse','School','24X7Security','PowerBackup','CarParking','StaffQuarter','Cafeteria','MultipurposeRoom','Hospital','WashingMachine','Gasconnection','AC','Wifi','Children\'splayarea','LiftAvailable','BED','VaastuCompliant','Microwave','GolfCourse','TV','DiningTable','Sofa','Wardrobe','Refrigerator']
    inputs[binary_cols] = inputs[binary_cols].replace(9, np.nan)
    return inputs, targets, binary_cols

def kFoldSplits(data):
    k=5
    rng = np.random.default_rng(42)
    folds = np.array_split(rng.permutation(len(data)),k)
    return folds

def collapse(X_train, X_val, min_count=10):
    counts = X_train['Location'].value_counts()
    common_locs = counts[counts >= min_count].index

    X_train['Location'] = X_train['Location'].where(
        X_train['Location'].isin(common_locs), 'Other'
    )
    X_val['Location'] = X_val['Location'].where(
        X_val['Location'].isin(common_locs), 'Other'
    )
    return X_train, X_val

def perFoldPreprocessing(X, y, folds, fold, num_cols, binary_cols, cat_cols, batch_size=128):
    val_idx = folds[fold]
    #Slice train and validation rows
    train_idx = np.concatenate([folds[j] for j in range(len(folds)) if j != fold])
    X_train = X.iloc[train_idx].copy()
    X_val = X.iloc[val_idx].copy()
    y_train = y.iloc[train_idx].copy()
    y_val = y.iloc[val_idx].copy()

    #Collapse rare neighborhoods (Location)
    X_train, X_val = collapse(X_train, X_val, min_count=10)

    #Impute missing values separately
    train_median = X_train[num_cols].median()

    X_train[num_cols] = X_train[num_cols].fillna(train_median)
    X_val[num_cols] = X_val[num_cols].fillna(train_median)
    train_mode = X_train[binary_cols].mode().iloc[0]

    X_train[binary_cols] = X_train[binary_cols].fillna(train_mode)
    X_val[binary_cols] = X_val[binary_cols].fillna(train_mode)

    X_train["Area"] = np.log1p(X_train["Area"])
    X_val["Area"] = np.log1p(X_val["Area"])

    #Standardize continuous columns only
    mu = X_train[num_cols].mean()
    sigma = X_train[num_cols].std().replace(0, 1.0)
    X_train[num_cols] = (X_train[num_cols] - mu) / sigma
    X_val[num_cols] = (X_val[num_cols] - mu) / sigma

    #One-hot encode categoricals and align columns
    X_train = pd.get_dummies(X_train, columns=cat_cols, dummy_na=True, dtype=float)
    X_val = pd.get_dummies(X_val, columns=cat_cols, dummy_na=True, dtype=float).reindex(columns=X_train.columns, fill_value=0.0)

    #Log-transform and center y
    y_tr_log = np.log(y_train.to_numpy(dtype=np.float32))
    y_va_log = np.log(y_val.to_numpy(dtype=np.float32))
    mean_log_y = float(y_tr_log.mean())
    y_tr_t = torch.tensor(y_tr_log - mean_log_y, dtype=torch.float32).reshape(-1,1)
    y_va_t = torch.tensor(y_va_log - mean_log_y, dtype=torch.float32).reshape(-1,1)

    #Convert features to float32 tensors
    X_tr_t = torch.tensor(X_train.to_numpy(dtype=np.float32), dtype=torch.float32)
    X_va_t = torch.tensor(X_val.to_numpy(dtype=np.float32), dtype=torch.float32)

    #Build the training DataLoader and return
    train_dataset = TensorDataset(X_tr_t, y_tr_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    return train_loader, X_va_t, y_va_t, mean_log_y
    
    
if __name__ == '__main__':
    data = pd.read_csv(Path('data') / 'merged_files.csv')
    print("Columns:", data.columns.tolist())

    X, y, binary_cols = cleanQuirks(data)
    folds = kFoldSplits(X)

    num_cols = ['Area', 'No. of Bedrooms']
    cat_cols = ['Location', 'City']

    train_loader, X_va_t, y_va_t, mean_log_y = perFoldPreprocessing(X, y, folds, fold=0, num_cols=num_cols, binary_cols=binary_cols, cat_cols=cat_cols)

    Xb, yb = next(iter(train_loader))
    print("Train batch:", Xb.shape, yb.shape, Xb.dtype)
    print("Val tensors:", X_va_t.shape, y_va_t.shape, X_va_t.dtype)
    print("All finite:", bool(torch.isfinite(Xb).all() and torch.isfinite(X_va_t).all()))
