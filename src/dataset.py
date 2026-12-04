import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import joblib
import os
from .config import WINDOW_SIZE, HORIZON, PROCESSED_DATA_DIR, RAW_DATA_DIR

class KneeDataset(Dataset):
    def __init__(self, sequences, targets):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)
        
    def __len__(self):
        return len(self.sequences)
        
    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]

def create_sequences(data, window_size=WINDOW_SIZE, horizon=HORIZON):
    sequences = []
    targets = []
    for i in range(len(data) - window_size - horizon + 1):
        seq = data[i:i+window_size]
        target = data[i+window_size:i+window_size+horizon]
        sequences.append(seq)
        targets.append(target)
    return np.array(sequences), np.array(targets)

def prepare_data(csv_path=os.path.join(RAW_DATA_DIR, 'gait.csv'), split='train', scaler_path=os.path.join(PROCESSED_DATA_DIR, 'scaler.pkl')):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{csv_path} not found.")
    
    print(f"Reading dataset for {split} split...")
    df = pd.read_csv(csv_path)
    
    # joint == 1 represents the knee based on angle magnitudes (0-65 deg)
    knee_data = df[df['joint'] == 1].sort_values(['subject', 'condition', 'replication', 'leg', 'time'])
    
    # Subject-based train/val/test split
    subjects = sorted(knee_data['subject'].unique())
    n = len(subjects)
    
    if n >= 3:
        train_subs = subjects[:int(0.7*n)]
        val_subs = subjects[int(0.7*n):int(0.85*n)]
        test_subs = subjects[int(0.85*n):]
    else:
        train_subs, val_subs, test_subs = subjects, subjects, subjects
        
    if split == 'train':
        slice_df = knee_data[knee_data['subject'].isin(train_subs)]
    elif split == 'val':
        slice_df = knee_data[knee_data['subject'].isin(val_subs)]
    else: # test
        slice_df = knee_data[knee_data['subject'].isin(test_subs)]
        
    if len(slice_df) < WINDOW_SIZE * 2:
        slice_df = knee_data
        
    data = slice_df['angle'].values.reshape(-1, 1)

    if split == 'train':
        scaler = MinMaxScaler(feature_range=(-1, 1))
        data_normalized = scaler.fit_transform(data)
        joblib.dump(scaler, scaler_path)
    else:
        if not os.path.exists(scaler_path):
            raise FileNotFoundError("Scaler not found. Train the model first.")
        scaler = joblib.load(scaler_path)
        data_normalized = scaler.transform(data)

    X, y = create_sequences(data_normalized, WINDOW_SIZE, HORIZON)
    return X, y, scaler

def get_dataloader(csv_path=os.path.join(RAW_DATA_DIR, 'gait.csv'), split='train', batch_size=32):
    X, y, _ = prepare_data(csv_path, split)
    dataset = KneeDataset(X, y)
    shuffle = True if split == 'train' else False
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
