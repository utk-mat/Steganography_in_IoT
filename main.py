"""
Integrated Steganography-in-IoT pipeline
- loads an IoT CSV dataset (path configurable) or a local CSV
- optionally uses MNIST (if available locally) to generate payload messages
- creates stego samples by embedding multi-bit messages across multiple features
- supports several injection strategies and parameterization
- trains classifier(s): PyTorch MLP and RandomForest (sklearn), compares performance
- includes early stopping, model checkpointing
- computes metrics: accuracy, ROC-AUC, confusion matrix, classification report
- plots: ROC curve, confusion matrix heatmap, feature importances, t-SNE of latent features
- saves dataset and best models

Notes:
- This script is designed to run offline if dataset CSV is provided.
- If you want to use MNIST, ensure torchvision.datasets.MNIST is available and the dataset is present locally.
- Adjust `CONFIG` at the top for paths and parameters.

Author: Generated for user request
"""

import os
import sys
import random
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ML / DL
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve, auc)
from sklearn.manifold import TSNE

import matplotlib.pyplot as plt
import seaborn as sns

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# -----------------------------
# Configuration (edit as needed)
# -----------------------------
CONFIG = {
    # Dataset + output
    "dataset_csv": "users/utkarshbmathur/All_Project/Python_Projects/Steganography_in_IoT/RT_IOT2022.csv",
    "output_dir": "./stego_output",

    # Data split + training
    "test_size": 0.2,
    "batch_size": 64,
    "num_epochs": 30,
    "hidden_size": 256,       # keep if used elsewhere
    "mlp_hidden": 256,        # <--- NEW: hidden layer size for MLP
    "patience": 5,            # <--- NEW: for early stopping

    # Steganography injection
    "injection_features": [
        "fwd_pkts_payload.avg",
        "bwd_pkts_payload.avg"
    ],
    "magnitude": 0.5,
    "bits_per_sample": 1,
    "stego_fraction": 0.5,

    # Advanced options
    "use_mnist_message": False,
    "random_seed": 42,
    "early_stopping_patience": 5,
    "learning_rate": 0.001,

    # 🔥 Device selection
    "device": "cuda" if torch.cuda.is_available() else "cpu"   # <--- NEW
}



# -----------------------------
# Utilities
# -----------------------------

def ensure_output_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def safe_load_csv(path):
    if not path or not os.path.exists(path):
        candidate = 'iot.csv'
        if os.path.exists(candidate):
            path = candidate
        else:
            raise FileNotFoundError(f"No dataset found. Provide CSV path in CONFIG['dataset_csv'] or place 'iot.csv' in working dir.")
    df = pd.read_csv(path)
    return df


# -----------------------------
# Stego creation functions
# -----------------------------

def auto_select_features(df, k=8):
    # Choose numeric columns with largest variance as candidate carriers
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    variances = df[num_cols].var().sort_values(ascending=False)
    selected = variances.index.tolist()[:k]
    return selected


def generate_binary_messages(n_samples, bits_per_sample, source='rand', mnist_digits=None):
    # Return array shape (n_samples, bits_per_sample) of 0/1
    if source == 'mnist' and mnist_digits is not None:
        # Use MNIST digit value to create bits (e.g., binarize pixel sum mod 2 or use label)
        msgs = np.zeros((n_samples, bits_per_sample), dtype=int)
        for i in range(n_samples):
            label = int(mnist_digits[i % len(mnist_digits)])
            # simple encoding: repeat label's bits
            binstr = format(label % (1 << bits_per_sample), f'0{bits_per_sample}b')
            msgs[i] = np.array([int(b) for b in binstr])
        return msgs
    else:
        # random bits
        return np.random.randint(0, 2, size=(n_samples, bits_per_sample))


def inject_bits(df, feature_cols, binary_messages, magnitude=0.3, scaler=None):
    # df: dataframe of candidate samples (numeric)
    # feature_cols: list of columns to use for embedding; we will cycle across them
    # binary_messages: np.array (n_samples, bits_per_sample)
    X = df.copy().reset_index(drop=True)

    # scale if scaler provided
    if scaler is not None:
        X_scaled = pd.DataFrame(scaler.transform(X), columns=X.columns)
    else:
        X_scaled = X.copy()

    n_samples, bits_per_sample = binary_messages.shape
    n_features = len(feature_cols)

    # For each sample, modify a set of feature entries by +/- magnitude per bit
    for i in range(n_samples):
        for b in range(bits_per_sample):
            feat = feature_cols[(i * bits_per_sample + b) % n_features]
            bit = binary_messages[i, b]
            offset = magnitude if bit == 1 else -magnitude
            X_scaled.loc[i, feat] = X_scaled.loc[i, feat] + offset

    # inverse transform if scaler
    if scaler is not None:
        X_inj = pd.DataFrame(scaler.inverse_transform(X_scaled), columns=X.columns)
    else:
        X_inj = X_scaled

    return X_inj


# -----------------------------
# Model: PyTorch MLP
# -----------------------------
class StegoMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, dropout=0.4, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.BatchNorm1d(hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 4, num_classes)
        )

    def forward(self, x):
        return self.net(x)


# -----------------------------
# Training and evaluation
# -----------------------------

def train_mlp(X_train, y_train, X_val, y_val, config):
    device = config['device']
    input_dim = X_train.shape[1]
    model = StegoMLP(input_dim, hidden_dim=config['mlp_hidden']).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))
    train_loader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config['batch_size'], shuffle=False)

    best_loss = float('inf')
    patience_counter = 0
    best_state = None

    for epoch in range(config['num_epochs']):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device); yb = yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device); yb = yb.to(device)
                out = model(xb)
                val_loss += criterion(out, yb).item()
        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            best_state = model.state_dict()
            torch.save(best_state, os.path.join(config['output_dir'], 'best_mlp.pth'))
        else:
            patience_counter += 1
            if patience_counter >= config['patience']:
                print("Early stopping")
                break

    model.load_state_dict(best_state)
    return model


def evaluate_model(model, X_test, y_test, sklearn_rf=None):
    results = {}
    # PyTorch model
    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X_test, dtype=torch.float32).to(next(model.parameters()).device)
        logits = model(X_tensor).cpu().numpy()
        y_pred = np.argmax(logits, axis=1)
        y_scores = torch.softmax(torch.tensor(logits), dim=1).numpy()[:, 1]

    results['mlp'] = {
        'y_pred': y_pred,
        'y_scores': y_scores,
        'accuracy': accuracy_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_scores)
    }

    # RandomForest
    if sklearn_rf is not None:
        rf_pred = sklearn_rf.predict(X_test)
        rf_scores = sklearn_rf.predict_proba(X_test)[:, 1]
        results['rf'] = {
            'y_pred': rf_pred,
            'y_scores': rf_scores,
            'accuracy': accuracy_score(y_test, rf_pred),
            'roc_auc': roc_auc_score(y_test, rf_scores)
        }

    return results


# -----------------------------
# Plotting helpers
# -----------------------------

def plot_roc(y_true, y_score, label, out_path):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, lw=2, label=f'{label} (AUC = {roc_auc:.3f})')
    plt.plot([0,1], [0,1], linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_confusion(y_true, y_pred, labels, out_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.ylabel('True')
    plt.xlabel('Pred')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_tsne(X, y, out_path, n=500):
    # sample for speed
    n = min(n, X.shape[0])
    idx = np.random.choice(range(X.shape[0]), size=n, replace=False)
    Xs = X[idx]
    ys = y[idx]
    ts = TSNE(n_components=2, random_state=SEED)
    Z = ts.fit_transform(Xs)
    plt.figure(figsize=(6,5))
    sns.scatterplot(x=Z[:,0], y=Z[:,1], hue=ys, palette='deep', s=20)
    plt.title('t-SNE of Features')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# -----------------------------
# Main pipeline
# -----------------------------

def main(config):
    ensure_output_dir(config['output_dir'])

    # Load dataset
    print('Loading dataset...')
    df = safe_load_csv(config['dataset_csv'])
    print('Original shape:', df.shape)

    # Select numeric features
    if config['injection_features']:
        features = [c for c in config['injection_features'] if c in df.columns]
    else:
        features = auto_select_features(df, k=12)
    print('Using features for modeling/injection:', features)

    numeric_df = df[features].copy()
    numeric_df = numeric_df.fillna(0)

    # Prepare normal samples (we'll use a subset to keep runtime reasonable)
    n_total = len(numeric_df)
    n_stego = int(n_total * config['stego_fraction'])
    n_normal = n_stego  # balance

    # Shuffle
    numeric_df = numeric_df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    normal_samples = numeric_df.iloc[:n_normal].reset_index(drop=True).copy()
    candidate_for_stego = numeric_df.iloc[n_normal:n_normal+n_stego].reset_index(drop=True).copy()

    # Optionally use MNIST to generate messages
    mnist_digits = None
    if config['use_mnist']:
        try:
            from torchvision.datasets import MNIST
            mn = MNIST(root='./mnist_data', download=False)
            mnist_digits = [mn[i][1] for i in range(min(len(mn), config['mnist_samples']))]
            print('Loaded MNIST digits for message source.')
        except Exception as e:
            print('Could not load MNIST locally (ensure dataset is present). Falling back to random messages.', e)
            mnist_digits = None

    binary_messages = generate_binary_messages(n_stego, config['bits_per_sample'],
                                               source='mnist' if mnist_digits is not None else 'rand',
                                               mnist_digits=mnist_digits)

    # Scale candidate data for injection
    scaler_inject = StandardScaler()
    scaler_inject.fit(candidate_for_stego)

    # Decide injection features (subset of features to scatter bits across)
    injection_feats = features if len(features) <= 8 else features[:8]

    stego_samples = inject_bits(candidate_for_stego, injection_feats, binary_messages,
                                magnitude=config['magnitude'], scaler=scaler_inject)

    # Labels
    normal_labels = np.zeros(len(normal_samples), dtype=int)
    stego_labels = np.ones(len(stego_samples), dtype=int)

    X = pd.concat([normal_samples, stego_samples], ignore_index=True)
    y = np.concatenate([normal_labels, stego_labels])

    print('Combined dataset:', X.shape, 'Label counts:', np.bincount(y))

    # Save the dataset
    out_csv = os.path.join(config['output_dir'], 'stego_iot_dataset.csv')
    out_df = X.copy()
    out_df['stego_label'] = y
    out_df.to_csv(out_csv, index=False)
    print('Saved stego dataset to', out_csv)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    # Scale features for models
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # RandomForest baseline
    print('\nTraining RandomForest baseline...')
    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, class_weight='balanced')
    rf.fit(X_train_scaled, y_train)

    # Train MLP
    print('\nTraining MLP (PyTorch)...')
    model = train_mlp(X_train_scaled, y_train, X_test_scaled, y_test, config)

    # Evaluate
    print('\nEvaluating models...')
    results = evaluate_model(model, X_test_scaled, y_test, sklearn_rf=rf)
    print('MLP accuracy:', results['mlp']['accuracy'], 'AUC:', results['mlp']['roc_auc'])
    print('RF accuracy:', results['rf']['accuracy'], 'AUC:', results['rf']['roc_auc'])

    # Save models
    torch.save(model.state_dict(), os.path.join(config['output_dir'], 'final_mlp.pth'))
    import joblib
    joblib.dump(rf, os.path.join(config['output_dir'], 'rf_model.joblib'))
    joblib.dump(scaler, os.path.join(config['output_dir'], 'feature_scaler.joblib'))

    # Plots
    plot_roc(y_test, results['mlp']['y_scores'], 'MLP', os.path.join(config['output_dir'], 'roc_mlp.png'))
    plot_roc(y_test, results['rf']['y_scores'], 'RandomForest', os.path.join(config['output_dir'], 'roc_rf.png'))
    plot_confusion(y_test, results['mlp']['y_pred'], ['Normal','Stego'], os.path.join(config['output_dir'], 'cm_mlp.png'))

    # Feature importances from RF
    try:
        importances = rf.feature_importances_
        plt.figure(figsize=(8,4))
        sns.barplot(x=importances, y=X.columns)
        plt.title('RandomForest Feature Importances')
        plt.tight_layout()
        plt.savefig(os.path.join(config['output_dir'], 'rf_feature_importances.png'))
        plt.close()
    except Exception:
        pass

    # t-SNE visualization
    try:
        plot_tsne(np.vstack([X_train_scaled, X_test_scaled]), np.concatenate([y_train, y_test]), os.path.join(config['output_dir'], 'tsne.png'))
    except Exception as e:
        print('t-SNE failed:', e)

    # Print classification report for best model
    print('\nClassification report (MLP):')
    print(classification_report(y_test, results['mlp']['y_pred'], target_names=['Normal','Stego']))

    print('\nAll artifacts saved in', config['output_dir'])


if __name__ == '__main__':
    # Allow some CLI overrides
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, help='Path to IoT CSV dataset')
    parser.add_argument('--out', type=str, default=CONFIG['output_dir'])
    parser.add_argument('--mnist', action='store_true', help='Use MNIST as message source (requires local MNIST)')
    args = parser.parse_args()

    if args.csv:
        CONFIG['dataset_csv'] = args.csv
    CONFIG['output_dir'] = args.out
    CONFIG['use_mnist'] = args.mnist

    main(CONFIG)
