"""Train a small KAN-style classifier on SYNTHETIC wearable feature data.

Warning: this generated data is only for software integration/demo testing.
It is not the original PhysioNet data and scores cannot be treated as real
wearable/medical validation.
"""
import os
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from kan_numpy_model import KANClassifier

SEED = 42
N_PER_CLASS = 2000
FEATURES = [
    "HR_mean", "HR_std", "HR_min", "HR_max",
    "ACC_mag_mean", "ACC_mag_std", "ACC_mag_max", "ACC_mag_min",
    "ACC_energy", "ACC_jerk_std", "ACC_jerk_max", "ACC_SMA"
]
CLASSES = ["AEROBIC", "ANAEROBIC", "REST", "STRESS"]


def generate_synthetic_data():
    rng = np.random.default_rng(SEED)
    rows = []
    configs = {
        "REST":     dict(hr=72, hrsd=3.2, acc=59.0, accstd=1.1, jerk=18, jerkmax=105),
        "STRESS":   dict(hr=98, hrsd=6.5, acc=59.4, accstd=1.6, jerk=23, jerkmax=145),
        "AEROBIC":  dict(hr=123, hrsd=11.0, acc=61.3, accstd=4.4, jerk=46, jerkmax=360),
        "ANAEROBIC":dict(hr=143, hrsd=15.0, acc=62.2, accstd=6.2, jerk=62, jerkmax=500),
    }
    for label, c in configs.items():
        for _ in range(N_PER_CLASS):
            # Shared latent variability intentionally creates some overlap.
            intensity = rng.lognormal(mean=0.0, sigma=0.28)
            hr = rng.normal(c["hr"], {"REST":8, "STRESS":12, "AEROBIC":15, "ANAEROBIC":17}[label])
            hr = float(np.clip(hr, 42, 190))
            hrsd = float(np.clip(rng.normal(c["hrsd"], c["hrsd"] * 0.35 + 0.5), 0.2, 30))
            low_off = {"REST":8, "STRESS":12, "AEROBIC":20, "ANAEROBIC":25}[label]
            high_off = {"REST":10, "STRESS":15, "AEROBIC":22, "ANAEROBIC":27}[label]
            hr_min = max(35.0, hr - abs(rng.normal(low_off, low_off * 0.30)))
            hr_max = min(210.0, hr + abs(rng.normal(high_off, high_off * 0.30)))
            # Scaled accelerometer magnitude follows the scale used by this project.
            acc_mean = rng.normal(c["acc"], {"REST":0.8, "STRESS":1.0, "AEROBIC":1.6, "ANAEROBIC":2.1}[label])
            acc_std = float(np.clip(rng.normal(c["accstd"] * intensity, c["accstd"] * 0.32 + 0.2), 0.15, 16))
            acc_max = acc_mean + abs(rng.normal(
                {"REST":1.8, "STRESS":2.6, "AEROBIC":8.5, "ANAEROBIC":12.5}[label],
                {"REST":0.8, "STRESS":1.4, "AEROBIC":3.2, "ANAEROBIC":4.5}[label]
            )) * intensity
            acc_min = acc_mean - abs(rng.normal(
                {"REST":1.4, "STRESS":2.0, "AEROBIC":6.0, "ANAEROBIC":8.0}[label],
                {"REST":0.6, "STRESS":1.0, "AEROBIC":2.3, "ANAEROBIC":3.5}[label]
            )) * intensity
            # In current live feature extraction, ACC_SMA closely tracks ACC_mag_mean.
            acc_energy = acc_mean ** 2 + acc_std ** 2
            jerk_std = float(np.clip(rng.lognormal(np.log(c["jerk"]), 0.40) * intensity, 1, 250))
            jerk_max = float(np.clip(rng.lognormal(np.log(c["jerkmax"]), 0.45) * intensity, 15, 1200))
            rows.append([
                hr, hrsd, hr_min, hr_max, acc_mean, acc_std, acc_max, acc_min,
                acc_energy, jerk_std, jerk_max, acc_mean, label
            ])
    df = pd.DataFrame(rows, columns=FEATURES + ["state"])
    # Shuffling prevents class-ordered artifacts in saved data.
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return df


class TorchKAN(nn.Module):
    def __init__(self, n_in, n_hidden, n_classes, k1=13, k2=11):
        super().__init__()
        self.k1, self.k2 = k1, k2
        self.c1 = nn.Parameter(torch.randn(n_in, n_hidden, k1) * 0.05)
        self.b1 = nn.Parameter(torch.zeros(n_hidden))
        self.c2 = nn.Parameter(torch.randn(n_hidden, n_classes, k2) * 0.05)
        self.b2 = nn.Parameter(torch.zeros(n_classes))

    @staticmethod
    def basis(x, n_basis, lo, hi):
        x = torch.clamp(x, lo, hi)
        t = (x - lo) / (hi - lo) * (n_basis - 1)
        i0 = torch.floor(t).long()
        i1 = torch.clamp(i0 + 1, max=n_basis - 1)
        frac = (t - i0.float()).unsqueeze(-1)
        eye = torch.eye(n_basis, device=x.device, dtype=x.dtype)
        return F.one_hot(i0, n_basis).to(x.dtype) * (1 - frac) + F.one_hot(i1, n_basis).to(x.dtype) * frac

    def forward(self, x):
        b1 = self.basis(x, self.k1, -3.5, 3.5)
        h = torch.einsum("bik,ihk->bh", b1, self.c1) + self.b1
        h = torch.tanh(h)
        b2 = self.basis(h, self.k2, -1.0, 1.0)
        return torch.einsum("bhk,hck->bc", b2, self.c2) + self.b2


def train():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    df = generate_synthetic_data()
    df.to_csv("synthetic_wearable_4state.csv", index=False)
    X = df[FEATURES].to_numpy(dtype=np.float32)
    enc = LabelEncoder()
    y = enc.fit_transform(df["state"]).astype(np.int64)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    mean = X_train.mean(axis=0)
    scale = X_train.std(axis=0)
    scale[scale < 1e-8] = 1.0
    Xtr = ((X_train - mean) / scale).astype(np.float32)
    Xte = ((X_test - mean) / scale).astype(np.float32)

    model = TorchKAN(X.shape[1], 12, len(enc.classes_))
    opt = torch.optim.Adam(model.parameters(), lr=0.008, weight_decay=1e-4)
    tx = torch.from_numpy(Xtr)
    ty = torch.from_numpy(y_train)
    rng = np.random.default_rng(SEED)
    epochs = 140
    batch_size = 128
    model.train()
    for epoch in range(epochs):
        order = rng.permutation(len(tx))
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            logits = model(tx[ids])
            loss = F.cross_entropy(logits, ty[ids])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(Xte)).cpu().numpy()
    pred = logits.argmax(axis=1)
    acc = float(accuracy_score(y_test, pred))
    f1 = float(f1_score(y_test, pred, average="macro"))
    print("SYNTHETIC DATA ONLY — not real-world validation")
    print(f"Rows: {len(df)} | Features: {len(FEATURES)} | Classes: {list(enc.classes_)}")
    print(f"Held-out synthetic accuracy: {acc*100:.2f}%")
    print(f"Held-out synthetic macro F1: {f1*100:.2f}%")
    print(classification_report(y_test, pred, target_names=enc.classes_))
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y_test, pred))

    deployed = KANClassifier(
        x_mean=mean,
        x_scale=scale,
        coef1=model.c1.detach().cpu().numpy(),
        bias1=model.b1.detach().cpu().numpy(),
        coef2=model.c2.detach().cpu().numpy(),
        bias2=model.b2.detach().cpu().numpy()
    )
    # Validate deployed NumPy model against torch model on held-out examples.
    probabilities = deployed.predict_proba(X_test[:32])
    assert probabilities.shape == (32, len(enc.classes_))
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    with torch.no_grad():
        torch_probs = torch.softmax(model(torch.from_numpy(Xte[:32])), dim=1).cpu().numpy()
    if not np.allclose(probabilities, torch_probs, atol=1e-5):
        raise RuntimeError("NumPy inference does not match trained KAN probabilities")

    bundle = {
        "model": deployed,
        "label_encoder": enc,
        "feature_names": FEATURES,
        "class_names": list(enc.classes_),
        "accuracy": acc,
        "f1_score": f1,
        "model_type": "KAN-style spline network (NumPy inference)",
        "training_data": "synthetic-generated; not original PhysioNet dataset",
        "synthetic_data_only": True,
        "n_samples": int(len(df)),
        "random_state": SEED,
        "split": "stratified 80/20; random_state=42"
    }
    with open("trained_kan_synthetic_rpi5.pkl", "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    # Reload pickle in a fresh pickle round-trip and perform a prediction.
    with open("trained_kan_synthetic_rpi5.pkl", "rb") as f:
        check = pickle.load(f)
    p = check["model"].predict_proba(X_test[:4])
    assert p.shape == (4, len(enc.classes_)) and np.isfinite(p).all()
    print("Saved: trained_kan_synthetic_rpi5.pkl")
    print("Reload/prediction test: PASS")
    print("Saved training data: synthetic_wearable_4state.csv")


if __name__ == "__main__":
    train()
