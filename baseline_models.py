"""Four clean-training HAR baselines for standardized 128-by-6 windows."""

import numpy as np
import torch
from aeon.classification.convolution_based import MiniRocketClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import f1_score
from torch import nn

from har_data import ACTIVITY_IDS, CHANNELS


MODEL_NAMES = ("random_forest", "cnn_1d", "cnn_lstm", "minirocket")
DEEP_MODELS = ("cnn_1d", "cnn_lstm")
BATCH_SIZE = 128
MAX_EPOCHS = 20
PATIENCE = 5
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
RF_TREES = 300
MINIROCKET_KERNELS = 2016


def rf_features(windows):
    """Extract five time-domain statistics per channel after preprocessing."""
    return np.concatenate(
        [
            windows.mean(axis=1), windows.std(axis=1),
            windows.min(axis=1), windows.max(axis=1), np.square(windows).mean(axis=1),
        ],
        axis=1,
    )


def channels_first(windows):
    return np.ascontiguousarray(windows.transpose(0, 2, 1))


def fit_classical(name, windows, labels, seed, jobs):
    if name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=RF_TREES, random_state=seed, n_jobs=jobs,
        )
        return estimator.fit(rf_features(windows), labels)
    if name == "minirocket":
        estimator = MiniRocketClassifier(
            n_kernels=MINIROCKET_KERNELS,
            estimator=RidgeClassifier(alpha=1.0, solver="lsqr"),
            random_state=seed, n_jobs=jobs,
        )
        return estimator.fit(channels_first(windows), labels)
    raise ValueError(f"Unknown classical baseline: {name}")


class HARNetwork(nn.Module):
    """Share the convolutional encoder and compare pooling with an LSTM head."""

    def __init__(self, name):
        super().__init__()
        if name not in DEEP_MODELS:
            raise ValueError(f"Unknown neural baseline: {name}")

        self.encoder = nn.Sequential(
            nn.Conv1d(len(CHANNELS), 32, 7, padding=3),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 96, 3, padding=1),
            nn.BatchNorm1d(96), nn.ReLU(),
        )
        self.lstm = nn.LSTM(96, 64, batch_first=True) if name == "cnn_lstm" else None
        self.classifier = nn.Sequential(
            nn.Dropout(0.2), nn.Linear(64 if self.lstm is not None else 96, len(ACTIVITY_IDS)),
        )

    def forward(self, windows):
        encoded = self.encoder(windows.transpose(1, 2))
        if self.lstm is None:
            features = encoded.mean(dim=2)
        else:
            _, (hidden, _) = self.lstm(encoded.transpose(1, 2))
            features = hidden[-1]
        return self.classifier(features)


@torch.inference_mode()
def predict_neural(model, windows):
    model.eval()
    predictions = [model(batch).argmax(dim=1) + ACTIVITY_IDS[0]
                   for batch in windows.split(BATCH_SIZE)]
    return torch.cat(predictions).cpu().numpy()


def fit_neural(name, fit_values, fit_labels, val_values, val_labels, seed, device, max_epochs):
    torch.manual_seed(seed)
    model = HARNetwork(name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()
    inputs = torch.as_tensor(fit_values, device=device)
    targets = torch.as_tensor(fit_labels - ACTIVITY_IDS[0], device=device)
    validation = torch.as_tensor(val_values, device=device)

    best_score = float("-inf")
    best_epoch = 0
    best_state = None
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(inputs), device=device)
        total_loss = torch.zeros((), device=device)
        for batch in order.split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs[batch]), targets[batch])
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(batch)

        prediction = predict_neural(model, validation)
        score = f1_score(val_labels, prediction, labels=ACTIVITY_IDS,
                         average="macro", zero_division=0)
        history.append({
            "epoch": epoch, "train_loss": float(total_loss.item() / len(inputs)),
            "clean_validation_macro_f1": float(score),
        })
        if score > best_score:
            best_epoch, best_score = epoch, score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_state)
    return model, {"selected_epoch": best_epoch, "history": history}


def predict(name, model, windows, device):
    if name == "random_forest":
        return model.predict(rf_features(windows))
    if name == "minirocket":
        return model.predict(channels_first(windows))
    if name in DEEP_MODELS:
        return predict_neural(model, torch.as_tensor(windows, device=device))
    raise ValueError(f"Unknown baseline: {name}")
