"""Stage-three CNN, paired training corruptions and adaptive input handling."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import f1_score
from torch import nn

from baseline_models import BATCH_SIZE, HARNetwork, LEARNING_RATE, WEIGHT_DECAY
from har_data import ACTIVITY_IDS, CHANNELS, corrupt


@dataclass(frozen=True)
class Variant:
    with_mask: bool = True
    standardize: bool = True
    smooth: bool = True
    interpolate: bool = True


VARIANTS = {
    "A1": Variant(with_mask=False, smooth=False, interpolate=False),
    "A2": Variant(smooth=False, interpolate=False),
    "A3": Variant(),
    "A3_no_standardization": Variant(standardize=False),
    "A3_no_smoothing": Variant(smooth=False),
    "A3_no_interpolation": Variant(interpolate=False),
}

SMOOTH_WIDTH = 5
MIN_OBSERVED_TRIPLETS = 16
ROUGHNESS_QUANTILE = 0.95


def paired_mixture(values, conditions, fit_std, seed, clean_fraction):
    """Apply one condition per window with the remaining count split across three families."""
    rng = np.random.default_rng(seed)
    output = values.copy()
    missing = np.zeros(values.shape, dtype=bool)
    names = np.full(len(values), "clean", dtype="<U32")
    corrupt_indices = rng.permutation(len(values))[round(len(values) * clean_fraction):]
    families = ("gaussian", "missing_samples", "dropout")
    for kind, indices in zip(families, np.array_split(corrupt_indices, len(families)), strict=True):
        choices = [condition for condition in conditions if condition.kind == kind]
        for condition, group in zip(choices, np.array_split(indices, len(choices)), strict=True):
            if len(group):
                output[group], missing[group] = corrupt(
                    values[group], condition, fit_std, int(rng.integers(2**32)),
                )
                names[group] = condition.name
    return output, missing, names


def roughness(values, missing, fit_std):
    """RMS second difference of fully observed local triplets, in fit-scale units."""
    observed = ~missing
    triplets = observed[:, :-2] & observed[:, 1:-1] & observed[:, 2:]
    count = triplets.sum(axis=1)
    filled = np.where(observed, values, np.float32(0))
    second = np.diff(filled, n=2, axis=1) / np.where(fit_std > 0, fit_std, np.float32(1))
    squared = np.sum(np.square(second), where=triplets, axis=1)
    score = np.sqrt(squared / np.maximum(count, 1))
    return score, count >= MIN_OBSERVED_TRIPLETS


def interpolate_missing(values, missing, means):
    """Interpolate internal gaps, extend observed edges, and mean-fill absent axes."""
    positions = np.arange(values.shape[1])[None, :, None]
    before = np.maximum.accumulate(np.where(missing, -1, positions), axis=1)
    after = np.minimum.accumulate(np.where(missing, values.shape[1], positions)[:, ::-1], axis=1)[:, ::-1]
    left = np.take_along_axis(values, np.maximum(before, 0), axis=1)
    right = np.take_along_axis(values, np.minimum(after, values.shape[1] - 1), axis=1)
    weight = (positions - before) / np.maximum(after - before, 1)
    filled = np.where(
        before < 0, right, np.where(after == values.shape[1], left, left + weight * (right - left)),
    )
    filled = np.where((before < 0) & (after == values.shape[1]), means, filled)
    return np.where(missing, filled, values).astype(np.float32)


@dataclass(frozen=True)
class InputPreparation:
    standardizer: object
    cutoffs: np.ndarray

    @classmethod
    def fit(cls, values, standardizer):
        scores, _ = roughness(values, np.zeros(values.shape, dtype=bool), standardizer.std)
        return cls(standardizer, np.quantile(scores, ROUGHNESS_QUANTILE, axis=0))

    def smoothing_flags(self, values, missing):
        scores, sufficient = roughness(values, missing, self.standardizer.std)
        return sufficient & (scores > self.cutoffs)

    def transform(self, values, missing, variant):
        if variant.interpolate:
            filled = interpolate_missing(values, missing, self.standardizer.mean)
        else:
            filled = np.where(missing, self.standardizer.mean, values)
        if variant.smooth:
            flags = self.smoothing_flags(values, missing)
            smoothed = uniform_filter1d(filled, size=SMOOTH_WIDTH, mode="nearest", axis=1)
            filled = np.where(flags[:, None, :], smoothed, filled)
        if variant.standardize:
            filled = self.standardizer.transform(filled, np.zeros_like(missing))
        mask = missing if variant.with_mask else np.zeros_like(missing)
        return np.concatenate((filled, mask.astype(np.float32)), axis=2)


class AugmentedCNN(HARNetwork):
    """Preserve stage-two CNN initialization and add zero-initialized mask weights."""

    def __init__(self):
        super().__init__("cnn_1d")
        original = self.encoder[0]
        with torch.random.fork_rng(devices=[]):
            expanded = nn.Conv1d(2 * len(CHANNELS), original.out_channels, 7, padding=3)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:, :len(CHANNELS)].copy_(original.weight)
            expanded.bias.copy_(original.bias)
        self.encoder[0] = expanded


@torch.inference_mode()
def logits_for(model, inputs, device):
    model.eval()
    values = torch.as_tensor(inputs, device=device)
    return torch.cat([model(batch) for batch in values.split(BATCH_SIZE)]).cpu().numpy()


def train_variant(preparation, variant, fit, validation, clean_val, conditions, device, seed, epochs):
    torch.manual_seed(seed)
    model = AugmentedCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()
    targets = torch.as_tensor(fit.activity_ids - ACTIVITY_IDS[0], device=device)
    training_rng = np.random.default_rng(seed)
    history = []
    best_score = -1.0
    best_state = None
    best_epoch = None
    for epoch in range(1, epochs + 1):
        values, missing, _ = paired_mixture(
            fit.values, conditions, preparation.standardizer.std, int(training_rng.integers(2**32)), 0.5,
        )
        inputs = torch.as_tensor(preparation.transform(values, missing, variant), device=device)
        order = torch.randperm(len(inputs), device=device)
        model.train()
        total_loss = torch.zeros((), device=device)
        for batch in order.split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs[batch]), targets[batch])
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(batch)

        predicted = logits_for(model, clean_val, device).argmax(axis=1) + ACTIVITY_IDS[0]
        score = f1_score(validation.activity_ids, predicted, labels=ACTIVITY_IDS,
                         average="macro", zero_division=0)
        history.append({"epoch": epoch, "clean_validation_macro_f1": float(score),
                        "train_loss": float(total_loss.item() / len(inputs))})
        if score > best_score:
            best_epoch, best_score = epoch, score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, {"selected_epoch": best_epoch, "history": history}
