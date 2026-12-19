"""Load UCI HAR and build shared model inputs for clean and corrupted windows."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np


STEPS = 128
SAMPLE_RATE = 50
CHANNELS = ("total_acc_x", "total_acc_y", "total_acc_z",
            "body_gyro_x", "body_gyro_y", "body_gyro_z")
ACTIVITY_IDS = tuple(range(1, 7))


@dataclass(frozen=True)
class Windows:
    values: np.ndarray
    activity_ids: np.ndarray
    subject_ids: np.ndarray
    window_ids: np.ndarray
    activity_names: dict[int, str]

    def for_subjects(self, subjects: list[int]) -> "Windows":
        selected = np.isin(self.subject_ids, subjects)
        return Windows(
            self.values[selected],
            self.activity_ids[selected],
            self.subject_ids[selected],
            self.window_ids[selected],
            self.activity_names,
        )


def _read_table(archive, path, *, dtype, ndmin):
    with archive.open(path) as data:
        return np.loadtxt(data, dtype=dtype, ndmin=ndmin)


def load_official_split(archive_path: Path, partition: str) -> Windows:
    """Read one official split directly from the two nested UCI zip archives."""
    if partition not in ("train", "test"):
        raise ValueError(f"Unknown official split: {partition}")
    expected_rows = {"train": 7352, "test": 2947}[partition]
    root = "UCI HAR Dataset"
    group = f"{root}/{partition}"

    with ZipFile(archive_path) as outer:
        dataset_zip = outer.read("UCI HAR Dataset.zip")
    with ZipFile(BytesIO(dataset_zip)) as archive:
        channel_values = [
            _read_table(
                archive, f"{group}/Inertial Signals/{name}_{partition}.txt",
                dtype=np.float32, ndmin=2,
            )
            for name in CHANNELS
        ]
        activity_ids = _read_table(
            archive, f"{group}/y_{partition}.txt", dtype=np.int64, ndmin=1,
        )
        subject_ids = _read_table(
            archive, f"{group}/subject_{partition}.txt", dtype=np.int64, ndmin=1,
        )
        activity_names = {}
        for line in archive.read(f"{root}/activity_labels.txt").decode("ascii").splitlines():
            activity, name = line.split(maxsplit=1)
            activity_names[int(activity)] = name

    values = np.stack(channel_values, axis=-1)
    if values.shape != (expected_rows, STEPS, len(CHANNELS)):
        raise ValueError(f"Unexpected signal shape in {partition}: {values.shape}")
    if activity_ids.shape != (expected_rows,) or subject_ids.shape != (expected_rows,):
        raise ValueError(f"Signal, label, and subject row counts differ in {partition}")
    if set(activity_names) != set(ACTIVITY_IDS) or set(activity_ids) != set(ACTIVITY_IDS):
        raise ValueError(f"Unexpected activity labels in {partition}")
    if not np.isfinite(values).all():
        raise ValueError(f"The official {partition} signals contain nonfinite values")

    window_ids = np.array([f"{partition}:{row:05d}" for row in range(1, expected_rows + 1)])
    return Windows(values, activity_ids, subject_ids, window_ids, activity_names)


def split_training_windows(windows: Windows, groups: dict[str, list[int]]) -> dict[str, Windows]:
    """Apply the recorded subject split to the official training windows."""
    sizes = {"fit": 15, "validation": 3, "calibration": 3}
    if set(groups) != set(sizes) or any(len(groups[name]) != size for name, size in sizes.items()):
        raise ValueError("Expected fit/validation/calibration groups with 15/3/3 subjects")
    all_subjects = [subject for name in sizes for subject in groups[name]]
    if len(set(all_subjects)) != len(all_subjects) or set(all_subjects) != set(windows.subject_ids):
        raise ValueError("The groups must partition the official training subjects exactly once")

    result = {name: windows.for_subjects(groups[name]) for name in sizes}
    for name, group in result.items():
        if set(group.activity_ids) != set(ACTIVITY_IDS):
            raise ValueError(f"{name} does not contain all six activities")
    return result


@dataclass(frozen=True)
class Corruption:
    name: str
    kind: str
    level: float = 0.0
    channels: tuple[str, ...] = ()


def corrupt(values: np.ndarray, condition: Corruption, fit_std: np.ndarray, seed: int):
    """Return perturbed windows and a boolean mask that is True at missing entries."""
    if values.ndim != 3 or values.shape[1:] != (STEPS, len(CHANNELS)):
        raise ValueError("Expected windows with shape (N, 128, 6)")
    if fit_std.shape != (len(CHANNELS),):
        raise ValueError("Expected one training standard deviation per channel")

    result = values.copy()
    missing = np.zeros(values.shape, dtype=bool)

    if condition.kind == "gaussian":
        if not np.isfinite(condition.level) or condition.level < 0:
            raise ValueError("Gaussian level must be finite and non-negative")
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal(values.shape, dtype=values.dtype)
        result += noise * (condition.level * fit_std)
    elif condition.kind == "missing_samples":
        if not 0 <= condition.level <= 1:
            raise ValueError("Missing sample fraction must be between 0 and 1")
        count = round(STEPS * condition.level)
        if count:
            rng = np.random.default_rng(seed)
            for window_mask in missing:
                positions = rng.choice(STEPS, size=count, replace=False)
                window_mask[positions, :] = True
    elif condition.kind == "dropout":
        if not condition.channels or not set(condition.channels).issubset(CHANNELS):
            raise ValueError(f"Specify valid channels for {condition.name}")
        channel_indices = [CHANNELS.index(channel) for channel in condition.channels]
        missing[:, :, channel_indices] = True
    elif condition.kind != "clean":
        raise ValueError(f"Unknown corruption kind: {condition.kind}")

    result[missing] = np.nan
    return result, missing


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, clean_fit_values: np.ndarray) -> "Standardizer":
        mean = clean_fit_values.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
        std = clean_fit_values.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
        return cls(mean, std)

    def transform(self, values: np.ndarray, missing: np.ndarray) -> np.ndarray:
        """Impute with the training means and standardize with the training statistics."""
        if missing.shape != values.shape or missing.dtype != np.bool_:
            raise ValueError("Missing mask must match the window shape and have bool dtype")
        filled = np.where(missing, self.mean, values)
        scale = np.where(self.std > 0, self.std, np.float32(1))
        return (filled - self.mean) / scale
