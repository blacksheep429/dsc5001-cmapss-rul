"""Shared data, engine sampling, and endpoint scoring for DSC5001."""

from __future__ import annotations

import csv
import hashlib
import random
from collections.abc import Iterable
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from statistics import mean

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import RandomForestRegressor


PROJECT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT / "data" / "raw" / "cmapss"
MANIFEST = PROJECT / "data" / "splits" / "fd002_target_samples.csv"
SAMPLE_FIELDS = ("budget", "repeat", "engine_id", "role")
PREDICTION_FIELDS = (
    "strategy", "eval_subset", "budget", "repeat", "engine_id", "cycle", "y_true", "y_pred"
)
METRIC_FIELDS = (*PREDICTION_FIELDS[:4], "n_engines", "mae", "rmse")


@dataclass(frozen=True)
class Trajectory:
    cycles: np.ndarray
    features: np.ndarray
    rul: np.ndarray | None


@dataclass(frozen=True)
class Endpoint:
    engine_id: int
    cycle: int
    features: np.ndarray
    rul: int


def verify_inputs(raw_dir: Path, hashes: dict[str, str], filenames: Iterable[str]) -> dict:
    actual = {}
    for name in filenames:
        path = raw_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing. Run scripts/inspect_cmapss_source.py.")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != hashes[name]:
            raise ValueError(f"SHA-256 mismatch for {path}: {digest}")
        actual[name] = digest
    return actual


def causal_features(rows: np.ndarray, window: int) -> np.ndarray:
    """A row uses its current values and only the available trailing sensor history."""
    sensors = rows[:, 5:26]
    padded = np.pad(sensors, ((window - 1, 0), (0, 0)), constant_values=np.nan)
    history = sliding_window_view(padded, window, axis=0)
    return np.column_stack(
        (rows[:, 1:26], np.nanmean(history, axis=-1), np.nanstd(history, axis=-1))
    )


def load_trajectories(raw_dir: Path, subset: str, split: str, window: int) -> dict[int, Trajectory]:
    if subset not in {"FD001", "FD002"} or split not in {"train", "test"} or window < 1:
        raise ValueError("Expected FD001 or FD002, a train or test split, and a positive window")
    path = raw_dir / f"{split}_{subset}.txt"
    rows = np.loadtxt(path, ndmin=2)
    if rows.size == 0 or rows.shape[1] != 26 or not np.isfinite(rows).all():
        raise ValueError(f"Expected 26 finite numeric columns in {path}")
    engine_ids, cycles = rows[:, :2].T
    starts = np.r_[0, np.flatnonzero(np.diff(engine_ids)) + 1, len(rows)]
    trajectories = {}
    for engine_id, (start, end) in enumerate(zip(starts[:-1], starts[1:]), start=1):
        if engine_ids[start] != engine_id or not np.array_equal(
            cycles[start:end], np.arange(1, end - start + 1)
        ):
            raise ValueError(f"Unexpected engine order or cycle sequence in {path} at ID {engine_id}")
        engine_cycles = cycles[start:end].astype(int)
        labels = engine_cycles[-1] - engine_cycles if split == "train" else None
        trajectories[engine_id] = Trajectory(
            engine_cycles, causal_features(rows[start:end], window), labels
        )
    return trajectories


def sample_rows(engine_ids: Iterable[int], config: dict) -> list[dict]:
    ids = sorted(engine_ids)
    rows = []
    for budget in config["budgets"]:
        n_validation = max(1, int(budget * config["validation_fraction"]))
        if not 0 < n_validation < budget <= len(ids):
            raise ValueError(f"Invalid training/validation budget: {budget}")
        for repeat in range(1, config["repeats"] + 1):
            rng = random.Random(config["sample_seed"] + budget * 1000 + repeat)
            sample = rng.sample(ids, budget)
            validation = set(sample[:n_validation])
            for engine_id in sorted(sample):
                rows.append(dict(
                    budget=budget, repeat=repeat, engine_id=engine_id,
                    role="validation" if engine_id in validation else "train",
                ))
    return rows


def read_target_samples(path: Path = MANIFEST) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != SAMPLE_FIELDS:
            raise ValueError(f"Unexpected sample manifest fields in {path}")
        return [
            dict(budget=int(row["budget"]), repeat=int(row["repeat"]),
                 engine_id=int(row["engine_id"]), role=row["role"])
            for row in reader
        ]


def write_csv(path: Path, fields: Iterable[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def training_arrays(trajectories: Iterable[Trajectory]) -> tuple[np.ndarray, np.ndarray]:
    trajectories = list(trajectories)
    if not trajectories or any(trajectory.rul is None for trajectory in trajectories):
        raise ValueError("Fitting requires nonempty and fully labeled training trajectories")
    return (
        np.concatenate([trajectory.features for trajectory in trajectories]),
        np.concatenate([trajectory.rul for trajectory in trajectories]),
    )


def new_model(config: dict) -> RandomForestRegressor:
    return RandomForestRegressor(**config["random_forest"])


def validation_endpoints(
    trajectories: dict[int, Trajectory], engine_ids: Iterable[int], fraction: float
) -> list[Endpoint]:
    if not 0 < fraction < 1:
        raise ValueError("The validation cutoff fraction must be between 0 and 1")
    endpoints = []
    for engine_id in engine_ids:
        trajectory = trajectories[engine_id]
        if trajectory.rul is None:
            raise ValueError("Validation RUL requires a complete training trajectory")
        cycle = max(1, int(trajectory.cycles[-1] * fraction))
        endpoints.append(Endpoint(
            engine_id, cycle, trajectory.features[cycle - 1], int(trajectory.rul[cycle - 1])
        ))
    return endpoints


def official_endpoints(
    raw_dir: Path, subset: str, trajectories: dict[int, Trajectory]
) -> list[Endpoint]:
    labels = np.loadtxt(raw_dir / f"RUL_{subset}.txt", ndmin=2)
    if (
        labels.shape != (len(trajectories), 1)
        or list(trajectories) != list(range(1, len(trajectories) + 1))
        or not np.isfinite(labels).all()
        or not np.equal(labels, np.floor(labels)).all()
        or (labels < 0).any()
        or any(trajectory.rul is not None for trajectory in trajectories.values())
    ):
        raise ValueError(f"Cannot align official {subset} RUL labels to test trajectories")
    return [
        Endpoint(engine_id, int(trajectory.cycles[-1]), trajectory.features[-1],
                 int(labels[engine_id - 1, 0]))
        for engine_id, trajectory in trajectories.items()
    ]


def predict_endpoints(
    model: RandomForestRegressor, endpoints: list[Endpoint], strategy: str, subset: str,
    budget: int | None = None, repeat: int | None = None,
) -> list[dict]:
    predictions = model.predict(np.stack([endpoint.features for endpoint in endpoints]))
    return [
        dict(strategy=strategy, eval_subset=subset, budget=budget, repeat=repeat,
             engine_id=endpoint.engine_id, cycle=endpoint.cycle, y_true=endpoint.rul,
             y_pred=float(prediction))
        for endpoint, prediction in zip(endpoints, predictions, strict=True)
    ]


def metrics_for(rows: list[dict]) -> dict:
    identity = {key: rows[0][key] for key in PREDICTION_FIELDS[:4]}
    errors = [row["y_pred"] - row["y_true"] for row in rows]
    return dict(
        **identity, n_engines=len(rows), mae=mean(abs(error) for error in errors),
        rmse=sqrt(mean(error ** 2 for error in errors)),
    )
