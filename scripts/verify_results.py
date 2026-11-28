"""Independently verify DSC5001 baseline artifacts against the raw C-MAPSS files."""

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "cmapss"
RUN_COLUMNS = ("strategy", "eval_subset", "budget", "repeat")
PREDICTION_COLUMNS = RUN_COLUMNS + ("engine_id", "cycle", "y_true", "y_pred")
METRIC_COLUMNS = RUN_COLUMNS + ("n_engines", "mae", "rmse")
MANIFEST_COLUMNS = ("budget", "repeat", "engine_id", "role")
SUMMARY_COLUMNS = ("budget", "n_runs", "mae_mean", "mae_sd", "rmse_mean", "rmse_sd")
PILOT_FILES = ("target_samples.csv", "predictions/validation.csv", "validation_metrics.csv")
FULL_FILES = PILOT_FILES + (
    "predictions/source_only.csv",
    "predictions/target_only.csv",
    "metrics.csv",
    "target_only_summary.csv",
)


def read_csv(path, columns):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != columns:
            raise ValueError(f"{path}: expected columns {columns}, got {reader.fieldnames}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: incorrect number of fields")
            yield row


def read_last_cycles(subset, split, expected_count):
    path = RAW / f"{split}_{subset}.txt"
    last_cycles = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.split()
            if len(fields) != 26:
                raise ValueError(f"{path}:{line_number}: expected 26 raw fields")
            engine_id, cycle = map(int, fields[:2])
            if cycle != last_cycles.get(engine_id, 0) + 1:
                raise ValueError(f"{path}:{line_number}: invalid cycle sequence for {engine_id}")
            last_cycles[engine_id] = cycle
    if set(last_cycles) != set(range(1, expected_count + 1)):
        raise ValueError(f"{path}: expected engine IDs 1 through {expected_count}")
    return last_cycles


def read_official_endpoints(subset, expected_count):
    last_cycles = read_last_cycles(subset, "test", expected_count)
    path = RAW / f"RUL_{subset}.txt"
    labels = [int(value) for value in path.read_text(encoding="utf-8").split()]
    if len(labels) != expected_count or any(label < 0 for label in labels):
        raise ValueError(f"{path}: expected {expected_count} nonnegative RUL labels")
    return {engine_id: (last_cycles[engine_id], label) for engine_id, label in enumerate(labels, 1)}


def expected_manifest(config, train_ids):
    rows = set()
    for budget in config["budgets"]:
        n_validation = max(1, int(budget * config["validation_fraction"]))
        if n_validation >= budget:
            raise ValueError(f"Budget {budget} leaves no engines for training")
        for repeat in range(1, config["repeats"] + 1):
            seed = config["sample_seed"] + budget * 1000 + repeat
            drawn = random.Random(seed).sample(sorted(train_ids), budget)
            rows.update((budget, repeat, engine_id, "validation") for engine_id in drawn[:n_validation])
            rows.update((budget, repeat, engine_id, "train") for engine_id in drawn[n_validation:])
    return rows


def verify_manifest(path, expected):
    observed = set()
    for row in read_csv(path, MANIFEST_COLUMNS):
        item = (int(row["budget"]), int(row["repeat"]), int(row["engine_id"]), row["role"])
        if item in observed:
            raise ValueError(f"{path}: duplicate manifest row {item}")
        observed.add(item)
    if observed != expected:
        missing = sorted(expected - observed)[:3]
        extra = sorted(observed - expected)[:3]
        raise ValueError(f"{path}: manifest mismatch; examples of missing rows {missing}, extra rows {extra}")


def run_key(row):
    budget = int(row["budget"]) if row["budget"] else None
    repeat = int(row["repeat"]) if row["repeat"] else None
    return row["strategy"], row["eval_subset"], budget, repeat


def verify_predictions(path, expected):
    errors = {key: {} for key in expected}
    for row in read_csv(path, PREDICTION_COLUMNS):
        key = run_key(row)
        engine_id = int(row["engine_id"])
        if key not in expected or engine_id not in expected[key]:
            raise ValueError(f"{path}: unexpected prediction for {key}, engine {engine_id}")
        if engine_id in errors[key]:
            raise ValueError(f"{path}: duplicate prediction for {key}, engine {engine_id}")
        cycle, label = expected[key][engine_id]
        if float(row["y_true"]) != label or int(row["cycle"]) != cycle:
            raise ValueError(f"{path}: {key}, engine {engine_id}: expected cycle {cycle}, RUL {label}")
        predicted = float(row["y_pred"])
        if not math.isfinite(predicted):
            raise ValueError(f"{path}: {key}, engine {engine_id}: prediction must be finite")
        errors[key][engine_id] = predicted - label
    metrics = {}
    for key, engine_errors in errors.items():
        missing = expected[key].keys() - engine_errors.keys()
        if missing:
            raise ValueError(f"{path}: {key}: missing predictions for engines {sorted(missing)[:8]}")
        values = list(engine_errors.values())
        mae = math.fsum(abs(error) for error in values) / len(values)
        rmse = math.sqrt(math.fsum(error * error for error in values) / len(values))
        metrics[key] = (len(values), mae, rmse)
    return metrics


def verify_number(path, field, actual, expected):
    if not math.isclose(float(actual), expected, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"{path}: {field}: expected {expected:.15g}, got {actual}")


def verify_metrics(path, expected):
    observed = set()
    for row in read_csv(path, METRIC_COLUMNS):
        key = run_key(row)
        if key not in expected or key in observed:
            raise ValueError(f"{path}: unexpected or duplicate metrics row for {key}")
        count, mae, rmse = expected[key]
        if int(row["n_engines"]) != count:
            raise ValueError(f"{path}: {key}: expected {count} engines, got {row['n_engines']}")
        verify_number(path, f"{key} MAE", row["mae"], mae)
        verify_number(path, f"{key} RMSE", row["rmse"], rmse)
        observed.add(key)
    if observed != expected.keys():
        raise ValueError(f"{path}: missing metrics for {expected.keys() - observed}")


def verify_summary(path, target_metrics):
    by_budget = defaultdict(list)
    for (_, _, budget, _), (_, mae, rmse) in target_metrics.items():
        by_budget[budget].append((mae, rmse))

    observed = set()
    for row in read_csv(path, SUMMARY_COLUMNS):
        budget = int(row["budget"])
        if budget not in by_budget or budget in observed:
            raise ValueError(f"{path}: unexpected or duplicate budget {budget}")
        pairs = by_budget[budget]
        if int(row["n_runs"]) != len(pairs):
            raise ValueError(f"{path}: budget {budget}: expected {len(pairs)} runs")
        maes, rmses = zip(*pairs)
        verify_number(path, f"budget {budget} mean MAE", row["mae_mean"], statistics.mean(maes))
        verify_number(path, f"budget {budget} MAE SD", row["mae_sd"], statistics.stdev(maes))
        verify_number(path, f"budget {budget} mean RMSE", row["rmse_mean"], statistics.mean(rmses))
        verify_number(path, f"budget {budget} RMSE SD", row["rmse_sd"], statistics.stdev(rmses))
        observed.add(budget)
    if observed != by_budget.keys():
        raise ValueError(f"{path}: missing budgets {by_budget.keys() - observed}")


def verify(phase, output, compare):
    config = json.loads((ROOT / "config" / "experiment.json").read_text(encoding="utf-8"))
    train_ends = read_last_cycles("FD002", "train", 260)
    manifest = expected_manifest(config, train_ends)
    verify_manifest(ROOT / "data" / "splits" / "fd002_target_samples.csv", manifest)
    if phase == "pilot":
        pilot_key = config["pilot"]["budget"], config["pilot"]["repeat"]
        manifest = {row for row in manifest if row[:2] == pilot_key}
        if not manifest:
            raise ValueError(f"Pilot selection {pilot_key} is not in the configured manifest")
    verify_manifest(output / "target_samples.csv", manifest)

    validation = defaultdict(dict)
    for budget, repeat, engine_id, role in sorted(manifest):
        if role == "validation":
            cycle = max(1, int(train_ends[engine_id] * config["validation_cutoff_fraction"]))
            validation[("target_only", "FD002", budget, repeat)][engine_id] = (
                cycle, train_ends[engine_id] - cycle
            )
    validation_metrics = verify_predictions(output / "predictions" / "validation.csv", validation)
    verify_metrics(output / "validation_metrics.csv", validation_metrics)

    if phase == "pilot":
        endpoints = next(iter(validation.values()))
        engine_id = min(endpoints)
        cycle, label = endpoints[engine_id]
        print(f"Pilot raw check: FD002 train engine {engine_id}, cycle {cycle}, "
              f"last raw cycle {train_ends[engine_id]}, RUL {train_ends[engine_id]} - {cycle} = {label}.")
    else:
        fd001_test = read_official_endpoints("FD001", 100)
        fd002_test = read_official_endpoints("FD002", 259)
        source_metrics = verify_predictions(output / "predictions" / "source_only.csv", {
            ("source_only", "FD001", None, None): fd001_test,
            ("source_only", "FD002", None, None): fd002_test,
        })
        target_metrics = verify_predictions(output / "predictions" / "target_only.csv", {
            key: fd002_test for key in validation
        })
        verify_metrics(output / "metrics.csv", source_metrics | target_metrics)
        verify_summary(output / "target_only_summary.csv", target_metrics)
        print(f"Official coverage: {len(source_metrics)} source evaluation rows and "
              f"{len(target_metrics)} target runs, each on all engines in its test set.")

    if compare is not None:
        paths = PILOT_FILES if phase == "pilot" else FULL_FILES
        for path in paths:
            if (output / path).read_bytes() != (compare / path).read_bytes():
                raise ValueError(f"{path}: differs between {output} and {compare}")
        print(f"Replay: all {len(paths)} artifacts are byte-for-byte identical.")
    print(f"Verified {phase} results at {output} ({len(validation_metrics)} validation runs).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("pilot", "full"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    try:
        verify(args.phase, args.output, args.compare)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Verification failed: {error}\n")


if __name__ == "__main__":
    main()
