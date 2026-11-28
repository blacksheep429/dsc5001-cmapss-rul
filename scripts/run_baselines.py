"""Run the grouped training-data pilot or the final DSC5001 baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
from statistics import mean, stdev

from cmapss_common import (
    MANIFEST, METRIC_FIELDS, PREDICTION_FIELDS, PROJECT, RAW_DIR, SAMPLE_FIELDS,
    load_trajectories, metrics_for, new_model, official_endpoints, predict_endpoints,
    read_target_samples, sample_rows, training_arrays, validation_endpoints, verify_inputs,
    write_csv,
)


CONFIG = PROJECT / "config" / "experiment.json"
SUMMARY_FIELDS = ("budget", "n_runs", "mae_mean", "mae_sd", "rmse_mean", "rmse_sd")


def fit(trajectories, config):
    features, targets = training_arrays(trajectories)
    return new_model(config).fit(features, targets)


def save_evaluations(output, stem, predictions, metric_file, metrics):
    write_csv(output / "predictions" / f"{stem}.csv", PREDICTION_FIELDS, predictions)
    write_csv(output / metric_file, METRIC_FIELDS, metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("pilot", "full"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    feature_config = config["features"]
    if (
        feature_config["current"] != ["cycle", "settings_1_to_3", "sensors_1_to_21"]
        or feature_config["sensor_history"] != ["mean", "population_sd"]
        or feature_config["short_history"] != "available_prefix"
        or config["rul"] != {"training": "failure_cycle_minus_current_cycle", "cap": None}
    ):
        raise ValueError("Unsupported feature or RUL settings")
    window = feature_config["window"]

    files = ["train_FD002.txt"] if args.phase == "pilot" else list(config["data_sha256"])
    hashes = verify_inputs(args.raw_dir, config["data_sha256"], files)
    target = load_trajectories(args.raw_dir, "FD002", "train", window)
    expected = sample_rows(target, config)
    if args.phase == "pilot" and not args.manifest.exists():
        write_csv(args.manifest, SAMPLE_FIELDS, expected)
    manifest = read_target_samples(args.manifest)
    if manifest != expected:
        raise ValueError(f"Manifest differs from the frozen sampling rules: {args.manifest}")
    if args.phase == "pilot":
        manifest = [
            row for row in manifest
            if (row["budget"], row["repeat"]) == (config["pilot"]["budget"], config["pilot"]["repeat"])
        ]
        if not manifest:
            raise ValueError("Pilot group is absent from the manifest")

    validation_predictions, validation_metrics = [], []
    groups = {}
    for (budget, repeat), rows in groupby(manifest, key=lambda row: (row["budget"], row["repeat"])):
        selected = list(rows)
        train_ids = [row["engine_id"] for row in selected if row["role"] == "train"]
        val_ids = [row["engine_id"] for row in selected if row["role"] == "validation"]
        model = fit((target[engine_id] for engine_id in train_ids), config)
        endpoints = validation_endpoints(target, val_ids, config["validation_cutoff_fraction"])
        predictions = predict_endpoints(model, endpoints, "target_only", "FD002", budget, repeat)
        validation_predictions.extend(predictions)
        validation_metrics.append(metrics_for(predictions))
        groups[budget, repeat] = [row["engine_id"] for row in selected]
    save_evaluations(args.output, "validation", validation_predictions,
                     "validation_metrics.csv", validation_metrics)
    write_csv(args.output / "target_samples.csv", SAMPLE_FIELDS, manifest)

    if args.phase == "full":
        source = load_trajectories(args.raw_dir, "FD001", "train", window)
        source_model = fit(source.values(), config)
        tests = {
            subset: official_endpoints(
                args.raw_dir, subset, load_trajectories(args.raw_dir, subset, "test", window)
            )
            for subset in ("FD001", "FD002")
        }
        metrics, source_predictions, target_predictions = [], [], []
        for subset, endpoints in tests.items():
            predictions = predict_endpoints(source_model, endpoints, "source_only", subset)
            metrics.append(metrics_for(predictions))
            source_predictions.extend(predictions)

        summary = []
        for budget, repetitions in groupby(groups, key=lambda key: key[0]):
            budget_metrics = []
            for key in repetitions:
                model = fit((target[engine_id] for engine_id in groups[key]), config)
                predictions = predict_endpoints(
                    model, tests["FD002"], "target_only", "FD002", *key
                )
                target_predictions.extend(predictions)
                budget_metrics.append(metrics_for(predictions))
            maes = [row["mae"] for row in budget_metrics]
            rmses = [row["rmse"] for row in budget_metrics]
            summary.append(dict(
                budget=budget, n_runs=len(maes), mae_mean=mean(maes), mae_sd=stdev(maes),
                rmse_mean=mean(rmses), rmse_sd=stdev(rmses),
            ))
            metrics.extend(budget_metrics)
            print(f"FD002 target_only n={budget}, mean MAE={mean(maes):.4f}, RMSE={mean(rmses):.4f}",
                  flush=True)
        write_csv(args.output / "predictions" / "source_only.csv", PREDICTION_FIELDS, source_predictions)
        save_evaluations(args.output, "target_only", target_predictions, "metrics.csv", metrics)
        write_csv(args.output / "target_only_summary.csv", SUMMARY_FIELDS, summary)
    else:
        result = validation_metrics[0]
        print(f"Pilot n={result['budget']}, repeat={result['repeat']}, "
              f"MAE={result['mae']:.6f}, RMSE={result['rmse']:.6f}", flush=True)

    run_info = {
        "phase": args.phase,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "data_sha256": hashes,
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in ("numpy", "scikit-learn", "scipy", "joblib", "threadpoolctl")
        },
    }
    (args.output / "run_info.json").write_text(
        json.dumps(run_info, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Saved {args.phase} results under {args.output}", flush=True)


if __name__ == "__main__":
    main()
