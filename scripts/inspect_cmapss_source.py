"""Download the NASA-linked archive and inspect its unmodified text data."""

from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np


SOURCE_URL = (
    "https://phm-datasets.s3.amazonaws.com/NASA/"
    "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
)
PROJECT = Path(__file__).resolve().parents[1]
RAW = PROJECT / "data" / "raw" / "cmapss"
SUMMARY = PROJECT / "data" / "cmapss_source_summary.json"


def download_archive(destination: Path) -> None:
    if destination.exists() and zipfile.is_zipfile(destination):
        print("Using existing archive.", flush=True)
        return
    request = urllib.request.Request(SOURCE_URL, method="HEAD")
    with urllib.request.urlopen(request, timeout=15) as response:
        size = int(response.headers["Content-Length"])
    block = 512 * 1024
    ranges = [(start, min(start + block, size) - 1) for start in range(0, size, block)]
    deadline = time.monotonic() + 100

    def fetch(bounds: tuple[int, int]) -> tuple[int, bytes]:
        start, end = bounds
        for attempt in range(2):
            try:
                request = urllib.request.Request(
                    SOURCE_URL, headers={"Range": f"bytes={start}-{end}"}
                )
                with urllib.request.urlopen(request, timeout=12) as response:
                    if response.status != 206:
                        raise RuntimeError("Server did not honor the byte range")
                    chunks = []
                    while True:
                        if time.monotonic() > deadline:
                            raise TimeoutError("Download exceeded the bounded time limit")
                        part = response.read(64 * 1024)
                        if not part:
                            break
                        chunks.append(part)
                result = b"".join(chunks)
                if len(result) != end - start + 1:
                    raise ValueError("Incomplete range response")
                return start, result
            except Exception:
                if attempt or time.monotonic() > deadline:
                    raise
        raise RuntimeError("Unreachable")

    parts = {}
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(fetch, bounds) for bounds in ranges]
        for count, future in enumerate(as_completed(futures), 1):
            start, payload = future.result()
            parts[start] = payload
            if count % 6 == 0 or count == len(ranges):
                print(f"Downloaded {count}/{len(ranges)} ranges", flush=True)
    payload = b"".join(parts[start] for start, _ in ranges)
    if len(payload) != size:
        raise ValueError("Archive size mismatch")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Archive CRC error: {bad}")
    destination.write_bytes(payload)
    print(f"Saved verified outer archive: {size} bytes", flush=True)


def describe(path: Path) -> tuple[dict, np.ndarray]:
    array = np.loadtxt(path)
    ids = array[:, 0].astype(int)
    cycles = array[:, 1].astype(int)
    unique_ids = np.unique(ids)
    lengths = np.array([np.sum(ids == unit) for unit in unique_ids])
    continuous = all(
        np.array_equal(cycles[ids == unit], np.arange(1, np.sum(ids == unit) + 1))
        for unit in unique_ids
    )
    return {
        "rows": int(array.shape[0]),
        "columns": int(array.shape[1]),
        "engines": int(len(unique_ids)),
        "cycles_per_engine_min": int(lengths.min()),
        "cycles_per_engine_max": int(lengths.max()),
        "cycles_per_engine_mean": float(lengths.mean()),
        "missing_numeric_values": int(np.isnan(array).sum()),
        "duplicate_engine_cycle_pairs": int(
            len(array) - len(np.unique(array[:, :2], axis=0))
        ),
        "cycles_start_at_one_and_are_contiguous": continuous,
    }, array


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    RAW.mkdir(parents=True, exist_ok=True)
    outer_path = RAW / "NASA_Turbofan_Engine_Degradation.zip"
    download_archive(outer_path)
    with zipfile.ZipFile(outer_path) as outer:
        inner_names = [
            name for name in outer.namelist() if name.lower().endswith("cmapssdata.zip")
        ]
        if len(inner_names) != 1:
            raise ValueError("Expected exactly one inner CMAPSSData.zip")
        inner_payload = outer.read(inner_names[0])
    inner_path = RAW / "CMAPSSData.zip"
    if not inner_path.exists():
        inner_path.write_bytes(inner_payload)
    with zipfile.ZipFile(io.BytesIO(inner_payload)) as inner:
        bad = inner.testzip()
        if bad:
            raise ValueError(f"Inner archive CRC error: {bad}")
        for name in inner.namelist():
            base = Path(name).name
            if base.lower().endswith(".txt"):
                destination = RAW / base
                payload = inner.read(name)
                if destination.exists() and destination.read_bytes() != payload:
                    raise ValueError(f"Existing raw file differs: {base}")
                if not destination.exists():
                    destination.write_bytes(payload)

    summary = {
        "source_url": SOURCE_URL,
        "verified_on": "2026-10-31",
        "outer_archive_sha256": hashlib.sha256(outer_path.read_bytes()).hexdigest(),
        "inner_archive_sha256": hashlib.sha256(inner_payload).hexdigest(),
        "archive_crc_verified": True,
        "subsets": {},
    }
    readme = (RAW / "readme.txt").read_text(encoding="utf-8", errors="replace")
    readme_counts = {
        subset: (int(train), int(test))
        for subset, train, test in re.findall(
            r"Data Set:\s*(FD\d+)\s+Train trjectories:\s*(\d+)\s+Test trajectories:\s*(\d+)",
            readme,
        )
    }
    for subset in ("FD001", "FD002", "FD003", "FD004"):
        train, train_array = describe(RAW / f"train_{subset}.txt")
        test, test_array = describe(RAW / f"test_{subset}.txt")
        truth = np.loadtxt(RAW / f"RUL_{subset}.txt")
        constant = np.ptp(train_array[:, 5:], axis=0) == 0
        subset_summary = {
            "train": train,
            "test": test,
            "test_endpoint_rul_labels": int(truth.size),
            "test_rul_label_count_matches_engines": bool(truth.size == test["engines"]),
            "test_endpoint_rul_min": float(truth.min()),
            "test_endpoint_rul_max": float(truth.max()),
            "train_constant_sensor_indices": [
                int(i + 1) for i in np.flatnonzero(constant)
            ],
            "readme_train_engines": readme_counts[subset][0],
            "readme_test_engines": readme_counts[subset][1],
            "readme_engine_counts_match_files": bool(
                readme_counts[subset] == (train["engines"], test["engines"])
            ),
        }
        summary["subsets"][subset] = subset_summary
        print(subset, json.dumps(subset_summary, ensure_ascii=False), flush=True)
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Summary:", SUMMARY, flush=True)


if __name__ == "__main__":
    main()
