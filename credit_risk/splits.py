"""Create reproducible local client partitions from the verified workbook."""

import hashlib
import json
from itertools import combinations
from pathlib import Path

from sklearn.model_selection import train_test_split

from credit_risk.data import SHA256, TARGET, URL, load_data, obtain

SEED = 42
SIZES = {"train": 18000, "calibration": 3000, "validation": 3000, "test": 6000}
DIRECTORY = Path("data/splits")


def check(parts, ids):
    if {name: len(values) for name, values in parts.items()} != SIZES:
        raise ValueError("Incorrect partition sizes")
    groups = [set(values) for values in parts.values()]
    if any(a & b for a, b in combinations(groups, 2)):
        raise ValueError("Overlapping partitions")
    if set.union(*groups) != set(ids) or len(set(ids)) != sum(SIZES.values()):
        raise ValueError("Incomplete or duplicate client IDs")


def partition(frame):
    labels = frame.set_index("ID")[TARGET].sort_index()
    if not labels.index.is_unique:
        raise ValueError("Repeated client IDs")

    def split(y, size):
        return train_test_split(y, test_size=size, stratify=y, random_state=SEED)

    development, test = split(labels, SIZES["test"])
    train, remaining = split(development, SIZES["calibration"] + SIZES["validation"])
    calibration, validation = split(remaining, SIZES["validation"])
    groups = {"train": train, "calibration": calibration, "validation": validation, "test": test}
    parts = {name: sorted(y.index.tolist()) for name, y in groups.items()}
    check(parts, labels.index)
    return parts


def save(parts, folder=DIRECTORY):
    folder.mkdir(parents=True, exist_ok=True)
    files = {f"{name}.txt": "".join(f"{i}\n" for i in ids).encode() for name, ids in parts.items()}
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    manifest = {
        "url": URL,
        "accessed": "2026-12-29",
        "workbook_sha256": SHA256,
        "seed": SEED,
        "sizes": SIZES,
        "sha256": hashes,
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    for name, data in files.items():
        path = folder / name
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Existing split artifact differs: {name}")
    for name, data in files.items():
        path = folder / name
        if not path.exists():
            path.write_bytes(data)
        if path.read_bytes() != data:
            raise OSError(f"Verification failed: {name}")


if __name__ == "__main__":
    save(partition(load_data(obtain())))
    print("Verified complete, disjoint partitions:", SIZES)
