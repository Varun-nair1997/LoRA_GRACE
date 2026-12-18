"""Create deterministic GRACE-LoRA splits from the new labelled H/O EXTXYZ file.

The EXTXYZ calculator results are used as the direct reference energy, forces and
stress.  The raw file is retained unchanged; this script writes only new
GRACE-LoRA-ready pickle splits and a small provenance manifest.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import iread

import config


def load_extxyz(path: Path) -> pd.DataFrame:
    """Load labelled EXTXYZ structures into the columns expected by TensorPotential."""
    rows = []
    for index, atoms in enumerate(iread(path, index=":")):
        results = getattr(atoms.calc, "results", {})
        required = {"energy", "forces", "stress"}
        missing = required - set(results)
        if missing:
            raise SystemExit(f"Structure {index} is missing calculator results: {sorted(missing)}")
        structure = atoms.copy()  # labels are stored in DataFrame columns, not in its calculator
        source_split = atoms.info.get("split", "unspecified")
        rows.append({
            "name": f"new_HO_water_{index:06d}",
            "ase_atoms": structure,
            "NUMBER_OF_ATOMS": len(structure),
            "energy": float(results["energy"]),
            # TensorPotential's foundation-model alignment helper reads this exact column.
            "energy_corrected": float(results["energy"]),
            "dft_energy": float(results["energy"]),
            "forces": np.asarray(results["forces"], dtype=float),
            "dft_forces": np.asarray(results["forces"], dtype=float),
            "stress": np.asarray(results["stress"], dtype=float),
            "pbc": bool(np.all(structure.pbc)),
            "source_split": source_split,
            "source_seed_id": atoms.info.get("seed_id"),
            "source_stage": atoms.info.get("stage"),
        })
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise SystemExit(f"No structures were read from {path}")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="new labelled EXTXYZ file")
    parser.add_argument("--out", required=True, help="new split output directory")
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.train_fraction < 1 or not 0 < args.val_fraction < 1 or \
            args.train_fraction + args.val_fraction >= 1:
        raise SystemExit("train/val fractions must be positive and sum to less than one")

    source = Path(args.input).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    frame = load_extxyz(source)
    permutation = np.random.default_rng(args.seed).permutation(len(frame))
    n_train = round(len(frame) * args.train_fraction)
    n_val = round(len(frame) * args.val_fraction)
    splits = {
        "train": frame.iloc[permutation[:n_train]].reset_index(drop=True),
        "val": frame.iloc[permutation[n_train:n_train + n_val]].reset_index(drop=True),
        "test": frame.iloc[permutation[n_train + n_val:]].reset_index(drop=True),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        target = out / f"new_{name}.pkl.gz"
        config.save_frame(split, target)
        print(f"{name}: {len(split)} structures / {split.NUMBER_OF_ATOMS.sum()} atoms -> {target}")

    manifest = {
        "kind": "new_GRACE_LoRA_EXTXYZ_splits",
        "raw_dataset_name": source.name,
        "raw_dataset_path": str(source),
        "n_structures": len(frame),
        "n_atoms": int(frame.NUMBER_OF_ATOMS.sum()),
        "fractions": {"train": args.train_fraction, "val": args.val_fraction,
                      "test": 1 - args.train_fraction - args.val_fraction},
        "counts": {name: len(split) for name, split in splits.items()},
        "seed": args.seed,
        "raw_source_split_counts": dict(Counter(frame.source_split)),
    }
    (out / "new_split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
