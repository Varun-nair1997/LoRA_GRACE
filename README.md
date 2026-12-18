# New H/O water GRACE-FS-OAM LoRA

GitHub-ready, self-contained package for CPU LoRA fine-tuning of the published
`GRACE-FS-OAM` foundation potential on
`HO_water-composition_GRACE-2L-SMAX-OMAT-large.extxyz`.

## Contents

- `notebooks/new_HO_water_GRACE_FS_OAM_LoRA.ipynb` — final workflow notebook.
- `data/new_HO_water_composition_GRACE_2L_SMAX_OMAT_large/` — raw EXTXYZ and
  deterministic 70/15/15 train/validation/test splits.
- `models/new_GRACE_FS_OAM/GRACE-FS-OAM_28Feb25/` — required SavedModel and
  training checkpoint.
- `scripts/` — the four Python files needed by the notebook.
- `smoke_test/new_HO_water_GRACE_FS_OAM_lora_r4_smoke2_final/` — completed
  two-epoch CPU smoke test, including its SavedModel, adapter, metrics,
  heartbeat, and history.
- `figures/` — base and LoRA architecture schematics.

## Run

Install the dependencies into the Python environment you intend to use:

```bash
python -m pip install -r requirements.txt
jupyter lab
```

Open `notebooks/new_HO_water_GRACE_FS_OAM_LoRA.ipynb` while Jupyter is started
from this folder. The first code cell prints the exact base-model and raw-data
paths. The second recreates the deterministic splits. The final cell starts a
rank-4 H/O LoRA run with a 200-epoch ceiling and validation-force early stopping
(20 epochs without an improvement greater than 0.1 meV/Å).

The live progress file is:

```text
runs/new_HO_water_GRACE_FS_OAM_lora_r4/new_last_epoch.txt
```

The final trained SavedModel is written to:

```text
runs/new_HO_water_GRACE_FS_OAM_lora_r4/saved_model/
```

## Reproducibility

The split uses seed 42 and contains 4,483 train, 961 validation, and 960 test
structures. Its manifest is in
`data/new_HO_water_composition_GRACE_2L_SMAX_OMAT_large/new_splits/new_split_manifest.json`.

`GRACE-FS-OAM` is stored in float64, so the notebook explicitly passes
`--param-dtype float64`. LoRA targets only `E/reducing_A`, `E/reducing_AA`,
`E/reducing_AAA`, and `E/reducing_AAAA`, for the H and O rows.

The base model provenance and source checksums are recorded in
`models/new_GRACE_FS_OAM/new_model_provenance.json`. Check the original model
and dataset licence/redistribution terms before publishing a public repository.
