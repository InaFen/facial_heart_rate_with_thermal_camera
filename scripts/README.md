# Batch runner 

The batch runner reads one CSV per camera:

```text
experiments/experiments_info/lepton_experiments.csv
```

Each CSV row should contain at least:

- `recording_path`: directory or recording used as input
- `camera`: currently `lepton`, `vario`, or `mwir`
- `person`: participant identifier
- `before_after_sport`: recording condition
- `area`: `face` or `temple`
- `timeframe_use`: signal interval as `start,end`
- `ground_truth_path`: extracted ground-truth `.npz` file
- `offset_ground_truth`: synchronization offset in seconds

Paths in the checked-in YAML files and experiment CSVs are local machine
paths. Adapt them to your data locations before running a pipeline.

## Running a batch

The recommended entry point is the unified batch runner. Edit
`scripts/run_batch_config.yaml` to select pipelines, cameras, participants, ROIs,
row limits, manual ROI behavior, and visualization mode:

```bash
python scripts/run_batch.py
```

Please download YAML by Red Hat extension to see parameter details (`scripts/run_batch_config.schema.json`) when hovering over the parameters in `scripts/run_batch_config.yaml`