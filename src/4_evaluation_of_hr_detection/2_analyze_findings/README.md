# Analyze evaluation results

This folder contains tools for analyzing the metrics produced by
`../1_apply_metrics/metric_pipeline.py`. Most tools read or write files under
`saved_results/`.

## Tools

- `summarize_metrics.py` selects the best ROI for each recording from
  `saved_results/all_npz_metrics.csv`, then creates ranked recording CSVs for
  each approach. Its default composite score ranks MAE, RMSE, absolute
  Bland-Altman bias, and difference SD.
- `create_tables/create_tables_for_paper.py` creates configurable CSV and
  LaTeX tables for the thesis. Change its `CONFIG` block to select approaches,
  ROIs, views, and table/ranking modes. `create_tables_helpers.py` contains
  shared table-building functions.
- `plot_csv_data.py` plots selected metrics from the aggregate CSV by camera.
- `visualize_results_npy.py` prints metadata and array summaries from a chosen
  `.npy` or `.npz` file and can plot its numeric contents. Set `PATH` and
  `SHOW_PLOTS` in its `main()` before running.

## Typical workflow

1. Run the metric pipeline in `../1_apply_metrics/` to generate
   `saved_results/all_npz_metrics.csv`.
2. Run `summarize_metrics.py` to generate best-ROI and ranked CSVs.
3. Configure and run `create_tables/create_tables_for_paper.py` for thesis
   tables. Use `plot_csv_data.py` and `visualize_results_npy.py` for additional
   inspection as needed.
