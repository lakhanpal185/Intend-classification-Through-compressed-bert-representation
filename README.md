# CS728 PA2 — Information Bottleneck and Classification

This submission implements all three required CLINC150 experiments at bottleneck widths 8, 32, 64, and 128.

## Run

Create an environment with `pip install -r requirements.txt`, then run:

```bash
python run_experiments.py --epochs 5
```

To run one assignment part only, use its named entry point:

```bash
python part1_bottleneck_only.py --epochs 5
python part2_bottleneck_reconstruction.py --epochs 5
python part3_stochastic_bottleneck.py --epochs 5
```

To run one assignment part only, use its clearly named entry point:

```bash
python part1_bottleneck_only.py --epochs 5
python part2_bottleneck_reconstruction.py --epochs 5
python part3_stochastic_bottleneck.py --epochs 5
```

The runner downloads `bert-base-uncased` and `DeepPavlov/clinc150` on first use. It writes actual held-out test results to `outputs/results.json`, a report-ready results table to `outputs/RESULTS_FOR_REPORT.md`, and the required three-way plot to `outputs/accuracy_comparison.png`. Use the same random seed for all runs for a fair comparison.

`REPORT.md` is the accompanying report. After running, copy the generated numbers into its results table (or retain the included command/output as the reproducibility record).

## File guide

| File | Purpose |
|---|---|
| `run_experiments.py` | Shared model, data, training, evaluation, plot, and report-table implementation; runs all parts by default. |
| `part1_bottleneck_only.py` | Part 1 entry point. |
| `part2_bottleneck_reconstruction.py` | Part 2 entry point. |
| `part3_stochastic_bottleneck.py` | Part 3 entry point. |
| `REPORT.md` | Submission report. |
| `drafts/` | Original incomplete scripts and notebooks retained only for reference; do not submit or run them. |

## File guide

| File | Purpose |
|---|---|
| `run_experiments.py` | Shared model, data, training, evaluation, plot, and report-table implementation; runs all three parts by default. |
| `part1_bottleneck_only.py` | Part 1 entry point. |
| `part2_bottleneck_reconstruction.py` | Part 2 entry point. |
| `part3_stochastic_bottleneck.py` | Part 3 entry point. |
| `REPORT.md` | Submission report. |
| `draft_part2_original.py`, `draft_part3_original.py` | Original incomplete drafts retained only for reference; do not submit or run them. |
