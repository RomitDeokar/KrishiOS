# KrishiOS ML

Research, training and evaluation code for KrishiOS. This is a separate `uv` project, so heavy
training dependencies never enter the backend image. The backend only loads **exported
artifacts** from `ml/artifacts/` (mounted read-only) and the **reference tables** in
`ml/reference/`.

```bash
cd ml
uv sync                 # base deps
uv sync --extra eval    # + evaluation metrics (sacrebleu, jiwer)
uv run pytest
```

### Local GPU (training phases)

The laptop has an NVIDIA RTX 2050 (4 GB). CUDA PyTorch is an opt-in extra, so the backend
image is unaffected:

```bash
cd ml
uv sync --extra gpu --extra eval                    # torch 2.14.1+cu130, torchvision, timm (~3 GB)
uv run --extra gpu python scripts/check_gpu.py      # prints the GPU, runs fp32/fp16 matmul and a timm step
```

Use `uv run --extra gpu ...` for GPU scripts: a plain `uv run` re-syncs the default
dependency set and may remove the extra. With 4 GB of VRAM, use AMP (fp16), small batches and
compact backbones (MobileNetV3, EfficientNet-B0, ConvNeXt-Atto).

## Layout

| Path | Purpose |
|---|---|
| `reference/` | Committed, hand-reviewed tables: `crop_catalog.csv`, `lgd_districts.csv`, `lgd_blocks.csv` |
| `configs/` | YAML configs for data, crops and evaluations |
| `src/krishios_ml/common/` | Seeding, logging, JSONL experiment log, catalog loader |
| `src/krishios_ml/reference/` | Builders for the reference tables |
| `src/krishios_ml/*/evaluation/` | Evaluation harnesses (translation, NLU, voice, ...) |
| `data/`, `artifacts/` | Git-ignored. Raw data is downloaded by documented scripts |
| `experiments/` | JSONL experiment logs. Every reported number cites a `run_id` |
| `reports/` | Phase reports |

## Multi-crop satellite gap benchmark (research only)

Prepare the Phase 7 labels and NASA POWER district daily weather, then run the MODIS
aggregation pipeline. See [DATA_SOURCES.md](DATA_SOURCES.md) and reports 06–08 for inputs.
The benchmark reads the native outputs; it does not change production forecasts or the
original Phase 8 evaluation. Supply a **reviewed** calendar CSV with one row per
`lgd_state_code,crop_canonical,season,crop_year,cutoff` and ISO date columns
`planting_date,harvest_date,issuance_date`. Record calendar sources and fix the cutoffs before
scoring; no calendar dates or paper folds are supplied as defaults.

```bash
# From ml/, once the input files exist:
uv run python scripts/run_yield_gap_benchmark.py \
  --config configs/yield_gap_benchmark.yaml \
  --labels data/processed/yield_labels/v1/labels.parquet \
  --calendar data/interim/reviewed_crop_calendar.csv \
  --weather data/processed/yield_features/v1/district_daily \
  --optical data/processed/yield_features/v1/district_ndvi_monthly.parquet \
  --out data/processed/yield_gap_coverage --audit-only
```

Inspect `coverage.csv` and `exclusions.csv` before choosing crop–season pairs. If monthly
observations are too sparse for matched tests, pass a finer, regularly scheduled composite
file with `lgd_district_code,observation_end,available_date,ndvi,good_share` instead. The
input must include the full product date grid (including outage slots with blank quality
and NDVI); the runner derives its grid from distinct dates in that table. `good_share`
measures pixel reliability, not cloud cover. Use reviewed publication lags: the weather,
monthly imagery and APY year lags are availability proxies, not audited release dates.

Copy the YAML and set development folds. Run without `--audit-only` and use a fresh output
directory. Select model settings on development folds, then freeze them and score a separate
final config with untouched state–year test examples. Keep the two runs separate. Each fold
trains on earlier years outside its held-out states and tests on future years inside them.
Set `gru_epochs` above zero to enable the B5 comparison with PyTorch installed; with the
existing CUDA extra, use `uv run --extra gpu` instead. The runner itself uses CPU.

Outputs include input hashes/config/commit in `run.json`, a split manifest, masks, per-row
predictions, MAE and paired differences in t/ha. Growth windows are calendar thirds, not
observed phenological stages. Scattered controls that cannot preserve exact window counts
are tracked in `mask_diagnostics.csv`. Only fully usable examples enter controlled deletions;
`natural` is the separate no-deletion evaluation for rows with incomplete optical inputs.
A positive `delta_mae` means the quality-derived gap made larger errors than its control.
Do not quote a blank interval as evidence of no effect: the bootstrap is withheld with fewer
than three states or years. Compare the history-only baseline on its common sample with the
other models using `predictions.csv`. Keep raw inputs and unrestricted row-level outputs
out of Git; only release artifacts permitted by the source licences.

### Paper experiment: does gap structure improve the fallback?

**Working title:** *Beyond Random Masking: Structured Satellite Gaps and Adaptive
Fallback for Multi-Crop Pre-Harvest Yield Forecasting in India*.

Set `gate_calibration_states` for each fold to fit two weather/fusion blends: an
optical-coverage-only control and a structured gate that also sees the longest gap and
missing fractions by growth window. Experts and gap donors use only the training states;
blend parameters use separate, earlier calibration states. Both blends fall back exactly to
their weather expert when no optical observation is usable. This is not served by KrishiOS.

Before scoring, choose the primary crop-season/cutoff contrasts and a practical maximum
clean-input MAE cost. Use `paired_mae.csv` to test whether random deletion understates the
penalty, and `method_mae.csv` to test whether the structured gate beats the coverage-only
control and both single experts on the exact same rows. Positive `improvement` favors the
structured gate. Report separately on paired deletions and naturally incomplete seasons;
report exclusions, cluster counts, clean-input cost, and sensitivity to the quality threshold.
The small-cluster bootstrap is exploratory; show per-state and per-year results as well.
Do not claim a method improvement if the clean trade-off or held-out results do not support it.

## Integrity rules

No metric, coverage count or latency appears in any report unless it was produced by code in
this folder and logged in `experiments/`. Raw datasets and large artifacts are never committed.
Licences are recorded in [DATA_SOURCES.md](DATA_SOURCES.md).
