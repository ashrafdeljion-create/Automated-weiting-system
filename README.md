# Survey weighting and visualization

A Streamlit application for importing SPSS survey files, fitting survey weights
to demographic or custom targets, reviewing diagnostics, and exporting a
weighted SPSS file and reports.

## Project files

- `app.py` — Streamlit interface, target mapping, validation, and exports.
- `weighting_engine.py` — post-stratification, IPF raking, calibration, trimming,
  normalization, and diagnostics.
- `visuals.py` — interactive Plotly comparison, weight distribution, and
  residual-margin charts.
- `utils.py` — Stats SA and modular benchmark loading, SPSS metadata handling,
  and report utilities.
- `.streamlit/config.toml` — navy-and-turquoise Streamlit theme with light and
  dark palettes.
- `assets/plus94_research_logo.png` — Plus 94 Research logo displayed in the
  app header. Include this file when sharing or deploying the app.
- `data/` — archived official Stats SA benchmark CSV and PDF.
- `benchmarks/example_schema.json` — illustrative modular benchmark schema;
  its percentages are not official targets.
- `test_weighting.py` — unit tests for benchmark and weighting behavior.

## Run locally

Python 3.12 is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, then drag a `.sav` file into the
uploader. The app reads variable labels, value labels, and SPSS user-missing
definitions. It preserves those supported metadata fields when writing the
weighted `.sav` output and adds a labeled weight variable.

The `.streamlit/config.toml` file provides navy-and-turquoise light and dark
dashboard palettes. Include this file when deploying so the hosted app uses the
same palette. Restart Streamlit after changing theme settings.

Run the tests with:

```powershell
python -m unittest
```

## Weighting workflow

1. Select the weighting method and benchmark source.
2. Map survey categories to Stats SA categories, or select custom survey
   variables and enter/upload targets.
3. Review missing or unmapped responses. Choose whether incomplete records
   should be excluded; excluded records receive a blank weight.
4. Choose weight trimming and the normalization total. Trimming is followed by
   constrained renormalization so the final weights still sum to `n` or, when
   a complete Stats SA benchmark is retained, the Stats SA population total `N`.
5. Calculate and review the diagnostics, distribution charts, and residual
   margin errors before downloading the outputs.

### Methods

- **Post-stratification / cell weighting:** matches the exact joint target cells.
  Positive target cells with no sample respondents cannot be created by
  weighting; the app can optionally restrict the result to represented cells.
- **Raking / RIM:** uses `ipfn` to iteratively match multiple marginal
  distributions. It reports convergence and final margin errors.
- **Linear / GREG calibration:** uses the requested `samplics` calibration
  implementation. Linear calibration can produce non-positive weights for
  incompatible controls; in that case, revise the targets or use another
  estimator.
- **Bounded logit calibration:** fits marginal controls while constraining
  adjustment factors. Positive bounds cannot attain a zero-percent target.

Trimming caps are expressed as multiples of the requested final mean weight.
Percentile trimming uses the selected percentiles of the fitted weight
distribution. The final weights are rescaled subject to the selected bounds.
If the requested total is infeasible under chosen caps, the app reports an
error instead of silently violating the caps or total.

**Maintenance note:** Samplics is archived and no longer maintained. It is
included because the application requirements requested it; verify its
compatibility and estimator behavior before relying on it for a production
study. The application does not calculate complex-survey standard errors.

## Targets

The built-in Stats SA population estimates provide age, sex, and province
targets, plus national population-group targets. The provincial benchmark in
the archived table does not provide provincial population-group splits.
Household and personal income are not available in this benchmark; use targets
from a reputable, documented source rather than treating sample proportions as
population figures. The root folder also contains example raking and
post-stratification target CSVs.

Custom target CSV formats:

- **Raking and calibration:** `variable,category,target_percent`; each selected
  variable must have one row per included category and its percentages must sum
  to 100.
- **Post-stratification:** one column per selected survey variable plus
  `target_percent`; each joint cell must be unique and the percentages must sum
  to 100.

These formats are not interchangeable. A marginal file cannot provide exact
joint post-stratification cells, and the app does not invent a joint table by
assuming the variables are independent.

The app can download a template based on the included sample categories. Those
sample-based values are starting points only, not verified benchmarks.

The live Stats SA publication is fetched when available and cached for one day.
If it cannot be reached, the app falls back to the official benchmark archive
in `data/`. The source year and download links are shown in the app.

### Modular benchmark sources

Select **Upload modular benchmark sources** to load multiple metadata-bearing
JSON, CSV, or Excel files together. The app lets you select a primary
demographic anchor (defaulting to a `StatsSA_MYPE` source when present), then
route each survey variable to any uploaded source that supplies its benchmark
dimension. This supports core demographic margins and secondary SEM, LSM,
income, employment, and urban/rural margins without changing the weighting
engines.

JSON files use the following shape:

```json
{
  "source_name": "BRC_ES_2026",
  "release_year": 2026,
  "universe_definition": "Adults 18+",
  "marginal_targets": {
    "Sex": {"Female": 50.0, "Male": 50.0},
    "SEM": {"Lower": 35.0, "Middle": 45.0, "Higher": 20.0}
  }
}
```

`marginal_targets` can use proportions summing to `1.0` or percentages
summing to `100.0`. CSV files use `source_name`, `release_year`,
`universe_definition`, `variable`, `category`, and `target_percent` columns
(metadata is repeated on each row). Excel files use a `Metadata` tab with
`key,value` rows and a `marginal_targets` tab with `variable,category,
target_percent` columns. Metadata is required and retained per weighting rim.

Category harmonization includes common population-group and province aliases.
For age margins, select the survey universe. Targets are filtered to that age
floor and re-normalized; if a target age band crosses the survey floor (for
example `15-19` for an `18+` sample), the app rejects it rather than inventing
an unsupported within-band estimate. Use target data with a split band such as
`15-17` and `18-19` in that case.

Before weighting, every active marginal rim is audited to sum to `1.0` or
`100.0` within `1e-6`. The Excel report includes a **Benchmark provenance**
sheet listing the source name, release year, universe, and source role for
each variable. Legacy custom targets remain supported and are marked as
user-provided without source metadata.

## Deploy on Streamlit Community Cloud

1. Push the project files to a GitHub repository.
2. In Streamlit Community Cloud, select that repository, branch, and `app.py`.
3. Deploy. The platform installs packages from `requirements.txt`.
4. Keep survey uploads and generated weighted files private; do not commit them.
   The `.gitignore` excludes `.sav` files and generated report files by default.

No secrets are required for the built-in benchmark fetch. For other integrations,
store credentials in Streamlit secrets and never commit `.streamlit/secrets.toml`.
