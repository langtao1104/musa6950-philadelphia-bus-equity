# Bus Stop Distribution and Income-Based Spatial Equity in Philadelphia

Lang Tao — MUSA 6950 final project

**Project website:** https://langtao1104.github.io/musa6950-philadelphia-bus-equity/

## Start here

- [Presentation slides](MUSA6950_Final_Presentation_Lang_Tao.pptx).
- [Final report (PDF)](MUSA6950_Final_Report_Lang_Tao.pdf): five pages, including figures and source links.
- [Editable report (Word)](MUSA6950_Final_Report_Lang_Tao.docx).
- [Executed notebook](Philadelphia_Bus_Equity_Final.ipynb): source code, methods and saved outputs.
- [Readable notebook export](Philadelphia_Bus_Equity_Final.html): open locally in a browser without running Python.
- [Python script](Philadelphia_Bus_Equity_Final.py): the same notebook code cells exported in order.
- [Recorded results](results/analysis_20261130_220720_635760/): tables, figures, spatial data, model objects and audit records.

## Research question

Does median household income improve prediction of bus stop density after accounting for population density and the share of households without a vehicle?

The analysis measures the distribution of boarding locations. It does not measure service frequency or establish whether the transit system is fair overall.

## Main results

The dataset contains 7,690 boarding stops in 408 Philadelphia census tracts; 375 tracts enter modeling. A fixed split of 3 km geographic groups contains 200 training, 74 validation and 101 test tracts, with seed 42 and no buffer between adjacent groups.

Adding income lowers test MAE by 4.3% for linear regression and 9.0% for random forest. The validation-selected random forest with income has test MAE 13.82 stops per land km² and R² 0.419. Linear regression with income has slightly better test scores (MAE 13.71; R² 0.479); the primary model was not changed after testing. These are results from one split without significance tests.

## Reproduce

1. Extract this entire folder, keeping its relative structure.
2. Use an existing Python environment with pandas, NumPy, GeoPandas, matplotlib, scikit-learn, requests, joblib, IPython and Jupyter available. Check `sys.executable` rather than relying on a kernel display name. Exact recorded versions are in the results folder's `environment.json`.
3. Open `Philadelphia_Bus_Equity_Final.ipynb` with this folder as the working directory and run cells in order. The notebook prints the interpreter and output directory. Alternatively, run the `.py` script from this folder in the same environment.
4. When the existing source cache is absent, the code downloads the documented snapshots into `source_data` (about 140 MB). No package installation is performed. Each run writes a separate timestamped results folder.
5. Preserve the reported snapshot in `results/analysis_20261130_220720_635760`. Compare a new run's downloaded sources against this snapshot's `source_manifest.json`. Do not replace the original files when diagnosing a changed upstream download.

The supplied notebook retains its prior execution outputs; opening it does not require retraining. The submission check recalculated MAE and R² from the saved test predictions and checked group separation. Reproducing the fixed evaluation is not an invitation to tune against test outcomes.

## Files supporting the report

| File within the recorded results folder | Purpose |
| --- | --- |
| `tract_analysis_all.csv`, `tract_analysis.geojson` | All 408 tracts and calculated indicators |
| `excluded_tracts.csv` | Exclusions and reasons |
| `model_data_with_split.csv` | Exact 375-tract model sample and geographic split |
| `validation_model_comparison.csv` | Validation scores used to select settings |
| `evaluation_protocol.json` | Choices fixed before test evaluation |
| `final_model_comparison.csv`, `test_predictions.csv` | Test metrics and individual predictions |
| `income_predictive_value.csv`, `income_group_summary.csv` | Income comparisons |
| `*.png` | Maps and result figures |
| `source_manifest.json`, `environment.json`, `data_audit.json` | Source URLs/hashes, environment and audit |
| `final_models.joblib` | Fitted models from this project's recorded run |

## Data sources and scope

- [SEPTA GTFS archive v202503161](https://github.com/septadev/GTFS/releases/tag/v202503161): scheduled boarding service during March 24–30, 2025; route types 3 and 11. The Route 36 bus segment is coded as type 0 and excluded, omitting nine additional stops in three training tracts.
- [ACS 2020–2024 five-year tables](https://www2.census.gov/programs-surveys/acs/summary_file/2024/table-based-SF/): B01003, B19013 and B08201.
- [TIGER/Line 2024 tract file](https://www2.census.gov/geo/tiger/TIGER2024/TRACT/tl_2024_42_tract.zip): Pennsylvania tracts filtered to Philadelphia County.
- [MUSA 6950 course repository](https://github.com/xiaojianggis/ai-urban-sustainability): course context for vector analysis, regression and random forests. GTFS parsing and geographic grouping are project-specific implementations.

Raw source archives are not redistributed in this package. Their source terms continue to apply; public availability is not a blanket redistribution license.

## GitHub presentation

The project website is served by GitHub Pages from the main branch root: https://langtao1104.github.io/musa6950-philadelphia-bus-equity/

The site presents the question, methods, maps, results and limitations, with downloads of the report, slides, notebook and analysis data. Its figures and numbers come from the recorded analysis; it does not retrain models in the browser. `index.html`, `style.css` and `site.js` use no build step or external JavaScript libraries.

## Assistance disclosure

AI assistance was used for code development, result checks and drafting. Reported calculations are supported by the executed notebook and saved results. The limitations and observed-network interpretation apply to all outputs.

## Publication notes

Machine-specific home paths were replaced with relative paths in the public notebook outputs. Analysis code, numerical results and figures were not changed. The original source-data terms apply to derived datasets; see the source links above. This project does not assign a new license to third-party data.
