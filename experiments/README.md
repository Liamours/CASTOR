# Experiments for issues #1 to #9

Each task has its own script. The scripts read the shared `ESCAPE-UI/data/` inputs and never write to them. Results go to `ESCAPE-UI/results/analyses/` and `ESCAPE-UI/results/inference/{task}/{city}/`, not to this repository.

| Task | Script | What it does |
|---|---|---|
| 1 `air_temperature_check` | `air_temperature_model.py` | Predicts air temperature in Kota Bandung from all seven listed datasets (189 multi-scale features, 0 dropped pixels) and tests it on 1 km blocks (unbuffered and 500 m buffered), against fair inner-CV-tuned surface temperature, land-cover linear, and Shandas et al. 2019 RF (+ coordinate-augmented RF) baselines. |
| 2 `surface_temperature_gaps` | `surface_temperature_model.py` | Fills missing Landsat surface temperature in five cities, with a 90% interval per pixel. Tests: copied cloud shapes, 2 km blocks, the outline of the Banjarmasin gap, and a left-out city. In the last three, LightGBM and the random forest get the training rows and map features of our model. |
| 3 `shade_simulation` | `shade_substitute.py` | Fast substitute for SOLWEIG, tested on 1 km tiles left out of training. |
| 3 `shade_simulation` | `planting_proposal.py` | Planting positions beside the road, for approval. It simulates nothing. |
| 3 `shade_simulation` | `shade_checks.py` | Tests the substitute on clear days it was not trained on, and simulates the proposed trees. |
| 4 `air_cooling_scenarios` | `air_cooling_model.py` | Cooling per project type and district. Tests our model, with and without position, and InVEST on left-out blocks, and measures which input matters most. The °C values use the model without position. Reads `features_v3.npz` of Task 1. |
| 6 `project_prices` | `project_prices.py` | Turns the price table into a cost per tree or per m². |
| 8 `tree_carbon_scenarios` | `tree_carbon_scenarios.py` | Carbon of 100 street trees after 5 and 10 years, with a ranking of the uncertain inputs. |
| 9 `end_to_end_plan` | `castor_plan.py`, `configs/` | From candidate sites and a budget to a spending plan. A new city needs its own candidate and configuration file only. |
| 10 `degraded_conditions` | `degraded_conditions.py` | The Task 9 allocator, a ranked list and the original plan under missing inputs, refused sites and wrong assumptions. All three replace sites and spend the money left by the same rules. |
| 11 `budget_allocation` | `budget_allocation.py` | Our allocation against simple rules, an exact solver and NSGA-II at seven budgets. |
| 4 `air_cooling_scenarios` | `cooling_refit.py` | A tuned cooling model and the Shandas forest with the same inputs. The tuned model was not better. |
| 9 `end_to_end_plan` | `residents.py` | Adds the residents near each site to the candidate file. `castor_plan.py` then counts cooling times residents. |
| Five cities | `run_city.py` | All plan predictions of one city with its own prices, watering days and tree species, and the joined table of all cities. |
| Five cities | `plan_costs.py`, `plan_compare.py` | Reserve, yearly funding, smaller budgets and district share. The plan against hottest areas first and against a plan without residents. |
| Five cities | `cooling_transfer.py` | Applies the Bandung cooling model to other cities and tests it: parts of Bandung left out, old measurements and weather stations. The transfer failed. |
| Extra `planning_interactions` | `planning_interactions.py` | Harder planning test: cooling depends on nearby tree cover and residents, and its true curve is unknown. Needs `numba`. |
| Extra `uncertain_prices` | `uncertain_prices.py` | A fixed plan with a reserve, a staged plan and a ranked list when prices are uncertain. |
| Extra `changing_conditions` | `changing_conditions.py` | The Bandung plan after a drought, a wetter year, a fire that removes sites, and with new project types. |
| 12 `ground_truth_benchmarks` | `benchmarks.py` | Rebuilds the benchmark tables from the newest score tables of the other tasks. |

Tasks 1 to 4 also have a first version, from before the issues were rewritten. The new scripts still use its outputs:

| Task | First version | Still used for |
|---|---|---|
| 1 | `air_temperature_check.py` | The table of measured pixels |
| 2 | `surface_temperature_gaps.py` | Map features and measured maps for each city |
| 3 | `shade_simulation.py` | Running SOLWEIG on each tile |
| 4 | `air_cooling_scenarios.py` | Land cover grids and running InVEST |

Task 7 is a table of published values and has no script. Task 5 is covered by Task 11.

Each script's docstring lists its stages and arguments, and `--help` shows them as well. Settings are written to `{task}-{YYMMDD}_settings.json` before a script is run.

## Environment

The scripts were run with Python 3.12.16 on Windows, with these packages:

| Package | Version |
|---|---|
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| rasterio | 1.5.2 |
| geopandas | 1.2.1 |
| pyogrio | 0.13.0 |
| pyproj | 3.8.0 |
| shapely | 2.2.0 |
| scipy | 1.18.1 |
| matplotlib | 3.11.2 |
| lightgbm | 4.7.0 (Tasks 1, 2, 3 and 4) |
| scikit-learn | 1.10.0 (Tasks 1, 2 and 4) |
| pymoo | 0.6.2 (Task 11) |
| umep | 0.0.1b47 (Task 3) |
| pvlib | 0.16.2 (Task 3) |
| psutil | 7.2.2 (Tasks 2 and 3) |
| natcap.invest | 3.21.0 (Task 4) |
| GDAL Python bindings | 3.10.2 (Task 4; on Windows, a prebuilt wheel) |

Notes:
- **Import order (Task 3).** On Windows, `umep` (through `pvlib`) must be imported before any GDAL-linked library. `shade_simulation.py` keeps that order in an `isort: off` block.
- **UMEP patch (Task 3).** `umep` 0.0.1b47 returns 1-element arrays from `sun_position`, which NumPy 2 refuses. `shade_simulation.py` wraps that function so it returns scalars.
- **InVEST extent (Task 4).** InVEST crops rasters to the bounding box of the area of interest. `air_cooling_scenarios.py` therefore passes the whole padded grid as the area of interest and computes district means itself.

- **Threads (Task 2).** Set the environment variable `CASTOR_THREADS` to limit the processor threads (default 8).
- **Prices (Task 6).** The Bandung decrees are scans. We read them with `rapidocr` 3.10.1 and checked each price on the page image.

The scripts import `castor_model` from `src/` (evaluation splits and metrics, Landsat masking and albedo).
