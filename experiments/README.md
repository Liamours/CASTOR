# Experiments for issue #1

Four scripts, one for each task in issue #1. The scripts read the shared `ESCAPE-UI/data/` inputs and never write to them. Results go to `ESCAPE-UI/results/analyses/` and `ESCAPE-UI/results/inference/{task}/{city}/`, not to this repository.

| Task | Script | What it does |
|---|---|---|
| 1 `air_temperature_check` | `air_temperature_check.py` | Compares the Landsat surface temperature ranking with the Heat Watch air temperature survey in Kota Bandung. |
| 2 `surface_temperature_gaps` | `surface_temperature_gaps.py` | Builds measured surface temperature maps for five cities, counts gaps, and estimates gaps with LightGBM. Uses a 2 km block test and a whole-city test. |
| 3 `shade_simulation` | `shade_simulation.py` | Computes shade hours and mean radiant temperature (SOLWEIG) for a 2 km × 2 km area of central Bandung on a 4 m grid. Can also propose street-tree positions. |
| 4 `air_cooling_scenarios` | `air_cooling_scenarios.py` | Runs InVEST Urban Cooling for five cities: current conditions, a calibration and test in Bandung, and one scenario per project type. |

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
| lightgbm | 4.7.0 (Task 2) |
| umep | 0.0.1b47 (Task 3) |
| pvlib | 0.16.2 (Task 3) |
| psutil | 7.2.2 (Task 3) |
| natcap.invest | 3.21.0 (Task 4) |
| GDAL Python bindings | 3.10.2 (Task 4; on Windows, a prebuilt wheel) |

Notes:
- **Import order (Task 3).** On Windows, `umep` (through `pvlib`) must be imported before any GDAL-linked library. `shade_simulation.py` keeps that order in an `isort: off` block.
- **UMEP patch (Task 3).** `umep` 0.0.1b47 returns 1-element arrays from `sun_position`, which NumPy 2 refuses. `shade_simulation.py` wraps that function so it returns scalars.
- **InVEST extent (Task 4).** InVEST crops rasters to the bounding box of the area of interest. `air_cooling_scenarios.py` therefore passes the whole padded grid as the area of interest and computes district means itself.

The scripts import `castor_model` from `src/` (evaluation splits and metrics, Landsat masking and albedo).
