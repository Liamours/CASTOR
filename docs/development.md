# Development and tooling

[Overview](../README.md) · [Architecture](architecture.md) · [Benchmark requirements](benchmarks.md)

## Environment

Run commands from the repository root in a POSIX shell. Set the import path once per shell. Python 3.12 is the reference interpreter. The source layout supports direct imports without an installation step.

```sh
export PYTHONPATH="$PWD/src"
```

Choose the smallest set of dependencies for the work. The commands below use uv to resolve an isolated environment for each invocation. Reuse the same dependency flags when running your own analysis scripts.

| Group | Additional packages | Covers |
| --- | --- | --- |
| `core` | NumPy, SciPy | Ranking, resampling, exposure, replay and core tests |
| `spatial` | pandas, Rasterio, pyproj, Shapely 2 and pvlib | Raster access, footprint intersections and solar projection |
| `tabular` | scikit-learn, LightGBM, TabICL | Tabular prediction and residual models |
| `vision` | PyTorch, torchvision, timm, Rasterio | Transformer and U-Net modules |

Every group includes the core imports. [check_environment.py](../tools/check_environment.py) reports each import and exits with a nonzero status if one fails. An import check cannot establish device availability, checkpoint compatibility or training capacity.

```sh
uv run --no-project --python 3.12 --with numpy --with scipy --with pandas --with rasterio --with pyproj --with 'shapely>=2' --with pvlib python tools/check_environment.py spatial
```

For model work, install the corresponding group in a compatible environment and run the checker with `tabular` or `vision`. Select matching PyTorch and torchvision builds for the intended hardware. The U-Net training loop uses CUDA. The tabular estimators require caller-supplied settings and local weights for TabICL.

## Tests

```sh
uv run --no-project --python 3.12 --with numpy --with scipy --with pandas python -m unittest discover -s tests -v
```

The tests construct arrays and logical states in memory. [Screening tests](../tests/test_screening.py) check tie allocation, overlap bounds and missing draws. [Placement tests](../tests/test_placement.py) exercise incomplete evidence and capacity limits. [Evaluation tests](../tests/test_evaluation.py) check spatial separation and temporal order. They require neither field records nor trained models.

Keep Python assertions enabled. Several numerical and split checks use `assert`. Run the following checks after moving a module or changing an import.

```sh
uv run --no-project --with ruff ruff check --isolated --select E9,F,I src tests tools
uv run --no-project --with ruff ruff format --check src tests tools
```

## Extending the library

Keep model dependencies in the benchmark package. New sampling methods should preserve the same date and site axes. New policies must share the action menu, clocks, budget and evidence rules. Add a test for missing evidence and verify that held-out labels remain inaccessible during selection.

Record software versions, random seeds, cohort rules, input provenance and model settings alongside the private run. The commands above resolve dependencies and do not pin a historical experiment environment.
