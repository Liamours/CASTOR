# CASTOR

**ESCAPE UI 2026 · Insightnovation Essay Competition (IEC)**

This repository contains the experimental code and technical documentation for the CASTOR competition submission. The project evaluates where to provide shade at public transport stops and which sites to inspect first.

## Site screening and verification

Which stops should a field team inspect when it has limited time? CASTOR studies how that choice changes with the way a satellite image is sampled, the dates available for analysis and the evidence still missing at each stop.

The Python library connects three decisions. It ranks candidate sites, evaluates passenger exposure and shade options, then compares inspection strategies under a common staff-time budget. A separate benchmark package evaluates heat predictions. Each study can run independently with caller-supplied inputs.

[Architecture](docs/architecture.md) · [Installation and tools](docs/development.md) · [Technical reference](docs/screening.md) · [Model benchmarks](docs/benchmarks.md)

## Research questions

| Study | Question | Implementation |
| --- | --- | --- |
| [E1 · Location sensitivity](docs/screening.md#e1-location-sensitivity) | Which candidates enter or leave a shortlist when the sampling location changes? | [Sampling](src/castor_model/geospatial/sampling.py) and [ranking](src/castor_model/screening/ranking.py) |
| [E2 · Ranking uncertainty](docs/screening.md#e2-ranking-uncertainty) | How often does each candidate qualify when observation dates are resampled? | [Resampling](src/castor_model/screening/uncertainty.py) |
| [E3 · Passenger exposure](docs/placement.md#e3-passenger-exposure) | How much waiting time do passengers spend in direct sun? | [Exposure](src/castor_model/placement/exposure.py) |
| [E4 · Shade geometry](docs/placement.md#e4-shade-geometry) | How much of the waiting area could a proposed intervention shade during service hours? | [Projection and validation](src/castor_model/placement/shade.py) |
| [E5 · Verification policy](docs/placement.md#e5-verification-policy) | Which inspection strategy identifies the most independently confirmed sites within budget? | [Decision replay](src/castor_model/placement/replay.py) |

## Quick start

From the repository root, use Python 3.12 and uv to check the core imports and run the tests. These commands use a POSIX shell.

```sh
export PYTHONPATH="$PWD/src"
uv run --no-project --python 3.12 --with numpy --with scipy python tools/check_environment.py
uv run --no-project --python 3.12 --with numpy --with scipy --with pandas python -m unittest discover -s tests
```

For a first analysis, start with [two aligned score vectors](docs/screening.md#comparing-shortlists). For an inspection study, start with the [evidence contract](docs/placement.md#evidence-contract). The [development guide](docs/development.md) covers spatial libraries and optional model dependencies.

## Scope

The repository contains source code, tests, tools and technical documentation. Supply observations, study settings and any model weights separately. The functions return estimates and decision records in memory. Keep site identifiers, observation logs and derived outputs in your own working environment.

A surface temperature ranks potential sites. Field evidence determines feasibility. A projected shadow estimates coverage. Claims about cooling require independent temperature measurements.
