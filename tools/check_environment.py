"""Check the Python imports needed for a selected CASTOR workflow."""

import argparse
from importlib import import_module

GROUPS = {
    "core": (
        "numpy",
        "scipy",
        "castor_model.screening.uncertainty",
        "castor_model.placement.replay",
    ),
    "spatial": (
        "rasterio",
        "pyproj",
        "shapely",
        "pandas",
        "pvlib",
        "castor_model.geospatial.sampling",
        "castor_model.placement.shade",
    ),
    "tabular": ("sklearn", "lightgbm", "tabicl", "castor_model.benchmarks.tabular"),
    "vision": (
        "torch",
        "torchvision",
        "timm",
        "rasterio",
        "castor_model.benchmarks.encoder",
        "castor_model.benchmarks.unet",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?", choices=GROUPS, default="core")
    args = parser.parse_args()
    failed = False
    for name in dict.fromkeys(GROUPS["core"] + GROUPS[args.group]):
        try:
            import_module(name)
        except (ImportError, OSError, RuntimeError) as error:
            print(f"FAIL  {name} ({type(error).__name__})")
            failed = True
        else:
            print(f"OK    {name}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
