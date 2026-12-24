"""Task 6 (project_prices): turn the price table into a cost per tree or per m2.

Prices come from the table written for Task 6 (Bandung 2026 decrees). How often
and how much of each item a project needs is an assumption, listed in RECIPES.

    python experiments/project_prices.py --prices project_prices-YYMMDD.csv --out FILE
"""

import argparse

import pandas as pd

YEARS = 10
# item id: quantity per tree or per m2 over ten years, for low, middle, high.
TREE = {
    "low": {"plant_3_5cm": 1, "water_tree_hose": 120, "feed_tree": 10, "prune_s": 10},
    "middle": {
        "plant_5_7cm": 1,
        "water_tree_truck": 240,
        "feed_tree": 20,
        "prune_s": 5,
        "prune_m": 5,
        "break_concrete": 0.1,
        "dig_soil": 0.5,
        "haul_5km": 0.6,
    },
    "high": {
        "plant_park_tree": 1,
        "water_tree_truck": 540,
        "feed_tree": 40,
        "prune_m": 10,
        "break_concrete": 0.1,
        "dig_soil": 1.0,
        "haul_5km": 1.1,
    },
}
GROUND = {"break_concrete": 0.08, "haul_5km": 0.08, "grass_with_soil": 1}
CARE = {"water_grass": 120, "mow": 240, "feed_grass": 20}
PAVING = {
    "low": {**GROUND, "mow": 240},
    "middle": {**GROUND, "topsoil": 0.11, "turf": 1, **CARE},
    "high": {
        **GROUND,
        "topsoil": 0.21,
        "turf": 1,
        "water_grass": 360,
        "mow": 240,
        "feed_grass": 40,
    },
}
LAYERS = {"membrane": 1, "geotextile": 1, "grass_with_soil": 1}
ROOF = {
    "low": {**LAYERS, "mow": 240},
    "middle": {**LAYERS, "turf": 1, **CARE},
    "high": {
        **LAYERS,
        "turf": 1,
        "membrane": 2,
        "water_grass": 1200,
        "mow": 240,
        "feed_grass": 40,
    },
}
RECIPES = {"street_trees": TREE, "depave_parking": PAVING, "green_roof": ROOF}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--prices", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    price = pd.read_csv(a.prices).dropna(subset=["item_id"]).set_index("item_id")
    rows = []
    for project, cases in RECIPES.items():
        for case, recipe in cases.items():
            for item, n in recipe.items():
                rows.append(
                    {
                        "project_type": project,
                        "case": case,
                        "item_id": item,
                        "quantity_over_10_years": n,
                        "price_rp": price.price_rp[item],
                        "cost_rp": round(n * price.price_rp[item]),
                    }
                )
    d = pd.DataFrame(rows)
    d.to_csv(a.out, index=False)
    print(d.groupby(["project_type", "case"], sort=False).cost_rp.sum().to_string())


if __name__ == "__main__":
    main()
