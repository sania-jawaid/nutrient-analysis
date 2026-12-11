"""Build a small offline nutrient-analysis snapshot from the saved 50K sample.

This exporter does not load model weights, touch OCR caches, or scan the full OFF export.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
import sys

import pandas as pd
import numpy as np
import plotly.express as px
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data"
if not DEFAULT_DATA_DIR.exists():
    DEFAULT_DATA_DIR = ROOT.parent / "nutrition_extraction_solution" / "data"
DATA_DIR = Path(__import__("os").environ.get("NUTRITION_DATA_DIR", str(DEFAULT_DATA_DIR))).resolve()
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nutrition_extraction.nutrient_analysis import (  # noqa: E402
    category_profiles,
    nutrient_availability,
    nutrient_relationships,
    numeric_nutrients,
)


def _script_json(value: object) -> str:
    def clean(item):
        if isinstance(item, dict):
            return {str(key): clean(child) for key, child in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(child) for child in item]
        if isinstance(item, np.generic):
            item = item.item()
        if isinstance(item, float) and not np.isfinite(item):
            return None
        return item

    return (json.dumps(clean(value), ensure_ascii=True, allow_nan=False, separators=(",", ":"))
            .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))


def build_payload() -> dict:
    sample_path = DATA_DIR / "openfoodfacts_eda_enriched.csv"
    products = pd.read_csv(sample_path, dtype={"code": "string"}, low_memory=False)
    availability, by_category = nutrient_availability(products)
    profiles = category_profiles(products)
    records, checks = nutrient_relationships(products, sugar_rounding_tolerance_g=0.1)
    numeric = numeric_nutrients(products)

    distributions: dict[str, dict[str, dict]] = {}
    for field in numeric.columns:
        finite = numeric[field].dropna()
        if finite.empty:
            continue
        variants = {}
        plots = {
            "Histogram": px.histogram(numeric, x=field, nbins=35, title=f"{field} · finite saved values"),
            "Box plot": px.box(numeric, y=field, title=f"{field} · finite saved values"),
            "Violin plot": px.violin(numeric, y=field, box=True, title=f"{field} · finite saved values"),
        }
        for kind, figure in plots.items():
            variants[kind] = json.loads(figure.to_json())
        distributions[field] = variants

    category_availability = by_category.to_dict(orient="records")
    return {
        "sample_rows": len(products),
        "source_name": sample_path.name,
        "source_note": "Saved first-export 50K rows; not a random or database-representative sample.",
        "fields": numeric.columns.tolist(),
        "availability": availability.to_dict(orient="records"),
        "category_availability": category_availability,
        "profiles": profiles.to_dict(orient="records"),
        "checks": checks.to_dict(orient="records"),
        "flagged": records.loc[records["any_validation_flag"]].head(100).to_dict(orient="records"),
        "distributions": distributions,
        "correlations": json.loads(numeric.corr(min_periods=3).to_json(orient="split")),
        "scatter": {
            "sugars_carbohydrates": json.loads(px.scatter(
                records.sample(n=min(10_000, len(records)), random_state=42),
                x="carbohydrates_100g", y="sugars_100g",
                color=records.sample(n=min(10_000, len(records)), random_state=42)["sugars_exceed_carbohydrates"].map(
                    {True: "Review flag", False: "Within tolerance"}),
                title="Sugars vs carbohydrates · tolerance 0.1 g/100 g",
            ).to_json()),
        },
    }


def export() -> Path:
    payload = build_payload()
    template_path = ROOT / "src/nutrition_extraction/nutrient_dashboard_offline.html"
    template = template_path.read_text(encoding="utf-8")
    before, after = template.split("__NUTRIENT_JSON__", 1)
    before = before.replace("/*__PLOTLY__*/", get_plotlyjs())
    destination = ROOT / "outputs/presentation/nutrient_analysis_dashboard.html"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(before + _script_json(payload) + after, encoding="utf-8")
    print(f"Created {destination} ({destination.stat().st_size:,} bytes); {len(payload['fields'])} fields; no model inference.")
    return destination


if __name__ == "__main__":
    export()
