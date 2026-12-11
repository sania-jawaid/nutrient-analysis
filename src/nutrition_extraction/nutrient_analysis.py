"""Reusable, non-mutating nutrition availability, relationship, and validation analysis.

All rules are review signals, not automatic corrections. Source values are retained;
missing/invalid/non-finite values remain missing. Category labels are multi-label.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

NUTRIENT_SUFFIXES = ("_100g", "_100ml", "_serving")
MACROS = ("fat_100g", "proteins_100g", "carbohydrates_100g", "sugars_100g")
MICRONUTRIENT_PREFIXES = ("vitamin-", "potassium_", "calcium_", "iron_")
GRAMS_PER_100G = {
    "fat_100g", "saturated-fat_100g", "trans-fat_100g", "carbohydrates_100g",
    "sugars_100g", "fiber_100g", "proteins_100g", "salt_100g", "sodium_100g",
}


def numeric_nutrients(frame: pd.DataFrame) -> pd.DataFrame:
    """Return finite numeric nutrition columns without modifying ``frame``."""
    columns = [str(column) for column in frame.columns if str(column).endswith(NUTRIENT_SUFFIXES)]
    if not columns:
        return pd.DataFrame(index=frame.index)
    return frame[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _labels(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        parts = value
    elif pd.isna(value):
        return []
    else:
        parts = re.split(r"[,|]", str(value))
    labels: dict[str, str] = {}
    for part in parts:
        label = str(part).strip()
        if label and label.casefold() not in {"nan", "none", "null", "undefined", "n/a", "na"}:
            labels.setdefault(label.casefold(), label)
    return list(labels.values())


def category_membership(frame: pd.DataFrame, category_column: str = "categories") -> pd.DataFrame:
    """One row per product/category label. Products with multiple categories repeat."""
    if category_column not in frame:
        return pd.DataFrame(columns=["row_index", "category"])
    rows = [{"row_index": index, "category": label}
            for index, value in frame[category_column].items() for label in _labels(value)]
    return pd.DataFrame(rows, columns=["row_index", "category"])


def nutrient_availability(frame: pd.DataFrame, *, category_column: str = "categories",
                          top_categories: int = 20, min_category_products: int = 30
                          ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return overall and category-level finite-value reporting percentages.

    Category percentages use each category's unique product rows as denominator.
    Multi-label products contribute to each applicable category by design.
    """
    numeric = numeric_nutrients(frame)
    overall = pd.DataFrame([
        {"field": field, "reported": int(numeric[field].notna().sum()), "products": len(frame),
         "reporting_percent": float(numeric[field].notna().mean() * 100) if len(frame) else np.nan}
        for field in numeric.columns
    ])
    membership = category_membership(frame, category_column)
    if membership.empty or numeric.empty:
        return overall, pd.DataFrame(columns=["category", "products", "field", "reported", "reporting_percent"])
    counts = membership.groupby("category")["row_index"].nunique().sort_values(ascending=False)
    categories = counts.loc[counts.ge(min_category_products)].head(top_categories).index
    rows = []
    for category in categories:
        indices = membership.loc[membership["category"].eq(category), "row_index"].unique()
        subset = numeric.loc[indices]
        for field in numeric.columns:
            reported = int(subset[field].notna().sum())
            rows.append({"category": category, "products": len(indices), "field": field,
                         "reported": reported, "reporting_percent": 100 * reported / len(indices)})
    return overall, pd.DataFrame(rows)


def nutrient_relationships(frame: pd.DataFrame, *, sugar_rounding_tolerance_g: float = 0.1,
                           ratio_tolerance: float = 0.20, absolute_tolerance_g: float = 0.1
                           ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return product-level derived ratios and auditable validation-flag counts.

    Sugars are flagged only when sugars > carbohydrates + the tolerance. Salt
    equivalence uses salt ~= sodium * 2.5. Energy uses Atwater 9/4/4 kcal/g on
    complete plausible macros. These are review screens, not regulatory verdicts.
    """
    numeric = numeric_nutrients(frame)
    result = pd.DataFrame(index=frame.index)
    for identity in ("code", "product_name", "categories", "countries"):
        if identity in frame:
            result[identity] = frame[identity]
    needed = ["carbohydrates_100g", "sugars_100g", "fat_100g", "saturated-fat_100g",
              "sodium_100g", "salt_100g", "proteins_100g", "energy-kcal_100g"]
    for field in needed:
        result[field] = numeric[field] if field in numeric else np.nan

    carbs, sugars = result["carbohydrates_100g"], result["sugars_100g"]
    result["sugars_exceed_carbohydrates"] = sugars.notna() & carbs.notna() & sugars.gt(carbs + max(0.0, sugar_rounding_tolerance_g))
    result["sugars_excess_g"] = (sugars - carbs).where(sugars.notna() & carbs.notna())
    fat, sat = result["fat_100g"], result["saturated-fat_100g"]
    result["saturated_fat_fraction"] = (sat / fat).where(fat.gt(0) & sat.notna())
    result["saturated_fat_exceeds_total_fat"] = sat.notna() & fat.notna() & sat.gt(fat + absolute_tolerance_g)
    result["sugar_fraction_of_carbohydrates"] = (sugars / carbs).where(carbs.gt(0) & sugars.notna())

    sodium, salt = result["sodium_100g"], result["salt_100g"]
    expected_salt = sodium * 2.5
    allowed = np.maximum(absolute_tolerance_g, expected_salt.abs() * ratio_tolerance)
    result["expected_salt_from_sodium_g"] = expected_salt
    result["salt_sodium_deviation_g"] = (salt - expected_salt).where(salt.notna() & sodium.notna())
    result["salt_sodium_outside_tolerance"] = salt.notna() & sodium.notna() & (salt - expected_salt).abs().gt(allowed)

    macros = result[["fat_100g", "carbohydrates_100g", "proteins_100g"]]
    plausible_macros = macros.notna().all(axis=1) & macros.ge(0).all(axis=1) & macros.le(100).all(axis=1)
    result["estimated_energy_kcal_100g"] = (9 * result["fat_100g"] + 4 * result["carbohydrates_100g"] + 4 * result["proteins_100g"]).where(plausible_macros)
    reported_energy = result["energy-kcal_100g"]
    result["energy_difference_kcal"] = (reported_energy - result["estimated_energy_kcal_100g"]).where(reported_energy.notna())
    result["energy_difference_percent"] = result["energy_difference_kcal"].abs().div(reported_energy.abs().replace(0, np.nan)) * 100
    result["energy_outside_20pct"] = result["estimated_energy_kcal_100g"].notna() & reported_energy.gt(0) & result["energy_difference_percent"].gt(20)

    negative, over_100 = pd.Series(False, index=frame.index), pd.Series(False, index=frame.index)
    gram_eligible = pd.Series(False, index=frame.index)
    for field in GRAMS_PER_100G:
        if field in numeric:
            negative |= numeric[field].lt(0)
            over_100 |= numeric[field].gt(100)
            gram_eligible |= numeric[field].notna()
    flags = {
        "negative_gram_per_100g": negative,
        "gram_per_100g_over_100": over_100,
        "sugars_exceed_carbohydrates_tolerance": result["sugars_exceed_carbohydrates"],
        "saturated_fat_exceeds_total_fat": result["saturated_fat_exceeds_total_fat"],
        "salt_sodium_conversion_outside_tolerance": result["salt_sodium_outside_tolerance"],
        "reported_vs_estimated_energy_over_20pct": result["energy_outside_20pct"],
    }
    eligible = {
        "negative_gram_per_100g": gram_eligible,
        "gram_per_100g_over_100": gram_eligible,
        "sugars_exceed_carbohydrates_tolerance": sugars.notna() & carbs.notna(),
        "saturated_fat_exceeds_total_fat": sat.notna() & fat.notna(),
        "salt_sodium_conversion_outside_tolerance": salt.notna() & sodium.notna(),
        "reported_vs_estimated_energy_over_20pct": result["estimated_energy_kcal_100g"].notna() & reported_energy.gt(0),
    }
    rules = {
        "negative_gram_per_100g": "Any negative value in named g/100g fields.",
        "gram_per_100g_over_100": "Any value >100 in named g/100g fields.",
        "sugars_exceed_carbohydrates_tolerance": f"sugars > carbohydrates + {sugar_rounding_tolerance_g:g} g/100g.",
        "saturated_fat_exceeds_total_fat": f"saturated fat > total fat + {absolute_tolerance_g:g} g/100g.",
        "salt_sodium_conversion_outside_tolerance": f"salt differs from sodium × 2.5 by >max({absolute_tolerance_g:g} g, {ratio_tolerance:.0%}).",
        "reported_vs_estimated_energy_over_20pct": "Reported kcal differs from 9×fat + 4×carbs + 4×protein by >20%; plausible complete macros only.",
    }
    checks = []
    for name, mask in flags.items():
        n = int(eligible[name].sum())
        checks.append({"check": name, "flagged_products": int(mask.sum()), "eligible_products": n,
                       "flagged_percent_of_eligible": 100 * mask.sum() / n if n else np.nan, "rule": rules[name]})
    result["any_validation_flag"] = pd.concat(flags, axis=1).any(axis=1)
    return result, pd.DataFrame(checks)


def category_profiles(frame: pd.DataFrame, *, category_column: str = "categories",
                      fields: tuple[str, ...] = ("fat_100g", "sugars_100g", "proteins_100g", "salt_100g"),
                      top_categories: int = 15, min_category_products: int = 30) -> pd.DataFrame:
    """Return multi-label category means and support for selected nutrients."""
    numeric = numeric_nutrients(frame)
    fields = tuple(field for field in fields if field in numeric)
    membership = category_membership(frame, category_column)
    if not fields or membership.empty:
        return pd.DataFrame(columns=["category", "products", "field", "mean", "median"])
    counts = membership.groupby("category")["row_index"].nunique().sort_values(ascending=False)
    rows = []
    for category in counts.loc[counts.ge(min_category_products)].head(top_categories).index:
        indices = membership.loc[membership["category"].eq(category), "row_index"].unique()
        for field in fields:
            values = numeric.loc[indices, field].dropna()
            rows.append({"category": category, "products": len(indices), "field": field,
                         "reported": int(values.size), "reporting_percent": 100 * values.size / len(indices),
                         "mean": float(values.mean()) if len(values) else np.nan,
                         "median": float(values.median()) if len(values) else np.nan})
    return pd.DataFrame(rows)
