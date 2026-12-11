import numpy as np
import pandas as pd

from nutrition_extraction.nutrient_analysis import category_profiles, nutrient_availability, nutrient_relationships, numeric_nutrients


def test_numeric_fields_keep_zero_and_drop_invalid_or_nonfinite_without_mutation():
    frame = pd.DataFrame({"code": ["001", "002", "003"], "fat_100g": [0, "bad", np.inf], "not_nutrient": [1, 2, 3]})
    before = frame.copy(deep=True)
    values = numeric_nutrients(frame)
    pd.testing.assert_frame_equal(frame, before)
    assert values["fat_100g"].iloc[0] == 0
    assert values["fat_100g"].iloc[1:].isna().all()
    assert "not_nutrient" not in values


def test_availability_percent_and_multilabel_category_denominators():
    frame = pd.DataFrame({"categories": ["Fruit, Snacks", "Fruit", "Snacks"],
                          "vitamin-c_100g": [1.0, None, 0.0], "calcium_100g": [None, 2.0, None]})
    overall, by_category = nutrient_availability(frame, top_categories=10, min_category_products=1)
    vitamin_c = overall.set_index("field").loc["vitamin-c_100g"]
    assert vitamin_c["reported"] == 2
    assert np.isclose(vitamin_c["reporting_percent"], 100 * 2 / 3)
    fruit = by_category.query("category == 'Fruit' and field == 'vitamin-c_100g'").iloc[0]
    assert fruit["products"] == 2 and fruit["reported"] == 1
    assert np.isclose(fruit["reporting_percent"], 50)


def test_relationship_flags_apply_rounding_tolerance_and_expected_rules():
    frame = pd.DataFrame({
        "code": ["rounding", "sugar_bad", "consistent", "salt_bad", "sat_bad", "energy_bad"],
        "categories": ["A"] * 6,
        "carbohydrates_100g": [10, 10, 30, 20, 20, 20], "sugars_100g": [10.05, 10.2, 10, 10, 10, 10],
        "fat_100g": [5, 5, 10, 5, 5, 5], "saturated-fat_100g": [2, 2, 3, 2, 6, 2],
        "proteins_100g": [2, 2, 5, 2, 2, 2], "salt_100g": [1.0, 1.0, 1.0, 4.0, 1.0, 1.0],
        "sodium_100g": [0.4, 0.4, 0.4, 0.4, 0.4, 0.4], "energy-kcal_100g": [83, 83, 210, 83, 83, 300],
    })
    records, checks = nutrient_relationships(frame, sugar_rounding_tolerance_g=0.1)
    assert records["sugars_exceed_carbohydrates"].tolist() == [False, True, False, False, False, False]
    assert np.isclose(records["sugar_fraction_of_carbohydrates"].iloc[2], 1 / 3)
    assert records["saturated_fat_exceeds_total_fat"].iloc[4]
    assert records["salt_sodium_outside_tolerance"].iloc[3]
    assert records["energy_outside_20pct"].iloc[5]
    counts = checks.set_index("check")
    assert counts.loc["sugars_exceed_carbohydrates_tolerance", "flagged_products"] == 1
    assert counts.loc["sugars_exceed_carbohydrates_tolerance", "eligible_products"] == 6
    assert not records["any_validation_flag"].iloc[0]


def test_category_profile_returns_support_and_summary():
    frame = pd.DataFrame({"categories": ["A, B", "A", "B"], "fat_100g": [1, 3, 5], "sugars_100g": [2, 4, 6]})
    profile = category_profiles(frame, min_category_products=1, top_categories=5)
    row = profile.query("category == 'A' and field == 'fat_100g'").iloc[0]
    assert row["products"] == 2
    assert row["mean"] == row["median"] == 2
