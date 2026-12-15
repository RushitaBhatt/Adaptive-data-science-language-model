import numpy as np
import pandas as pd
import pytest

from adslm import PreprocessingPipeline


def run(df, types, target=None, family="tree_based"):
    pipe = PreprocessingPipeline(df, types, target_column=target, target_model_family=family)
    return pipe, pipe.execute()


def test_missing_numbers_are_filled_with_the_median():
    df = pd.DataFrame({"x": [1.0, 2.0, None, 4.0, 100.0] * 10, "y": range(50)})
    _, out = run(df, {"x": "numerical", "y": "numerical"}, target="y")
    assert out["x"].isna().sum() == 0
    assert out["x"].median() == pytest.approx(3.0)


def test_columns_with_too_much_missing_data_are_dropped():
    df = pd.DataFrame({"sparse": [None] * 30 + list(range(20)), "x": range(50), "y": range(50)})
    pipe, out = run(df, {"sparse": "numerical", "x": "numerical", "y": "numerical"}, target="y")
    assert "sparse" not in out.columns
    assert pipe.dropped_columns == ["sparse"]


def test_target_is_never_imputed_rows_are_dropped():
    df = pd.DataFrame({"x": range(10), "y": [1.0, None, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]})
    _, out = run(df, {"x": "numerical", "y": "numerical"}, target="y")
    assert len(out) == 9
    assert out["y"].isna().sum() == 0


def test_categorical_values_are_filled_with_the_mode():
    df = pd.DataFrame({"c": ["a", "a", None, "b"] * 10, "y": range(40)})
    _, out = run(df, {"c": "categorical", "y": "numerical"}, target="y")
    assert out.filter(like="c_").isna().sum().sum() == 0


def test_duplicates_are_removed():
    df = pd.DataFrame({"x": [1, 1, 2, 3], "y": [1, 1, 2, 3]})
    pipe, out = run(df, {"x": "numerical", "y": "numerical"}, target="y")
    assert len(out) == 3
    assert pipe.dedup_removed == 1


def test_low_cardinality_categories_are_one_hot_encoded():
    df = pd.DataFrame({"c": ["a", "b", "c", "a", "b", "c"] * 5, "y": range(30)})
    _, out = run(df, {"c": "categorical", "y": "numerical"}, target="y")
    assert "c" not in out.columns
    assert {"c_b", "c_c"} <= set(out.columns)  # drop_first removes "a"


def test_high_cardinality_categories_are_label_encoded():
    df = pd.DataFrame({"c": [f"v{i % 15}" for i in range(60)], "y": range(60)})
    pipe, out = run(df, {"c": "categorical", "y": "numerical"}, target="y")
    assert pd.api.types.is_integer_dtype(out["c"])
    assert "c" in pipe.encoders


def test_categorical_target_is_label_encoded():
    df = pd.DataFrame({"x": range(30), "y": ["no", "yes", "maybe"] * 10})
    pipe, out = run(df, {"x": "numerical", "y": "categorical"}, target="y")
    assert sorted(out["y"].unique()) == [0, 1, 2]
    assert "y" in pipe.encoders


def test_distance_based_models_get_minmax_scaling():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x": rng.normal(50, 10, 100), "y": rng.normal(size=100)})
    _, out = run(df, {"x": "numerical", "y": "numerical"}, target="y", family="distance_based")
    assert out["x"].min() == pytest.approx(0.0)
    assert out["x"].max() == pytest.approx(1.0)


def test_gradient_based_models_get_standard_scaling():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"x": rng.normal(50, 10, 100), "y": rng.normal(size=100)})
    _, out = run(df, {"x": "numerical", "y": "numerical"}, target="y", family="gradient_based")
    assert out["x"].mean() == pytest.approx(0.0, abs=1e-9)
    assert out["x"].std(ddof=0) == pytest.approx(1.0)


def test_tree_based_models_are_not_scaled():
    df = pd.DataFrame({"x": [10.0, 20.0, 30.0, 40.0] * 5, "y": range(20)})
    _, out = run(df, {"x": "numerical", "y": "numerical"}, target="y", family="tree_based")
    assert out["x"].max() == 40.0


def test_target_column_is_not_scaled():
    df = pd.DataFrame({"x": range(20), "y": [100.0 + i for i in range(20)]})
    _, out = run(df, {"x": "numerical", "y": "numerical"}, target="y", family="gradient_based")
    assert out["y"].min() == 100.0


def test_input_dataframe_is_not_modified():
    df = pd.DataFrame({"x": [1.0, None, 3.0, 3.0], "y": [1, 2, 3, 3]})
    before = df.copy()
    run(df, {"x": "numerical", "y": "numerical"}, target="y")
    pd.testing.assert_frame_equal(df, before)
