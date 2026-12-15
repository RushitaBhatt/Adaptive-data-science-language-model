import numpy as np
import pandas as pd

from adslm import DataAnalyzer


def test_detects_each_feature_type(mixed_df):
    types = DataAnalyzer(mixed_df, "y").analyze()["feature_types"]
    assert types["num"] == "numerical"
    assert types["code"] == "ordinal"
    assert types["cat"] == "categorical"
    assert types["when"] == "temporal"


def test_basic_shape_is_reported(mixed_df):
    result = DataAnalyzer(mixed_df, "y").analyze()
    assert result["n_rows"] == 200
    assert result["n_cols"] == 6


def test_missingness_is_measured():
    df = pd.DataFrame({"a": [1.0, None, 3.0, 4.0] * 25, "b": range(100)})
    missing = DataAnalyzer(df).analyze()["missingness"]
    assert missing["a"]["pct_missing"] == 25.0
    assert "b" not in missing


def test_quality_flags_duplicates_constants_and_high_missing():
    df = pd.DataFrame({
        "const": [1] * 50,
        "mostly_empty": [None] * 40 + list(range(10)),
        "x": list(range(25)) * 2,
    })
    quality = DataAnalyzer(df).analyze()["quality"]
    assert "const" in quality["constant_columns"]
    assert "mostly_empty" in quality["high_missing_columns"]
    assert quality["duplicate_pct"] > 0


def test_multicollinear_pairs_are_found(mixed_df):
    pairs = DataAnalyzer(mixed_df, "y").analyze()["correlations"]["multicollinear_pairs"]
    assert any({a, b} == {"num", "num_copy"} for a, b, _ in pairs)


def test_target_correlations_are_computed(mixed_df):
    corr = DataAnalyzer(mixed_df, "y").analyze()["correlations"]["target_correlations"]
    assert corr["num"] > 0.5


def test_regression_target_is_detected(mixed_df):
    target = DataAnalyzer(mixed_df, "y").analyze()["target_info"]
    assert target["has_target"] is True
    assert target["problem_type"] == "regression"


def test_classification_target_is_detected(mixed_df):
    target = DataAnalyzer(mixed_df, "cat").analyze()["target_info"]
    assert target["problem_type"] == "classification"
    assert target["n_classes"] == 3
    assert abs(sum(target["class_balance"].values()) - 1.0) < 0.01


def test_no_target_means_unsupervised(mixed_df):
    target = DataAnalyzer(mixed_df).analyze()["target_info"]
    assert target == {"has_target": False, "problem_type": "unsupervised"}


def test_unknown_target_column_is_treated_as_unsupervised(mixed_df):
    assert DataAnalyzer(mixed_df, "nope").analyze()["target_info"]["problem_type"] == "unsupervised"


def test_input_dataframe_is_not_modified(mixed_df):
    before = mixed_df.copy()
    DataAnalyzer(mixed_df, "y").analyze()
    pd.testing.assert_frame_equal(mixed_df, before)


def test_temporal_index_detection(mixed_df):
    assert DataAnalyzer(mixed_df, "y").analyze()["temporal_index"] is True
    assert DataAnalyzer(mixed_df.drop(columns=["when"]), "y").analyze()["temporal_index"] is False


def test_sample_datasets_are_classified_as_expected(iris, housing, clusters):
    assert DataAnalyzer(iris, "target").analyze()["target_info"]["problem_type"] == "classification"
    assert DataAnalyzer(housing, "price").analyze()["target_info"]["problem_type"] == "regression"
    assert DataAnalyzer(clusters).analyze()["target_info"]["problem_type"] == "unsupervised"
    assert np.isfinite(DataAnalyzer(iris, "target").analyze()["n_rows"])
