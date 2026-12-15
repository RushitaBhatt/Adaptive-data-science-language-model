import subprocess
import sys

import pytest

from adslm import DataAnalyzer, ModelRecommender, PipelineOrchestrator


def analysis(df, target=None):
    return DataAnalyzer(df, target).analyze()


# ---------- recommender ----------
def test_recommends_top_three_sorted_by_score(iris):
    recs = ModelRecommender(analysis(iris, "target")).recommend_models(top_n=3)
    assert len(recs) == 3
    scores = [r["score"] for r in recs]
    assert scores == sorted(scores, reverse=True)
    assert all(r["reasoning"] for r in recs)


def test_recommender_picks_models_for_the_problem_type(iris, housing, clusters):
    classifier = ModelRecommender(analysis(iris, "target"))
    regressor = ModelRecommender(analysis(housing, "price"))
    clusterer = ModelRecommender(analysis(clusters))
    assert classifier.problem_type == "classification"
    assert regressor.problem_type == "regression"
    assert clusterer.problem_type == "unsupervised"
    assert all("Classifier" in r["model"] or r["model"] in {"Logistic Regression", "Support Vector Machine"}
               for r in classifier.recommend_models())
    assert all(r["model"] in {"K-Means", "DBSCAN", "Hierarchical Clustering"}
               for r in clusterer.recommend_models())


def test_top_n_limits_the_number_of_results(iris):
    assert len(ModelRecommender(analysis(iris, "target")).recommend_models(top_n=1)) == 1


# ---------- end-to-end pipeline ----------
def test_classification_pipeline_writes_a_report(iris, tmp_path):
    out = tmp_path / "iris.pdf"
    result = PipelineOrchestrator(iris, "target", str(out)).run()
    assert out.read_bytes().startswith(b"%PDF")
    best = max(result["evaluation_results"].values(), key=lambda r: r.get("f1", 0))
    assert best["f1"] > 0.8  # iris is easy; a regression here would mean something broke


def test_regression_pipeline_reports_error_metrics(housing, tmp_path):
    result = PipelineOrchestrator(housing, "price", str(tmp_path / "h.pdf")).run()
    for metrics in result["evaluation_results"].values():
        assert "error" not in metrics
        assert {"rmse", "mae", "r2"} <= set(metrics)


def test_unsupervised_pipeline_reports_silhouette(clusters, tmp_path):
    result = PipelineOrchestrator(clusters, None, str(tmp_path / "c.pdf")).run()
    results = result["evaluation_results"]
    # silhouette is only defined when a model finds 2+ clusters, so it can be absent
    scores = [m["silhouette_score"] for m in results.values() if "silhouette_score" in m]
    assert scores and max(scores) > 0.3
    assert all(m["n_clusters_found"] >= 1 for m in results.values())


def test_evaluation_can_be_skipped(iris, tmp_path):
    out = tmp_path / "skip.pdf"
    result = PipelineOrchestrator(iris, "target", str(out), run_evaluation=False).run()
    assert result["evaluation_results"] is None
    assert out.exists()


def test_pipeline_does_not_modify_the_input(iris, tmp_path):
    before = iris.copy()
    PipelineOrchestrator(iris, "target", str(tmp_path / "x.pdf")).run()
    assert iris.equals(before)


# ---------- command line ----------
def cli(root, *args):
    return subprocess.run([sys.executable, "main.py", *args], cwd=root,
                          capture_output=True, text=True, timeout=300)


def test_cli_generates_a_report(root, tmp_path):
    out = tmp_path / "cli.pdf"
    done = cli(root, "--input", "sample_data/iris.csv", "--target", "target", "--output", str(out))
    assert done.returncode == 0, done.stderr
    assert out.read_bytes().startswith(b"%PDF")


def test_cli_saves_the_processed_csv(root, tmp_path):
    processed = tmp_path / "processed.csv"
    done = cli(root, "--input", "sample_data/clusters.csv", "--output", str(tmp_path / "r.pdf"),
               "--processed-csv", str(processed), "--no-eval")
    assert done.returncode == 0, done.stderr
    assert processed.exists() and processed.stat().st_size > 0


def test_cli_rejects_a_missing_input_file(root, tmp_path):
    done = cli(root, "--input", str(tmp_path / "nope.csv"))
    assert done.returncode == 1
    assert "Error reading input file" in done.stderr


def test_cli_rejects_an_unknown_target_column(root, tmp_path):
    done = cli(root, "--input", "sample_data/iris.csv", "--target", "does_not_exist",
               "--output", str(tmp_path / "x.pdf"))
    assert done.returncode == 1
    assert "not found" in done.stderr
