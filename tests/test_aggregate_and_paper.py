"""Cross-seed aggregation, significance, recommended seeds and paper tables."""
import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest

from dmoe.evaluation.aggregate import (
    aggregate, collect_runs, mcnemar, paired_bootstrap_macro_f1, recommended_seeds,
)
from dmoe.evaluation.metrics import confusion_from_predictions, overall_from_confusion
from dmoe.evaluation.paper_tables import make_paper_tables


@pytest.fixture(scope="module")
def summary(trained):
    tables = aggregate(trained["output"], resamples=200, aggregation_seed=0)
    return trained["output"], tables


def test_n_and_mixed_seed_warning(summary):
    root, tables = summary
    overall = tables["Summary_Overall"].query("metric == 'macro_f1'").set_index("condition")
    assert overall.loc["M", "n"] == 2 and overall.loc["M", "seeds"] == "0 1"
    assert overall.loc["B2", "n"] == 1 and np.isnan(overall.loc["B2", "sd"])
    assert (overall["total_parameters"] > 0).all() and "model_size_note" not in overall
    for forest in ("B4", "B5"):
        assert overall.loc[forest, "parameter_convention"].startswith("forest_stored_numbers")
    assert overall.drop(index=["B4", "B5"])["parameter_convention"].isna().all()
    info = json.load(open(os.path.join(root, "summary", "Summary_Info.json")))
    assert any("different completed seed sets" in w for w in info["warnings"])


def test_pairs_only_common_seeds(summary):
    _, tables = summary
    paired = tables["Paired_vs_M"].query("metric == 'macro_f1' and origin == 'ALL'").set_index("condition")
    assert set(paired.index) == {"B1", "B2", "B3", "B4", "B5", "A1", "A2", "A3"}
    assert (paired["n_common_seeds"] == 1).all() and (paired["common_seeds"] == "0").all()
    per_seed = tables["Paired_vs_M_Per_Seed"]
    assert set(per_seed["seed"]) == {0}


def test_summary_matches_per_run_files(summary, trained):
    _, tables = summary
    values = []
    for seed in (0, 1):
        frame = pd.read_csv(os.path.join(trained["output"], "runs", "M", f"seed{seed}", "eval", "test", "Overall_Metrics.csv"))
        values.append(float(frame.loc[frame["origin"] == "ALL", "macro_f1"].iloc[0]))
    row = tables["Summary_Overall"].query("condition == 'M' and metric == 'macro_f1'").iloc[0]
    assert row["mean"] == pytest.approx(np.mean(values)) and row["sd"] == pytest.approx(np.std(values, ddof=1))


def test_recommended_seed_reads_validation_only(trained, tmp_path):
    copy = tmp_path / "out"
    shutil.copytree(os.path.join(trained["output"], "runs"), copy / "runs")
    before = recommended_seeds(collect_runs(str(copy))).set_index("condition").loc["M", "recommended_seed"]
    for seed in (0, 1):  # make the test split favour the other seed strongly
        path = copy / "runs" / "M" / f"seed{seed}" / "eval" / "test" / "Overall_Metrics.csv"
        frame = pd.read_csv(path)
        frame["macro_f1"] = 1.0 if seed != before else 0.0
        frame.to_csv(path, index=False)
    after = recommended_seeds(collect_runs(str(copy))).set_index("condition").loc["M", "recommended_seed"]
    assert after == before
    val = {s: pd.read_csv(copy / "runs" / "M" / f"seed{s}" / "eval" / "val" / "Overall_Metrics.csv")
           .query("origin == 'ALL'")["macro_f1"].iloc[0] for s in (0, 1)}
    best = max(val.values())
    assert before == min(s for s, v in val.items() if v == best)


def test_different_splits_are_refused(trained, tmp_path):
    copy = tmp_path / "out"
    shutil.copytree(os.path.join(trained["output"], "runs"), copy / "runs")
    path = copy / "runs" / "M" / "seed1" / "manifest.json"
    manifest = json.load(open(path))
    manifest["split"]["preprocessing_signature"] = "something-else"
    json.dump(manifest, open(path, "w"))
    with pytest.raises(ValueError, match="different splits"):
        aggregate(str(copy), figures=False, resamples=10)


def test_cell_bootstrap_is_consistent_and_deterministic():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 3000)
    a = np.where(rng.random(3000) < 0.8, y, rng.integers(0, 4, 3000))
    b = np.where(rng.random(3000) < 0.7, y, rng.integers(0, 4, 3000))
    first = paired_bootstrap_macro_f1(y, a, b, 4, 300, seed=1)
    second = paired_bootstrap_macro_f1(y, a, b, 4, 300, seed=1)
    assert first == second
    observed = overall_from_confusion(confusion_from_predictions(y, a, 4))["macro_f1"] - \
        overall_from_confusion(confusion_from_predictions(y, b, 4))["macro_f1"]
    assert first["observed_difference"] == pytest.approx(observed)
    assert first["bootstrap_ci95_low"] < observed < first["bootstrap_ci95_high"]
    assert first["bootstrap_p_two_sided"] < 0.05  # a is clearly better than b


def test_mcnemar_exact_and_chi_square():
    y = np.zeros(40, dtype=int)
    exact = mcnemar(y, np.r_[np.zeros(10), np.ones(30)], np.r_[np.ones(5), np.zeros(5), np.ones(30)])
    assert exact["mcnemar_method"] == "exact binomial"
    large = mcnemar(np.zeros(200), np.r_[np.zeros(100), np.ones(100)], np.r_[np.ones(100), np.zeros(100)])
    assert large["mcnemar_method"].startswith("chi-square") and large["mcnemar_p"] == pytest.approx(1.0, abs=0.1)


def test_paper_tables(summary):
    root, _ = summary
    out = make_paper_tables(root)
    files = set(os.listdir(out))
    assert {"Table_Main.tex", "Table_Main.csv", "Table_Ablations.tex", "Table_Per_Dataset.tex",
            "Table_Per_Class.tex", "Figure_Routing_M.pdf", "Figure_Confusion_M.pdf"} <= files
    main = open(os.path.join(out, "Table_Main.tex")).read()
    assert "Dataset-expert MoE" in main and "\\pm" in main and "\\textbf{" in main
    per_dataset = open(os.path.join(out, "Table_Per_Dataset.tex")).read()
    weighted_column = [line.split("&")[-1] for line in per_dataset.splitlines() if line.count("&") >= 5]
    assert not any("\\textbf" in cell for cell in weighted_column)  # weighted-F1 is never bolded
    numbers = pd.read_csv(os.path.join(out, "Table_Main.csv"))
    summary_value = pd.read_csv(os.path.join(root, "summary", "Summary_Overall.csv")) \
        .query("condition == 'M' and metric == 'macro_f1'")["mean"].iloc[0]
    assert numbers.set_index("condition").loc["M", "macro_f1_mean"] == pytest.approx(summary_value)
    assert list(numbers["condition"]) == ["M", "B1", "B2", "B3", "B4", "B5"]
    assert numbers["params"].notna().all() and "model_size_note" not in numbers
    assert "numbers their trees store" in main  # the forests' size convention is explained in the caption
    for condition, display in (("B4", "Pooled Random Forest"), ("B5", "Size-matched Random Forest")):
        forest_row = next(line for line in main.splitlines() if line.startswith(display))
        assert f"{int(numbers.set_index('condition').loc[condition, 'params']):,}*" in forest_row
    ablations = pd.read_csv(os.path.join(out, "Table_Ablations.csv"))
    assert list(ablations["condition"]) == ["M", "A1", "A2", "A3"]
    assert {"Table_Ablation_Per_Class.tex", "Table_Ablation_Per_Class.csv", "Table_Ablation_Foreign_FP.tex",
            "Figure_Static_Weights_A2.pdf", "Figure_Static_Weights_A2.png"} <= files
    per_class = pd.read_csv(os.path.join(out, "Table_Ablation_Per_Class.csv"))
    counts = per_class["dataset_count"].tolist()
    assert counts.index(max(counts)) > counts.index(1) if 1 in counts else True  # one-dataset classes first
    assert {"A1_f1_mean", "A2_f1_mean", "M_f1_mean", "f1_A2_minus_A1_mean", "f1_M_minus_A2_mean",
            "precision_A2_minus_A1_mean", "precision_M_minus_A2_mean"} <= set(per_class.columns)
    foreign = pd.read_csv(os.path.join(out, "Table_Ablation_Foreign_FP.csv"))
    assert (foreign["dataset_count"] < per_class["dataset_count"].max()).all()


def test_ablation_per_class_decomposition(summary, trained):
    """A2 minus A1 and M minus A2 per class, on common seeds, plus foreign false positives from the predictions."""
    from dmoe.evaluation.predictions import PredictionRecord

    root, tables = summary
    stats, paired = tables["Ablation_Per_Class"], tables["Ablation_Per_Class_Paired"]
    assert set(stats["condition"]) == {"A1", "A2", "M"}
    assert set(zip(paired["reference"], paired["condition"])) == {("A2", "A1"), ("M", "A2")}
    assert (paired["n_common_seeds"] == 1).all()  # A1 and A2 have seed 0 only; M's seed 1 is not paired

    def run(condition):
        return os.path.join(root, "runs", condition, "seed0", "eval", "test")

    f1 = {}
    for condition in ("A1", "A2"):
        frame = pd.read_csv(os.path.join(run(condition), "Per_Class_Metrics.csv"))
        f1[condition] = frame[frame["origin"] == "ALL"].set_index("class")["f1"]
    step = paired[(paired["reference"] == "A2") & (paired["condition"] == "A1")
                  & (paired["metric"] == "f1")].set_index("class")
    np.testing.assert_allclose(step["difference_mean"], (f1["A2"] - f1["A1"]).loc[step.index], atol=1e-12)

    record = PredictionRecord.load(os.path.join(run("A2"), "Test_Predictions.npz"))
    native = {d: set(record.native_classes[d]) for d in record.dataset_names}
    predicted = [record.class_names[i] for i in record.y_pred]
    origins = [record.dataset_names[i] for i in record.dataset_idx]
    expected = pd.Series([p not in native[o] for p, o in zip(predicted, origins)], index=predicted)
    expected = expected[expected].groupby(level=0).size()
    a2 = stats[(stats["condition"] == "A2") & (stats["metric"] == "foreign_false_positives")].set_index("class")["mean"]
    for class_name in record.class_names:
        assert a2[class_name] == expected.get(class_name, 0), class_name
    everywhere = [c for c in record.class_names if all(c in native[d] for d in record.dataset_names)]
    assert all(a2[c] == 0 for c in everywhere)


def _add_retired_condition(root) -> None:
    """A complete run folder, summary folder and paper figure of a condition no longer in the campaign."""
    runs = os.path.join(root, "runs")
    shutil.copytree(os.path.join(runs, "B2", "seed0"), os.path.join(runs, "RETIRED", "seed0"))
    path = os.path.join(runs, "RETIRED", "seed0", "manifest.json")
    manifest = json.load(open(path))
    manifest.update(condition="RETIRED", total_parameters=None, model_size={"trees": 10})
    json.dump(manifest, open(path, "w"))
    for folder in ("confusion", "training"):
        os.makedirs(os.path.join(root, "summary", folder, "RETIRED"), exist_ok=True)
        open(os.path.join(root, "summary", folder, "RETIRED", "old.csv"), "w").write("a\n1\n")
    os.makedirs(os.path.join(root, "paper"), exist_ok=True)
    open(os.path.join(root, "paper", "Figure_Confusion_RETIRED.png"), "wb").write(b"png")


def test_retired_condition_folders_are_ignored_not_deleted(trained, tmp_path):
    """Run folders of conditions outside the campaign stay on disk but reach no default output."""
    from dmoe.release import publish_hub, sync_results

    root = str(tmp_path / "out")
    shutil.copytree(os.path.join(trained["output"], "runs"), os.path.join(root, "runs"))
    # Older neural manifests may carry fields that are no longer written; readers ignore them.
    path = os.path.join(root, "runs", "M", "seed0", "manifest.json")
    manifest = json.load(open(path))
    manifest.update(model_size=None, environment={**manifest["environment"], "retired_library": "1.0"})
    json.dump(manifest, open(path, "w"))
    _add_retired_condition(root)
    assert {r.condition for r in collect_runs(root)} >= {"RETIRED"}  # explicit listing still sees it

    tables = aggregate(root, resamples=10, figures=True)
    for name, frame in tables.items():
        if "condition" in frame:
            assert "RETIRED" not in set(frame["condition"]), name
    assert "RETIRED" not in json.load(open(os.path.join(root, "summary", "Summary_Info.json")))["seeds_by_condition"]
    out = make_paper_tables(root)
    for name in os.listdir(out):
        if name.endswith(".csv"):
            assert "RETIRED" not in open(os.path.join(out, name)).read(), name
    assert not os.path.exists(os.path.join(out, "Figure_Routing_RETIRED.pdf"))

    repo = tmp_path / "repo"
    written = sync_results(root, str(repo))
    assert written and not any("RETIRED" in p for p in written)
    assert os.path.isfile(repo / "results" / "runs" / "M" / "seed0" / "manifest.json")
    assert not any("RETIRED" in p for p in publish_hub(root, repo_id="example/repo"))
    assert os.path.isfile(os.path.join(root, "runs", "RETIRED", "seed0", "manifest.json"))  # never deleted
    assert os.path.isfile(os.path.join(root, "paper", "Figure_Confusion_RETIRED.png"))
