"""B4 (pooled random forest) and B5 (size-matched forest): exported trees predict like scikit-learn, training is resumable and
deterministic, the fairness contract is enforced, and the campaign run has the documented outputs."""
import copy
import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from dmoe.inference.bundle import load_bundle
from dmoe.models.forest import RandomForestModel, load_tree, tree_arrays_from_sklearn
from dmoe.training import random_forest_baseline as rf
from dmoe.training.campaign import load_campaign
from dmoe.training.config import load_config

CLASSES = 5


def _rows(n=3000, seed=0):
    """In-memory training rows shaped like ``TrainingRows`` (with label noise, so leaves are not all pure)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 47)).astype(np.float32)
    x[:, 3] = np.round(x[:, 3])  # repeated values exercise thresholds between equal neighbours
    y = ((x[:, 0] > 0).astype(int) + 2 * (x[:, 1] > 0.3) + (x[:, 2] > 1.2)) % CLASSES
    y = np.where(rng.random(n) < 0.1, rng.integers(0, CLASSES, n), y).astype(np.int16)
    weight = rf.class_weights(y, CLASSES)
    return SimpleNamespace(x=x, y=y, rows=n, num_classes=CLASSES, feature_columns=[f"f{i}" for i in range(47)],
                           class_weight=weight, row_weight=weight[y])


def _header(rows):
    return {"class_names": [f"c{i}" for i in range(CLASSES)], "feature_columns": rows.feature_columns}


# ---------------------------------------------------------------- the array format


def test_exported_tree_predicts_exactly_like_sklearn():
    rows = _rows()
    for state in range(3):
        tree = DecisionTreeClassifier(**rf.FIXED_TREE_PARAMS, max_features="sqrt", random_state=state)
        tree.fit(rows.x, rows.y, sample_weight=rows.row_weight * np.random.default_rng(state).poisson(1, rows.rows))
        forest = RandomForestModel.from_trees([tree_arrays_from_sklearn(tree, CLASSES)], _header(rows))
        probe = np.random.default_rng(10 + state).normal(size=(2000, 47)).astype(np.float32)
        probe[:500] = rows.x[:500]  # training rows sit exactly on split neighbours
        np.testing.assert_allclose(forest.predict_proba(probe), tree.predict_proba(probe), rtol=0, atol=1e-6)


def test_forest_is_the_mean_of_its_trees_and_thread_count_never_matters(monkeypatch):
    rows = _rows()
    grown = [rf.fit_tree(rows, seed=3, tree=t, sampled_rows=rows.rows, max_features=16) for t in range(4)]
    forest = RandomForestModel.from_trees(grown, _header(rows))
    probe = np.random.default_rng(1).normal(size=(20_000, 47)).astype(np.float32)
    single = [RandomForestModel.from_trees([g], _header(rows)).predict_proba(probe) for g in grown]
    np.testing.assert_allclose(forest.predict_proba(probe), np.mean(single, axis=0), rtol=0, atol=1e-6)
    forest.threads = 1
    one = forest.predict_proba(probe)
    forest.threads = 7
    np.testing.assert_array_equal(forest.predict_proba(probe), one)
    np.testing.assert_array_equal(forest.predict_proba(probe, trees=2),
                                  RandomForestModel.from_trees(grown[:2], _header(rows)).predict_proba(probe))


def test_save_load_round_trip_without_pickle(tmp_path):
    rows = _rows()
    forest = RandomForestModel.from_trees(
        [rf.fit_tree(rows, seed=0, tree=t, sampled_rows=1000, max_features="sqrt") for t in range(2)], _header(rows))
    path = forest.save(str(tmp_path / "forest.npz"))
    with np.load(path, allow_pickle=False) as saved:  # nothing in the file needs pickle
        assert "header" in saved.files
    loaded = RandomForestModel.load(path)
    for key, value in forest.arrays.items():
        np.testing.assert_array_equal(loaded.arrays[key], value)
    assert loaded.header == forest.header and loaded.stored_numbers() == forest.stored_numbers()


def test_size_counts_two_numbers_per_split_and_one_per_class_per_leaf():
    rows = _rows()
    tree = DecisionTreeClassifier(**rf.FIXED_TREE_PARAMS, max_features="sqrt", random_state=0).fit(rows.x, rows.y)
    forest = RandomForestModel.from_trees([tree_arrays_from_sklearn(tree, CLASSES)], _header(rows))
    leaves = tree.tree_.n_leaves
    assert forest.num_leaves == leaves and forest.num_split_nodes == tree.tree_.node_count - leaves
    assert forest.stored_numbers() == 2 * (tree.tree_.node_count - leaves) + CLASSES * leaves


# ---------------------------------------------------------------- training


def test_trees_are_fully_grown_and_weighted_with_m_class_weights():
    rows = _rows()
    arrays = rf.fit_tree(rows, seed=0, tree=0, sampled_rows=rows.rows, max_features=47)
    weights = rows.class_weight
    assert np.isclose(weights.mean(), 1.0) and np.allclose(weights, np.sqrt(rows.rows / (CLASSES * np.bincount(rows.y)))
                                                           / np.sqrt(rows.rows / (CLASSES * np.bincount(rows.y))).mean())
    # Unlimited depth, one row per leaf allowed: training rows of the bootstrap are fitted almost perfectly.
    forest = RandomForestModel.from_trees([arrays], _header(rows))
    bootstrap, _ = rf.tree_random_numbers(0, 0)
    sampled = np.unique(bootstrap.integers(0, rows.rows, size=rows.rows))
    accuracy = (forest.predict_proba(rows.x[sampled]).argmax(axis=1) == rows.y[sampled]).mean()
    assert accuracy > 0.97


def test_interrupted_growth_resumes_to_the_identical_forest(tmp_path, monkeypatch):
    rows = _rows()
    full = str(tmp_path / "full")
    rf.grow_trees(rows, full, seed=1, trees=5, sampled_rows=2000, max_features="sqrt", label="full")
    partial = str(tmp_path / "partial")
    monkeypatch.setenv("DMOE_FOREST_WORKERS", "1")
    rf.grow_trees(rows, partial, seed=1, trees=2, sampled_rows=2000, max_features="sqrt", label="first session")
    monkeypatch.setenv("DMOE_FOREST_WORKERS", "3")
    progress = rf.grow_trees(rows, partial, seed=1, trees=5, sampled_rows=2000, max_features="sqrt", label="resumed")
    assert progress["resumed_with_trees"] == [2]
    for t in range(5):
        a, b = load_tree(rf.tree_path(full, t)), load_tree(rf.tree_path(partial, t))
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
    with pytest.raises(ValueError, match="different settings"):
        rf.grow_trees(rows, partial, seed=1, trees=6, sampled_rows=2000, max_features=16, label="changed")


def test_different_seeds_and_trees_draw_different_samples():
    draws = {(s, t): rf.tree_random_numbers(s, t)[0].integers(0, 10**6, size=5).tolist() for s in (0, 1) for t in (0, 1)}
    assert len({json.dumps(v) for v in draws.values()}) == 4
    assert rf.tree_random_numbers(2, 3)[1] == rf.tree_random_numbers(2, 3)[1]


# ---------------------------------------------------------------- the fairness contract in the config


def _config():
    return load_config(load_campaign().entry("B4").config_path)


def test_b4_config_follows_the_contract():
    config = _config()
    settings = rf.forest_settings(config)
    assert config["architecture"] == "pooled_random_forest"
    assert settings["trees"] == 100 and settings["tuning"]["trees"] == 30 and settings["tuning"]["seed"] == 0
    assert settings["rows_per_tree"] == "all"  # fixed by the timing pilot (docs/METHOD.md)
    assert settings["tuning"]["grid"] == {"max_features": ["sqrt", 16]}
    assert rf.resolved_max_features("sqrt", 47) == 6
    assert rf.FIXED_TREE_PARAMS["max_depth"] is None and rf.FIXED_TREE_PARAMS["min_samples_leaf"] == 1
    assert rf.FIXED_TREE_PARAMS["class_weight"] is None and rf.FIXED_TREE_PARAMS["criterion"] == "gini"
    assert "random_forest" not in load_config(load_campaign().entry("M").config_path)


@pytest.mark.parametrize("change, message", [
    ({"class_weight": "balanced"}, "unknown keys"),
    ({"max_depth": 10}, "unknown keys"),
    ({"tuning": {"seed": 0, "trees": 30, "grid": {"max_features": ["sqrt"], "min_samples_leaf": [1, 5]}}},
     "must set exactly"),
    ({"trees": 10, "tuning": {"seed": 0, "trees": 30, "grid": {"max_features": ["sqrt"]}}}, "trees >= tuning.trees"),
])
def test_contract_violations_are_rejected(change, message):
    config = copy.deepcopy(_config())
    config["random_forest"].update(change)
    with pytest.raises(ValueError, match=message):
        rf.forest_settings(config)


def test_unset_rows_per_tree_points_to_the_pilot():
    with pytest.raises(RuntimeError, match="forest_pilot.py"):
        rf.require_rows_per_tree({"rows_per_tree": None})
    assert rf.resolve_rows_per_tree("all", 1234) == 1234 and rf.resolve_rows_per_tree(500, 1234) == 500


def test_workers_never_exceed_memory(monkeypatch):
    monkeypatch.setattr(rf, "available_ram_bytes", lambda: 10 * 2**30)
    monkeypatch.setenv("DMOE_FOREST_WORKERS", "64")
    workers = rf.choose_workers(46_900_000, 46_900_000)
    assert 1 <= workers < 64 and workers * rf.per_tree_bytes(46_900_000, 46_900_000) <= 10 * 2**30
    monkeypatch.setattr(rf, "available_ram_bytes", lambda: 2**30)
    with pytest.raises(MemoryError, match="High-RAM"):
        rf.choose_workers(46_900_000, 46_900_000)


# ---------------------------------------------------------------- the campaign run (synthetic data)


def _run(root, seed=0):
    return os.path.join(root, "runs", "B4", f"seed{seed}")


def test_b4_run_outputs(trained):
    root = trained["output"]
    manifest = json.load(open(os.path.join(_run(root), "manifest.json")))
    assert manifest["status"] == "complete" and manifest["architecture"] == "pooled_random_forest"
    assert manifest["stages_trained"] == ["forest"] and manifest["depends_on"] == {}
    assert manifest["parameter_convention"].startswith("forest_stored_numbers")
    size = manifest["model_size"]
    assert size["trees"] == 6 and manifest["total_parameters"] == size["stored_numbers"]
    assert size["rows_per_tree"] == "all" and size["fixed_tree_params"] == json.loads(json.dumps(rf.FIXED_TREE_PARAMS))
    assert manifest["selected_epochs"]["forest_trees"] == 6
    assert "forest" in manifest["checkpoints"] and "stage_a" not in manifest["checkpoints"]
    bundle_files = os.listdir(os.path.join(_run(root), "bundle"))
    assert "forest.npz" in bundle_files and "model.safetensors" not in bundle_files
    resources = pd.read_csv(os.path.join(_run(root), "eval", "Resource_Accounting.csv")).iloc[0]
    assert resources["total_parameters"] == size["stored_numbers"] and resources["forest_trees"] == 6
    assert resources["flop_convention"] == "not applicable (tree model)"
    assert not os.path.exists(os.path.join(_run(root), "eval", "test", "Gate_By_Dataset.csv"))


def test_tuning_chooses_on_validation_and_seed0_reuses_its_trees(trained):
    root = trained["output"]
    tuning = os.path.join(root, "runs", "B4", "tuning")
    chosen = json.load(open(os.path.join(tuning, "chosen.json")))
    log = pd.read_csv(os.path.join(tuning, "Tuning_Log.csv"))
    assert list(log["config_id"]) == ["max_features-sqrt", "max_features-16"]
    assert chosen["val_macro_f1"] == pytest.approx(log["val_macro_f1"].max(), abs=1e-12)
    assert chosen["tuning_trees"] == 3
    curve = pd.read_csv(os.path.join(tuning, "Tuning_Curve.csv"))
    assert sorted(curve["trees"].unique()) == [1, 2, 3]
    forest = RandomForestModel.load(os.path.join(_run(root), "checkpoints", "stage_C", "forest.npz"))
    assert forest.header["max_features"] == chosen["max_features"] and forest.header["seed"] == 0
    first = RandomForestModel.from_trees(
        [load_tree(rf.tree_path(os.path.join(tuning, chosen["config_id"]), t)) for t in range(3)], forest.header)
    probe = np.random.default_rng(0).normal(size=(500, 47)).astype(np.float32)
    np.testing.assert_array_equal(forest.predict_proba(probe, trees=3), first.predict_proba(probe))


def test_b4_bundle_is_dataset_blind(trained):
    bundle = load_bundle(os.path.join(_run(trained["output"]), "bundle"))
    assert bundle.model.feature_columns == bundle.feature_columns and bundle.expert_names == []
    from dmoe import paths

    frame = pd.read_csv(paths.dataset_csv_path("NF-ToN-IoT-v3", trained["data"]), nrows=40)
    out = bundle.predict(frame.drop(columns=["Attack", "Label"]), with_probs=True, with_gate=True)
    assert len(out) == 40 and "top_expert" not in out
    probs = out[[c for c in out if c.startswith("prob__")]].to_numpy()
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5)


def test_tuning_folder_of_an_earlier_condition_is_refused(trained, tmp_path, monkeypatch):
    """A runs/B4/tuning/ left by a retired condition with the same ID is never reused silently."""
    import shutil

    from conftest import set_roots, train_unit

    roots = set_roots(monkeypatch, str(tmp_path))
    roots["data"] = trained["data"]
    stale = os.path.join(roots["output"], "runs", "B4", "tuning")
    os.makedirs(stale)
    with open(os.path.join(stale, "chosen.json"), "w") as handle:
        json.dump({"chosen": {"max_leaves": 255}, "tuning_config_signature": "old"}, handle)
    with pytest.raises(ValueError, match="earlier condition that used the ID B4"):
        train_unit("B4", 0, roots)
    assert json.load(open(os.path.join(stale, "chosen.json")))["chosen"] == {"max_leaves": 255}  # untouched


def test_pilot_recommends_the_largest_fitting_candidate(trained, tmp_path, monkeypatch):
    from dmoe.training.campaign import resolve_unit_config
    from dmoe.training.out_of_core_data import prepare_out_of_core_data
    from synthetic import FAST_OVERRIDES

    config = resolve_unit_config(load_campaign(), "B4", 0, output_root=trained["output"], overrides=FAST_OVERRIDES)
    config["random_forest"]["pilot"] = {"candidates": [500, 1000, "all"], "max_hours_per_seed": 1.0,
                                        "ram_fraction": 1.0}
    context = prepare_out_of_core_data(config)
    record = rf.run_pilot(config, context, str(tmp_path / "pilot.json"))
    assert [c["candidate"] for c in record["candidates"]] == [500, 1000, "all"]
    assert record["recommended_rows_per_tree"] == "all" and all(c["fits"] for c in record["candidates"])
    config["random_forest"]["pilot"]["max_hours_per_seed"] = 0.0  # nothing fits: stop at the first candidate
    record = rf.run_pilot(config, context, str(tmp_path / "pilot0.json"))
    assert len(record["candidates"]) == 1 and record["recommended_rows_per_tree"] is None


# ---------------------------------------------------------------- B5: the size-matched forest


def _b5_config():
    return load_config(load_campaign().entry("B5").config_path)


def test_b5_budget_is_m_size_and_every_candidate_fits_it():
    config = _b5_config()
    settings = rf.forest_settings(config)
    m = load_config(load_campaign().entry("M").config_path)
    assert config["architecture"] == rf.SIZE_MATCHED_ARCHITECTURE and rf.settings_key(config) == "size_matched_forest"
    assert settings["size_budget"] == m["condition"]["expected_total_parameters"] == 22420
    assert settings["rows_per_tree"] == rf.forest_settings(_config())["rows_per_tree"]  # B4's value
    assert settings["tuning"]["grid"]["max_features"] == rf.forest_settings(_config())["tuning"]["grid"]["max_features"]
    candidates = rf.tuning_candidates(config, num_classes=22)
    assert len(candidates) == 7 * 2
    assert [c["trees"] for c in candidates[::2]] == [118, 58, 29, 14, 7, 3, 1]
    for c in candidates:
        used = c["trees"] * rf.numbers_per_tree(c["max_leaf_nodes"], 22)
        assert used <= 22420 < used + rf.numbers_per_tree(c["max_leaf_nodes"], 22)  # the budget is filled
    with pytest.raises(ValueError, match="exceeds the size budget"):
        rf.trees_within_budget(22420, 935, 22)


@pytest.mark.parametrize("change, message", [
    ({"trees": 100}, "unknown keys"),
    ({"max_depth": 10}, "unknown keys"),
    ({"tuning": {"seed": 0, "grid": {"max_features": ["sqrt"]}}}, "must set exactly"),
    ({"tuning": {"seed": 0, "grid": {"max_features": ["sqrt"], "max_leaf_nodes": [1]}}}, "at least 2"),
    ({"rows_per_tree": None}, "rows_per_tree"),
])
def test_b5_contract_violations_are_rejected(change, message):
    config = copy.deepcopy(_b5_config())
    config["size_matched_forest"].update(change)
    with pytest.raises(ValueError, match=message):
        rf.forest_settings(config)


def test_b5_tree_is_b4_tree_with_a_leaf_limit_only():
    rows = _rows()
    arrays = rf.fit_tree(rows, seed=2, tree=1, sampled_rows=rows.rows, max_features="sqrt", max_leaf_nodes=12)
    assert len(arrays["leaf_ptr"]) - 1 <= 12
    assert {k: v for k, v in rf.tree_params(12).items() if k != "max_leaf_nodes"} == {
        k: v for k, v in rf.FIXED_TREE_PARAMS.items() if k != "max_leaf_nodes"}
    bootstrap, state = rf.tree_random_numbers(2, 1)
    weight = np.bincount(bootstrap.integers(0, rows.rows, size=rows.rows), minlength=rows.rows) * rows.row_weight
    reference = DecisionTreeClassifier(**rf.tree_params(12), max_features="sqrt", random_state=state)
    reference.fit(rows.x, rows.y, sample_weight=weight)
    forest = RandomForestModel.from_trees([arrays], _header(rows))
    probe = np.random.default_rng(5).normal(size=(2000, 47)).astype(np.float32)
    np.testing.assert_allclose(forest.predict_proba(probe), reference.predict_proba(probe), rtol=0, atol=1e-6)
    assert forest.stored_numbers() == rf.numbers_per_tree(forest.num_leaves, CLASSES) <= rf.numbers_per_tree(12, CLASSES)


def test_b5_run_fills_its_budget_and_reuses_the_tuning_forest(trained):
    root = trained["output"]
    run = os.path.join(root, "runs", "B5", "seed0")
    manifest = json.load(open(os.path.join(run, "manifest.json")))
    assert manifest["status"] == "complete" and manifest["architecture"] == rf.SIZE_MATCHED_ARCHITECTURE
    assert manifest["stages_trained"] == ["forest"] and manifest["depends_on"] == {}
    size = manifest["model_size"]
    assert manifest["total_parameters"] == size["stored_numbers"] <= size["size_budget"] == 3000
    tuning = os.path.join(root, "runs", "B5", "tuning")
    chosen = json.load(open(os.path.join(tuning, "chosen.json")))
    log = pd.read_csv(os.path.join(tuning, "Tuning_Log.csv"))
    assert list(log["config_id"]) == ["max_leaf_nodes-4_max_features-sqrt", "max_leaf_nodes-4_max_features-16",
                                      "max_leaf_nodes-16_max_features-sqrt", "max_leaf_nodes-16_max_features-16"]
    assert (log["stored_numbers"] <= 3000).all()
    assert chosen["val_macro_f1"] == pytest.approx(log["val_macro_f1"].max(), abs=1e-12)
    assert size["trees"] == chosen["trees"] == chosen["tuning_trees"] and size["max_leaf_nodes"] == chosen["max_leaf_nodes"]
    forest = RandomForestModel.load(os.path.join(run, "checkpoints", "stage_C", "forest.npz"))
    assert forest.architecture == rf.SIZE_MATCHED_ARCHITECTURE and forest.header["size_budget"] == 3000
    tuned = RandomForestModel.from_trees(
        [load_tree(rf.tree_path(os.path.join(tuning, chosen["config_id"]), t)) for t in range(chosen["trees"])],
        forest.header)
    probe = np.random.default_rng(0).normal(size=(500, 47)).astype(np.float32)
    np.testing.assert_array_equal(forest.predict_proba(probe), tuned.predict_proba(probe))
    resources = pd.read_csv(os.path.join(run, "eval", "Resource_Accounting.csv")).iloc[0]
    assert resources["forest_max_leaf_nodes"] == chosen["max_leaf_nodes"] and resources["forest_size_budget"] == 3000
    bundle = load_bundle(os.path.join(run, "bundle"))
    assert bundle.model.architecture == rf.SIZE_MATCHED_ARCHITECTURE
    assert bundle.config["model"]["size_matched_forest"]["size_budget"] == 3000


def test_b5_has_no_pilot(trained, tmp_path):
    from dmoe.training.campaign import resolve_unit_config
    from synthetic import FAST_OVERRIDES

    config = resolve_unit_config(load_campaign(), "B5", 0, output_root=trained["output"], overrides=FAST_OVERRIDES)
    with pytest.raises(ValueError, match="no timing pilot"):
        rf.run_pilot(config, None, str(tmp_path / "pilot.json"))
