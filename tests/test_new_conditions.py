"""A1 (uniform expert average), A2 (static class mixture) and the post-hoc analyses."""
import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from dmoe.evaluation.predictions import PredictionRecord
from dmoe.inference.bundle import load_bundle


def _run(root, condition, seed=0):
    return os.path.join(root, "runs", condition, f"seed{seed}")


def _test_features(root, bundle):
    raw = []
    for name in bundle.labels["dataset_names"]:
        base = os.path.join(root, "cache", "splits", name)
        directory = os.path.join(base, next(d for d in os.listdir(base) if d.startswith("split-")))
        raw.append(np.load(os.path.join(directory, "test_X.npy")))
    return bundle.standardize(np.concatenate(raw))


# ---------------------------------------------------------------- A1


def test_a1_is_the_mean_of_m_expert_probabilities(trained):
    m = load_bundle(os.path.join(_run(trained["output"], "M"), "bundle"))
    a1 = load_bundle(os.path.join(_run(trained["output"], "A1"), "bundle"))
    x = torch.from_numpy(_test_features(trained["output"], m)[:300])
    with torch.no_grad():
        expected = m.model(x)["expert_probs"].mean(dim=1)
        out = a1.model(x)
    torch.testing.assert_close(out["combined_probs"], expected, rtol=0, atol=1e-6)
    assert torch.all(out["gate_weights"] == 0.25)
    assert sum(p.numel() for p in a1.model.gate.parameters()) == 0
    assert not hasattr(a1.model, "class_reliability")


def test_a1_expert_confusions_equal_m(trained):
    m = PredictionRecord.load(os.path.join(_run(trained["output"], "M"), "eval", "test", "Test_Predictions.npz"))
    a1 = PredictionRecord.load(os.path.join(_run(trained["output"], "A1"), "eval", "test", "Test_Predictions.npz"))
    np.testing.assert_array_equal(m.expert_confusion, a1.expert_confusion)
    assert a1.reliability is None and np.all(a1.gate == np.float16(0.25))


def test_a1_reports_and_accounting(trained):
    run = _run(trained["output"], "A1")
    test_dir = os.path.join(run, "eval", "test")
    assert not os.path.exists(os.path.join(test_dir, "Class_Conditional_Reliability.csv"))
    assert not os.path.exists(os.path.join(test_dir, "Route_Confusion.csv"))  # no top expert under equal weights
    gate = pd.read_csv(os.path.join(test_dir, "Gate_By_Dataset.csv"))
    assert gate["own_expert_top_fraction"].isna().all()
    assert os.path.isfile(os.path.join(test_dir, "Expert_Performance_By_Dataset.csv"))
    resources = pd.read_csv(os.path.join(run, "eval", "Resource_Accounting.csv")).iloc[0]
    assert resources["gate_router_parameters"] == 0 and resources["trainable_parameters"] == 0
    manifest = json.load(open(os.path.join(run, "manifest.json")))
    assert manifest["stages_trained"] == ["C"] and manifest["selected_epochs"]["stage_c"] is None
    summary = json.load(open(os.path.join(run, "checkpoints", "stage_c_training_summary.json")))
    assert summary["selection_mode"] == "none" and summary["training_summary"]["optimizer_steps"] == 0


# ---------------------------------------------------------------- A2


def _bundles(trained, *conditions):
    return [load_bundle(os.path.join(_run(trained["output"], c), "bundle")) for c in conditions]


def test_a2_at_zero_reliability_is_exactly_a1(trained):
    a1, a2 = _bundles(trained, "A1", "A2")
    x = torch.from_numpy(_test_features(trained["output"], a1)[:300])
    with torch.no_grad():
        a2.model.class_reliability.zero_()
        torch.testing.assert_close(a2.model(x)["combined_probs"], a1.model(x)["combined_probs"], rtol=0, atol=1e-6)


def test_a2_mixes_each_class_with_a_fixed_softmax_of_r(trained):
    (a2,) = _bundles(trained, "A2")
    x = torch.from_numpy(_test_features(trained["output"], a2)[:300])
    with torch.no_grad():
        out = a2.model(x)
        reliability = a2.model.class_reliability
        weights = torch.softmax(reliability, dim=0)  # experts x classes, the same for every row
        scores = (weights.unsqueeze(0) * out["expert_probs"]).sum(dim=1)
        expected = scores / scores.sum(dim=1, keepdim=True)
    assert reliability.abs().max() > 0  # Stage C moved R away from its zero start
    assert torch.all(out["gate_weights"] == 0.25)
    torch.testing.assert_close(out["class_gate_weights"], weights.expand_as(out["class_gate_weights"]), rtol=0, atol=1e-6)
    torch.testing.assert_close(out["combined_probs"], expected, rtol=0, atol=1e-6)


def test_a2_trains_only_r_on_m_frozen_encoder_and_experts(trained):
    from dmoe.training.campaign import load_campaign
    from dmoe.training.config import load_config
    from dmoe.training.model_utils import apply_stage_c_trainability

    (a2,) = _bundles(trained, "A2")
    config = load_config(load_campaign().entry("A2").config_path)
    apply_stage_c_trainability(a2.model, config)
    assert {name for name, p in a2.model.named_parameters() if p.requires_grad} == {"class_reliability"}
    checkpoints = os.path.join(_run(trained["output"], "M"), "checkpoints")
    m_encoder = torch.load(os.path.join(checkpoints, "stage_A", "stage_a_encoder.pt"))["encoder_state"]
    m_bank = torch.load(os.path.join(checkpoints, "stage_B", "stage_b_expert_bank.pt"))["expert_bank_state"]
    state = torch.load(os.path.join(_run(trained["output"], "A2"), "checkpoints", "stage_C", "stage_c_full.pt"))["model_state"]
    assert all(torch.equal(state[f"encoder.{k}"], v) for k, v in m_encoder.items())
    assert all(torch.equal(state[f"expert_bank.{k}"], v) for k, v in m_bank.items())
    assert {k for k in state if not k.startswith(("encoder.", "expert_bank."))} == {"class_reliability"}


def test_a2_uses_m_stage_c_selection_without_load_balance(trained):
    run = _run(trained["output"], "A2")
    manifest = json.load(open(os.path.join(run, "manifest.json")))
    assert manifest["stages_trained"] == ["C"] and manifest["depends_on"] == {"stage_a": "M", "stage_b": "M"}
    summary = json.load(open(os.path.join(run, "checkpoints", "stage_c_training_summary.json")))
    assert summary["selection_mode"] == "best_val" and summary["best_epoch"] >= 1  # epoch 0 (R = 0) is never a candidate
    assert manifest["selected_epochs"]["stage_c"] == summary["best_epoch"]
    history = pd.read_csv(os.path.join(run, "Training_History.csv"))
    stage_c = history[history["stage"] == "C"]
    assert len(stage_c) >= 1 and (stage_c["train_balance_penalty"] == 0).all()
    assert (stage_c["train_reliability_penalty"] > 0).all()
    assert stage_c["train_total_loss"].to_numpy() == pytest.approx(
        (stage_c["train_ce_loss"] + 1e-4 * stage_c["train_reliability_penalty"]).to_numpy())


def test_a2_reports_static_weights_and_accounting(trained):
    run = _run(trained["output"], "A2")
    test_dir = os.path.join(run, "eval", "test")
    reliability = pd.read_csv(os.path.join(test_dir, "Class_Conditional_Reliability.csv"))
    totals = reliability.groupby("class")["reliability_only_expert_preference"].sum()
    np.testing.assert_allclose(totals.to_numpy(), 1.0, atol=1e-9)
    assert os.path.isfile(os.path.join(test_dir, "figures", "Static_Class_Weights_Heatmap.png"))
    assert not os.path.exists(os.path.join(test_dir, "Route_Confusion.csv"))
    record = PredictionRecord.load(os.path.join(test_dir, "Test_Predictions.npz"))
    assert record.reliability is not None and np.all(record.gate == np.float16(0.25))
    resources = pd.read_csv(os.path.join(run, "eval", "Resource_Accounting.csv")).iloc[0]
    r_size = len(record.expert_names) * len(record.class_names)  # 4 x 22 = 88 on the paper data
    assert resources["gate_router_parameters"] == r_size and resources["trainable_parameters"] == r_size


def test_parameter_count_is_checked_at_runtime():
    from dmoe.data.registry import DATASET_NAMES
    from dmoe.inference.bundle import build_model_for_bundle
    from dmoe.training.campaign import load_campaign
    from dmoe.training.config import load_config
    from dmoe.training.model_utils import check_parameter_count

    config = load_config(load_campaign().entry("A2").config_path)
    model = build_model_for_bundle({"architecture": config["architecture"], "model": config["model"], "input_dim": 47,
                                    "dataset_names": list(DATASET_NAMES), "class_names": [f"c{i}" for i in range(22)]})
    assert check_parameter_count(model, config, 47, 22) == 20208
    assert check_parameter_count(model, config, 47, 11) is None  # other data shapes (synthetic tests): skipped
    wrong = {**config, "condition": {**config["condition"], "expected_total_parameters": 20120}}
    with pytest.raises(ValueError, match="20,208 parameters, the config expects 20,120"):
        check_parameter_count(model, wrong, 47, 22)


def test_stage_a_with_another_representation_objective_is_rejected(trained):
    """A Stage-A encoder is reused only under the representation settings it was trained with."""
    from dmoe.training.campaign import load_campaign, resolve_unit_config
    from dmoe.training.checkpoint import load_validated_stage_a
    from synthetic import FAST_OVERRIDES

    config = resolve_unit_config(load_campaign(), "B2", 0, output_root=trained["output"],
                                 overrides=[*FAST_OVERRIDES, "training.representation.objective=ce"])
    metadata = torch.load(config["training"]["stage_a_checkpoint"])["metadata"]
    expected = {key: metadata[key] for key in ("encoder", "class_names", "feature_columns", "split_signature")}
    with pytest.raises(ValueError, match="representation"):
        load_validated_stage_a(config, expected)


# ---------------------------------------------------------------- post-hoc analyses


def _cli(name, trained, *args):
    import subprocess
    import sys

    from synthetic import FAST_OVERRIDES

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    roots = ["--data-root", trained["data"], "--output-root", trained["output"], "--scratch-root", trained["scratch"]]
    sets = [arg for override in FAST_OVERRIDES for arg in ("--set", override)]
    return subprocess.run([sys.executable, os.path.join(repo, "scripts", name), *roots, *sets, *args],
                          capture_output=True, text=True, cwd=repo)


def test_bias_offsets_fit_on_weighted_subset_and_improve_macro_f1():
    from dmoe.evaluation.bias_tuning import fit_offsets, fit_subset, macro_f1, weighted_confusion

    rng = np.random.default_rng(0)
    truth = rng.choice(3, size=30_000, p=[0.9, 0.08, 0.02])
    scores = rng.normal(size=(len(truth), 3)).astype(np.float32)
    scores[np.arange(len(truth)), truth] += 1.5
    scores[:, 0] += 1.0  # the model over-predicts the majority class
    rows, weights = fit_subset(truth, cap=2_000, seed=0)
    assert np.all(np.diff(rows) > 0)
    np.testing.assert_allclose(np.bincount(truth[rows], weights=weights), np.bincount(truth))
    offsets, start, best = fit_offsets(scores[rows], truth[rows], weights, np.arange(-3, 3.01, 0.25), passes=3)
    assert offsets[0] == 0 and best > start
    full_raw = macro_f1(weighted_confusion(truth, scores.argmax(1), np.ones(len(truth)), 3))
    full_tuned = macro_f1(weighted_confusion(truth, (scores + offsets).argmax(1), np.ones(len(truth)), 3))
    assert full_tuned > full_raw and start == pytest.approx(full_raw, abs=0.02)
    zero, _, _ = fit_offsets(scores[rows], truth[rows], weights, [0.0], passes=1)
    assert not zero.any()


def test_bias_tuning_cli_writes_per_run_results_and_summary(trained):
    result = _cli("bias_tuning.py", trained, "--only", "M", "B2", "A2", "--seeds", "0", "--device", "cpu")
    assert result.returncode == 0, result.stderr
    for condition in ("M", "B2", "A2"):
        run = json.load(open(os.path.join(_run(trained["output"], condition), "eval", "Bias_Tuning.json")))
        assert run["offsets"][0] == 0 and len(run["offsets"]) == len(run["class_names"])
        assert run["val"]["tuned"]["macro_f1"] >= run["val"]["raw"]["macro_f1"] - 1e-9
        raw = pd.read_csv(os.path.join(_run(trained["output"], condition), "eval", "test", "Overall_Metrics.csv"))
        overall = raw[raw["origin"] == "ALL"] if "origin" in raw else raw
        assert run["test"]["raw"]["macro_f1"] == pytest.approx(float(overall["macro_f1"].iloc[0]), abs=1e-6)
    summary = os.path.join(trained["output"], "summary")
    paired = pd.read_csv(os.path.join(summary, "Bias_Tuning_Paired_vs_M.csv"))
    assert set(paired["condition"]) == {"B2", "A2"} and set(paired["scores"]) == {"raw", "tuned"}
    assert set(pd.read_csv(os.path.join(summary, "Bias_Tuning_Summary.csv"))["origin"]) >= {"ALL"}
