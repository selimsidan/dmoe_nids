"""B1 (generic MoE): M's architecture with experts that own no dataset."""
import os

import numpy as np
import pandas as pd
import torch

from dmoe.inference.bundle import load_bundle
from dmoe.training.campaign import condition_stages, load_campaign
from dmoe.training.config import load_config
from dmoe.training.out_of_core_train import pooled_budget_row_batches


def _run(root, condition, seed=0):
    return os.path.join(root, "runs", condition, f"seed{seed}")


def _checkpoint(root, condition, stage, name):
    return torch.load(os.path.join(_run(root, condition), "checkpoints", f"stage_{stage}", name),
                      map_location="cpu", weights_only=False)


def _train_rows(root):
    base = os.path.join(root, "cache", "splits")
    sizes = {}
    for name in sorted(os.listdir(base)):
        directory = os.path.join(base, name, next(d for d in os.listdir(os.path.join(base, name)) if d.startswith("split-")))
        sizes[name] = len(np.load(os.path.join(directory, "train_y.npy"), mmap_mode="r"))
    return sizes


def test_b1_config_and_stages():
    campaign = load_campaign()
    entry = campaign.entry("B1")
    config = load_config(entry.config_path)
    assert config["architecture"] == "moe_basic_class_conditional"
    assert config["training"]["stage_b"]["warmstart_mode"] == "generic_pooled"
    assert config["training"]["stage_c"]["freeze_experts"] is True  # as in M: only gate and R train in Stage C
    assert config["training"]["stage_c"]["gate_supervision"] == "none"
    assert entry.depends_on == {"stage_a": "M"}
    assert condition_stages(campaign, "B1") == ["B", "C"]
    m = load_config(campaign.entry("M").config_path)
    assert config["model"] == m["model"]  # same architecture widths as M


def test_b1_experts_are_generic_and_share_m_encoder(trained):
    out = trained["output"]
    b1 = load_bundle(os.path.join(_run(out, "B1"), "bundle"))
    assert b1.expert_names == ["expert_0", "expert_1", "expert_2", "expert_3"]
    assert b1.labels["dataset_names"] != b1.expert_names
    assert "stage_a_encoder.safetensors" not in os.listdir(os.path.join(_run(out, "B1"), "bundle"))
    m = load_bundle(os.path.join(_run(out, "M"), "bundle"))
    for key, value in m.model.encoder.state_dict().items():
        torch.testing.assert_close(b1.model.encoder.state_dict()[key], value, rtol=0, atol=0)
    assert sum(p.numel() for p in b1.model.parameters()) == sum(p.numel() for p in m.model.parameters())


def test_b1_stage_b_uses_pooled_streams_with_m_exposure(trained):
    out = trained["output"]
    stage_b = _checkpoint(out, "B1", "B", "stage_b_expert_bank.pt")
    assert stage_b["dataset_names"] == ["expert_0", "expert_1", "expert_2", "expert_3"]
    summary = stage_b["training_summary"]
    epochs = summary["epochs_completed"]
    sizes = _train_rows(out)
    assert summary["owned_examples_seen"] == 0
    assert summary["pooled_examples_seen"] == summary["examples_seen"] == epochs * sum(sizes.values())
    history = pd.read_csv(os.path.join(_run(out, "B1"), "Training_History.csv"))
    rows = history[history.stage == "B"].groupby("dataset", sort=False)["rows"].first()
    assert list(rows.index) == stage_b["dataset_names"]
    assert list(rows) == sorted(sizes.values(), reverse=True)  # expert i: as long as the i-th largest dataset
    assert not any(name.startswith("Validation_Expert_Owned") for _, _, files in os.walk(_run(out, "B1")) for name in files)


def test_b1_stage_c_trains_gate_and_reliability_only(trained):
    out = trained["output"]
    stage_b = _checkpoint(out, "B1", "B", "stage_b_expert_bank.pt")["expert_bank_state"]
    stage_c = _checkpoint(out, "B1", "C", "stage_c_full.pt")["model_state"]
    for key, value in stage_b.items():
        torch.testing.assert_close(stage_c[f"expert_bank.{key}"], value, rtol=0, atol=0)


def test_b1_routing_has_no_own_expert(trained):
    gate = pd.read_csv(os.path.join(_run(trained["output"], "B1"), "eval", "test", "Gate_By_Dataset.csv"))
    assert gate["own_expert_top_fraction"].isna().all()
    assert {f"mean_gate__expert_{i}" for i in range(4)} <= set(gate.columns)


def test_pooled_stream_ignores_dataset_boundaries():
    rng = np.random.default_rng(0)
    rows = np.concatenate(list(pooled_budget_row_batches(1000, 300, rng, 64, 128, 2)))
    assert len(rows) == len(np.unique(rows)) == 300
    # Shuffled blocks from across the pooled range, not one contiguous (dataset-like) slice.
    assert rows.max() - rows.min() + 1 > len(rows) and len(np.unique(rows // 128)) >= 3
