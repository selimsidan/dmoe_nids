"""Every condition config builds a model with exactly the documented parameter count."""
import pytest

from dmoe.data.registry import DATASET_NAMES
from dmoe.inference.bundle import assert_dataset_blind_signature, build_model_for_bundle
from dmoe.training.campaign import load_campaign
from dmoe.training.config import load_config

CLASSES = ["Benign", *[f"class_{i}" for i in range(21)]]
EXPECTED = {"M": 22420, "B1": 22420, "B2": 22419, "B3": 22332, "A1": 20120, "A2": 20208, "A3": 80020}


def _model(condition):
    config = load_config(load_campaign().entry(condition).config_path)
    model = build_model_for_bundle({
        "architecture": config["architecture"], "model": config["model"], "input_dim": 47,
        "dataset_names": list(DATASET_NAMES), "class_names": CLASSES,
    })
    return config, model


@pytest.mark.parametrize("condition", sorted(EXPECTED))
def test_parameter_count(condition):
    config, model = _model(condition)
    total = sum(p.numel() for p in model.parameters())
    assert total == EXPECTED[condition] == config["condition"]["expected_total_parameters"]


def test_b2_head_widths():
    _, model = _model("B2")
    assert model.match_info["hidden_dims"] == [61, 48]
    assert abs(model.match_info["relative_error"]) < 0.005


def test_campaign_lists_all_conditions_in_dependency_order():
    campaign = load_campaign()
    assert campaign.condition_ids == ["M", "B1", "B2", "B3", "B4", "B5", "A1", "A2", "A3"]
    assert campaign.seeds == [0, 1, 2, 3, 4]
    assert campaign.split_mode == "fixed" and campaign.split_seed == 0


@pytest.mark.parametrize("condition", sorted(EXPECTED))
def test_forward_is_dataset_blind(condition):
    _, model = _model(condition)
    assert_dataset_blind_signature(model)


def test_a2_parameter_breakdown():
    """A2 is M without the gate: M's encoder (14,400) and experts (4 x 1,430) plus R (88)."""
    count = lambda module: sum(p.numel() for p in module.parameters())
    _, a2 = _model("A2")
    _, m = _model("M")
    assert count(a2.encoder) == count(m.encoder) == 14400
    assert count(a2.expert_bank) == count(m.expert_bank) == 4 * 1430
    assert count(a2.gate) == 0 and a2.class_reliability.numel() == 88
    assert count(m) - count(a2) == count(m.gate) == 2212


def test_conditions_differ_from_m_only_where_documented():
    base = load_config(load_campaign().entry("M").config_path)
    a1 = load_config(load_campaign().entry("A1").config_path)
    assert a1["architecture"] == "moe_dataset_uniform"
    for key in ("model", "training", "load_balance", "data"):
        assert a1[key] == base[key]
    a2 = load_config(load_campaign().entry("A2").config_path)
    assert a2["architecture"] == "moe_dataset_static_class_conditional"
    for key in ("model", "training", "data"):
        assert a2[key] == base[key]  # same Stage C as M: loss, R penalty, optimizer, epochs, selection
    assert a2["load_balance"] == {**base["load_balance"], "lambda_balance": 0.0}  # no gate to balance
    assert base["load_balance"]["lambda_balance"] > 0
    b3 = load_config(load_campaign().entry("B3").config_path)
    assert b3["training"]["stage_c"]["gate_supervision"] == "damex"
    assert b3["model"]["gate"]["routing"] == "top1"
    assert b3["load_balance"]["lambda_balance"] == 0.0


# Config hashes recorded in the manifests of the completed paper runs of the
# conditions that were kept when the condition set changed. If any of these
# changes, the existing runs would count as outdated and be retrained. A1 (the
# uniform average, called A2 before the renumbering) keeps its hash too: the
# condition header is not part of the hash.
KEPT_RUN_HASHES = {
    ("M", 0): "691c5f123aeccb44", ("M", 1): "8408baff1c50c413", ("M", 2): "637d54e9d6450d77",
    ("M", 3): "2df5dcb3badd14d9", ("M", 4): "1c5324acd846429c",
    ("B2", 0): "64b44a64fae009c4", ("B2", 1): "61e44e6d3e6fa052", ("B2", 2): "c985173ac4ec3b86",
    ("B2", 3): "29d7d66ebbe2599d", ("B2", 4): "d8584831dd4f1a7e",
    ("B3", 0): "12a7184a137fe31a", ("B3", 1): "caec788310aecbb8", ("B3", 2): "e098c26530ac9240",
    ("B3", 3): "f85b043b7666b988", ("B3", 4): "6cc331de16479f9a",
    ("A3", 0): "67cff7afe694aeaf", ("A3", 1): "33352f068049f4f0", ("A3", 2): "d3e0ed335bf5df76",
    ("A3", 3): "fc0b09ac1f6c8fd4", ("A3", 4): "1d1c12075bd69be5",
    # B1 was trained with the initial release (9e30315) and restored to the campaign unchanged.
    ("B1", 0): "4ca05281b1a7d987", ("B1", 1): "83b1de1c6ab8e310", ("B1", 2): "e0399a7bcf62a7c6",
    ("B1", 3): "5d4fbade15feb7c4", ("B1", 4): "1eff5a0da39cdd34",
    ("A1", 0): "b71d8829924080c6", ("A1", 1): "6f17d216356384f7", ("A1", 2): "40d1bed82fc66968",
    ("A1", 3): "69ed1b084c3500da", ("A1", 4): "9a1918a55cf02f7f",
}


@pytest.mark.parametrize("condition,seed", sorted(KEPT_RUN_HASHES))
def test_kept_conditions_keep_their_config_hash(condition, seed, tmp_path):
    from dmoe.training.campaign import resolve_unit_config
    from dmoe.training.config import config_hash

    config = resolve_unit_config(load_campaign(), condition, seed, output_root=str(tmp_path))
    assert config_hash(config) == KEPT_RUN_HASHES[(condition, seed)]
