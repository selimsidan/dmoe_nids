"""Stage A/B/C training on the disk-backed NF-v3 data with bounded memory.

Stage A trains the shared encoder (probe CE + balanced SupCon) on all pooled
training rows. Stage B freezes it and trains the experts: one expert per
dataset on that dataset's rows (M), generic experts on pooled rows (B1), or a
private encoder + head per dataset (A3). A1 has no encoder (``model.encoder.kind: identity``) and therefore no
Stage A: its experts and gate read the standardized features directly. Stage C trains the gate (and the class reliability
matrix) on all pooled rows and keeps the epoch with the best validation
macro-F1. A2 has no Stage-C training: ``assemble_uniform_stage_c`` combines
M's encoder and experts with fixed equal weights.

Each stage reseeds torch with the training seed and draws its batch order
from NumPy generators seeded by ``seed + offset``, so stages give identical
results whether they run in one process or in separate ones.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..evaluation.validation_report import (
    selection_dir,
    write_owned_expert_validation_ooc,
    write_validation_report_ooc,
)
from ..models.encoder import (
    SharedEncoder,
    build_encoder,
    encoder_output_dim,
    is_identity_encoder,
    resolve_encoder_config,
)
from ..models.losses import dataset_aux_loss, load_balance_penalty
from ..models.moe import ClassConditionalMoEDatasetNIDS, MoEDatasetNIDS
from ..models.representation_losses import StageARepresentationObjective, representation_config

from .checkpoint import (
    STAGE_A_FILE,
    STAGE_B_FILE,
    STAGE_C_FILE,
    clear_progress,
    load_progress,
    load_configured_stage_b,
    load_validated_stage_a,
    save_progress,
    save_stage_a,
    save_stage_b,
    save_stage_c,
    stage_a_metadata,
    stage_file,
)
from .config import NON_SCIENTIFIC_TRAINING_KEYS
from .gate_supervision import gate_weights_for_task, lambda_dataset_aux
from .model_utils import (
    BASIC_MOE_ARCHITECTURES,
    PRIVATE_ENCODER_ARCHITECTURES,
    apply_stage_c_trainability,
    bank_kind_for_architecture,
    build_expert_bank,
    build_model,
    check_parameter_count,
    expert_input_dim,
    expert_forward_one,
    expert_names_for_architecture,
    expert_train_params,
    initialize_private_expert_encoders,
)
from .optim import optimizer_hparams
from .out_of_core_data import OutOfCoreContext, class_counts
from .training_history import append_training_history

CONTRACT_FILE = "run_contract.json"
STAGE_C_SUMMARY_FILE = "stage_c_training_summary.json"
REPRESENTATION_COVERAGE_FILE = "Representation_Batch_Coverage.csv"
ORCHESTRATION_TRAINING_KEYS = NON_SCIENTIFIC_TRAINING_KEYS


def _hash(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def _normalize_contract(contract: dict) -> dict:
    """Remove execution scheduling fields from old and new run contracts."""
    normalized = copy.deepcopy(contract)
    normalized.pop("signature", None)
    training = normalized.get("training", {})
    for key in ORCHESTRATION_TRAINING_KEYS:
        training.pop(key, None)
    normalized["signature"] = _hash(normalized)
    return normalized


def ensure_run_contract(config: dict, context: OutOfCoreContext) -> dict:
    checkpoint_dir = config["training"]["checkpoint_dir"]
    training_contract = {
        key: copy.deepcopy(value) for key, value in config["training"].items()
        if key not in ORCHESTRATION_TRAINING_KEYS
    }
    model_contract = copy.deepcopy(config["model"])
    contract = {
        "format_version": 2,
        "execution_mode": "out_of_core_full",
        "architecture": config["architecture"],
        "active_datasets": context.data.active_datasets,
        "class_names": context.data.class_names,
        "feature_columns": context.feature_columns,
        "split_seed": context.split_seed,
        "split_signatures": context.split_signatures,
        "preprocessing_signature": context.preprocessing_signature,
        "model": model_contract,
        "load_balance": config["load_balance"],
        "training": training_contract,
    }
    contract["signature"] = _hash(contract)
    path = os.path.join(checkpoint_dir, CONTRACT_FILE)
    if os.path.isfile(path):
        with open(path) as handle:
            previous = json.load(handle)
        previous = _normalize_contract(previous)
        if previous != contract:
            completed = [
                stage for stage, name in (("A", STAGE_A_FILE), ("B", STAGE_B_FILE), ("C", STAGE_C_FILE))
                if os.path.isfile(stage_file(checkpoint_dir, stage, name))
            ]
            changed = sorted(key for key in set(previous) | set(contract)
                             if key != "signature" and previous.get(key) != contract.get(key))
            raise ValueError(
                f"Run contract changed for checkpoint directory {checkpoint_dir} (differs in {changed}); "
                f"existing stages={completed}. These checkpoints were trained with different settings "
                "(for example an earlier condition with the same ID) and are never reused. Move that run "
                "directory out of runs/ (to keep it) or pass --force-restart (which deletes it) to retrain."
            )
    else:
        os.makedirs(checkpoint_dir, exist_ok=True)
        temporary = path + ".tmp"
        with open(temporary, "w") as handle:
            json.dump(contract, handle, indent=2, sort_keys=True)
        os.replace(temporary, path)
    return contract


def _bounded_slices(length: int, batch_size: int):
    start = 0
    while start < length:
        remaining = length - start
        end = start + batch_size - 1 if remaining == batch_size + 1 and batch_size > 2 else min(start + batch_size, length)
        yield slice(start, end)
        start = end


def _empty_representation_coverage(num_classes: int) -> dict[str, np.ndarray | int]:
    return {
        "batch_appearances": np.zeros(num_classes, dtype=np.int64),
        "singleton_batches": np.zeros(num_classes, dtype=np.int64),
        "anchors_seen": np.zeros(num_classes, dtype=np.int64),
        "anchors_with_positive": np.zeros(num_classes, dtype=np.int64),
        "batches_seen": 0,
    }


def _restore_representation_coverage(value: dict | None, num_classes: int) -> dict[str, np.ndarray | int]:
    coverage = _empty_representation_coverage(num_classes)
    if not value:
        return coverage
    for key in ("batch_appearances", "singleton_batches", "anchors_seen", "anchors_with_positive"):
        restored = np.asarray(value.get(key, coverage[key]), dtype=np.int64)
        if restored.shape != (num_classes,):
            raise ValueError(f"Stage-A representation coverage field {key!r} has shape {restored.shape}")
        coverage[key] = restored
    coverage["batches_seen"] = int(value.get("batches_seen", 0))
    return coverage


def _update_representation_coverage(coverage: dict, labels: torch.Tensor, num_classes: int) -> None:
    counts = torch.bincount(labels.detach(), minlength=num_classes).cpu().numpy().astype(np.int64)
    present = counts > 0
    valid = counts >= 2
    coverage["batch_appearances"] += present
    coverage["singleton_batches"] += counts == 1
    coverage["anchors_seen"] += counts
    coverage["anchors_with_positive"] += np.where(valid, counts, 0)
    coverage["batches_seen"] += 1


def _coverage_checkpoint_value(coverage: dict) -> dict:
    return {
        key: value.tolist() if isinstance(value, np.ndarray) else int(value)
        for key, value in coverage.items()
    }


def _write_representation_coverage(checkpoint_dir: str, class_names: list[str], coverage: dict) -> str:
    rows = []
    for index, class_name in enumerate(class_names):
        appearances = int(coverage["batch_appearances"][index])
        singleton = int(coverage["singleton_batches"][index])
        anchors = int(coverage["anchors_seen"][index])
        valid = int(coverage["anchors_with_positive"][index])
        rows.append({
            "class": class_name,
            "batches_seen": int(coverage["batches_seen"]),
            "batch_appearances": appearances,
            "singleton_batches": singleton,
            "singleton_fraction_when_present": singleton / appearances if appearances else 0.0,
            "anchors_seen": anchors,
            "anchors_with_same_class_positive": valid,
            "valid_anchor_fraction": valid / anchors if anchors else 0.0,
        })
    anchors = int(np.asarray(coverage["anchors_seen"]).sum())
    valid = int(np.asarray(coverage["anchors_with_positive"]).sum())
    rows.append({
        "class": "__ALL__",
        "batches_seen": int(coverage["batches_seen"]),
        "batch_appearances": int(np.asarray(coverage["batch_appearances"]).sum()),
        "singleton_batches": int(np.asarray(coverage["singleton_batches"]).sum()),
        "singleton_fraction_when_present": (
            float(np.asarray(coverage["singleton_batches"]).sum())
            / max(1, int(np.asarray(coverage["batch_appearances"]).sum()))
        ),
        "anchors_seen": anchors,
        "anchors_with_same_class_positive": valid,
        "valid_anchor_fraction": valid / anchors if anchors else 0.0,
    })
    path = stage_file(checkpoint_dir, "A", REPRESENTATION_COVERAGE_FILE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".tmp"
    pd.DataFrame(rows).to_csv(temporary, index=False)
    os.replace(temporary, path)
    return path


def shuffled_row_batches(
    start: int,
    stop: int,
    rng: np.random.Generator,
    batch_size: int,
    block_rows: int,
    buffer_blocks: int,
):
    """Use every row once while shuffling through a bounded block buffer."""
    if stop <= start:
        return
    blocks = [(left, min(left + block_rows, stop)) for left in range(start, stop, block_rows)]
    if len(blocks) > 1 and blocks[-1][1] - blocks[-1][0] == 1:
        blocks[-2] = (blocks[-2][0], blocks[-1][1])
        blocks.pop()
    order = rng.permutation(len(blocks))
    for window_start in range(0, len(order), buffer_blocks):
        window = order[window_start : window_start + buffer_blocks]
        row_ids = np.concatenate([
            np.arange(blocks[int(i)][0], blocks[int(i)][1], dtype=np.int64) for i in window
        ])
        rng.shuffle(row_ids)
        for section in _bounded_slices(len(row_ids), batch_size):
            yield row_ids[section]


def pooled_budget_row_batches(
    total_rows: int,
    target_rows: int,
    rng: np.random.Generator,
    batch_size: int,
    block_rows: int,
    buffer_blocks: int,
):
    """Draw a bounded-memory pooled permutation truncated to an exposure budget.

    The target controls only how many pooled rows are seen.  Dataset identity
    never participates in row selection, which makes this suitable for the
    exposure-matched generic-MoE (B1) and pooled (B2) controls.
    """
    if target_rows <= 0 or total_rows <= 0:
        return
    if target_rows > total_rows:
        raise ValueError("pooled exposure target cannot exceed the pooled row count")
    emitted = 0
    for row_ids in shuffled_row_batches(
        0, total_rows, rng, batch_size, block_rows, buffer_blocks
    ):
        remaining = target_rows - emitted
        if remaining <= 0:
            break
        selected = row_ids[:remaining]
        if len(selected):
            yield selected
            emitted += len(selected)
    if emitted != target_rows:
        raise RuntimeError(
            f"pooled exposure emitted {emitted} rows; expected {target_rows}"
        )


def _batch(split, row_ids, device):
    features = np.asarray(split.features[row_ids], dtype=np.float32)
    labels = np.asarray(split.class_idx[row_ids], dtype=np.int64)
    datasets = np.asarray(split.dataset_idx[row_ids], dtype=np.int64)
    return (
        torch.from_numpy(features).to(device, non_blocking=True),
        torch.from_numpy(labels).to(device, non_blocking=True),
        torch.from_numpy(datasets).to(device, non_blocking=True),
    )


def _loss_weights(labels, num_classes: int, device) -> torch.Tensor:
    counts = class_counts(labels, num_classes)
    present = counts > 0
    weights = np.zeros(num_classes, dtype=np.float64)
    weights[present] = np.sqrt(counts[present].sum() / (present.sum() * counts[present]))
    weights[present] /= weights[present].mean()
    print("[ooc] sqrt-inverse-frequency class weights:", {
        int(i): round(float(weight), 4) for i, weight in enumerate(weights) if weight > 0
    })
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _settings(config: dict):
    training = config["training"]
    return (
        int(training["batch_size"]),
        int(training.get("shuffle_block_rows", 65_536)),
        int(training.get("shuffle_buffer_blocks", 8)),
    )


def _expert_optimizer(params, config: dict) -> torch.optim.Optimizer:
    lr, weight_decay = optimizer_hparams(config, "b")
    return torch.optim.Adam(
        params,
        lr=lr,
        weight_decay=weight_decay,
    )


def _progress_reporter(tag: str, total_rows: int, every_rows: int):
    """Return a cheap row-progress callback for long Colab epochs."""
    started = time.monotonic()
    next_report = max(1, every_rows)

    def memory_status() -> str:
        values = {}
        try:
            with open("/proc/self/status") as handle:
                for line in handle:
                    key, _, value = line.partition(":")
                    if key in {"VmRSS", "VmHWM"}:
                        amount = float(value.split()[0]) / 1024
                        values[key] = f"{amount:.0f}MiB"
        except (OSError, ValueError, IndexError):
            pass
        parts = []
        if "VmRSS" in values:
            parts.append(f"rss={values['VmRSS']}")
        if "VmHWM" in values:
            parts.append(f"rss_peak={values['VmHWM']}")
        if torch.cuda.is_available():
            parts.extend([
                f"cuda_alloc={torch.cuda.memory_allocated() / 2**20:.0f}MiB",
                f"cuda_reserved={torch.cuda.memory_reserved() / 2**20:.0f}MiB",
            ])
        return " ".join(parts)

    def report(rows_seen: int, *, force: bool = False) -> None:
        nonlocal next_report
        if not force and rows_seen < next_report:
            return
        elapsed = time.monotonic() - started
        rate = rows_seen / elapsed if elapsed > 0 else 0.0
        percent = 100.0 * rows_seen / total_rows if total_rows else 100.0
        print(
            f"[{tag}] progress={rows_seen:,}/{total_rows:,} ({percent:.1f}%) "
            f"elapsed={elapsed / 60:.1f}m rate={rate:,.0f} rows/s {memory_status()}",
            flush=True,
        )
        while next_report <= rows_seen:
            next_report += max(1, every_rows)

    return report


def run_stage_a_ooc(config: dict, context: OutOfCoreContext) -> SharedEncoder:
    data = context.data
    device = torch.device(config["training"]["device"])
    torch.manual_seed(config.get("seed", 0))
    model_cfg = config["model"]
    if is_identity_encoder(model_cfg["encoder"]):
        raise ValueError("a condition with an identity encoder has no Stage A")
    encoder_role = "encoder"
    encoder = build_encoder(
        data.train.features.shape[1], model_cfg["latent_dim"],
        resolve_encoder_config(model_cfg, encoder_role),
    ).to(device)
    objective = StageARepresentationObjective(
        model_cfg["latent_dim"], len(data.class_names), config
    ).to(device)
    lr, weight_decay = optimizer_hparams(config, "a")
    optimizer = torch.optim.Adam(
        [*encoder.parameters(), *objective.parameters()], lr=lr,
        weight_decay=weight_decay,
    )
    representation = representation_config(config)
    if representation["class_weighting"] == "legacy":
        weights = _loss_weights(data.train.class_idx, len(data.class_names), device)
    elif representation["class_weighting"] == "none":
        weights = None
    else:
        raise ValueError("training.representation.class_weighting must be legacy or none")
    checkpoint_dir = config["training"]["checkpoint_dir"]
    start_epoch = 0
    optimizer_steps = 0
    examples_seen = 0
    coverage = _empty_representation_coverage(len(data.class_names))
    started = time.monotonic()
    progress = load_progress(checkpoint_dir, "A")
    if progress:
        encoder.load_state_dict(progress["encoder_state"])
        objective.load_state_dict(progress["objective_state"])
        optimizer.load_state_dict(progress["optimizer_state"])
        start_epoch = int(progress["epoch"])
        optimizer_steps = int(progress.get("optimizer_steps", 0))
        examples_seen = int(progress.get("examples_seen", 0))
        coverage = _restore_representation_coverage(
            progress.get("representation_coverage"), len(data.class_names)
        )
        print(f"[Stage A/ooc] resuming at epoch {start_epoch}")
    batch_size, block_rows, buffer_blocks = _settings(config)
    progress_every = int(config["training"].get("progress_every_rows", 1_000_000))
    for epoch in range(start_epoch, int(config["training"]["epochs_a"])):
        epoch_started = time.monotonic()
        rng = np.random.default_rng(config.get("seed", 0) + epoch)
        encoder.train(); objective.train()
        totals = {"ce": 0.0, "metric": 0.0, "total": 0.0}; rows_seen = 0
        report_progress = _progress_reporter(
            f"Stage A/ooc epoch {epoch + 1}", len(data.train.class_idx), progress_every
        )
        batches = shuffled_row_batches(
            0, len(data.train.class_idx), rng, batch_size, block_rows, buffer_blocks
        )
        for row_ids in batches:
            features, labels, _ = _batch(data.train, row_ids, device)
            _update_representation_coverage(coverage, labels, len(data.class_names))
            optimizer.zero_grad(set_to_none=True)
            loss, parts, _ = objective(encoder(features), labels, weights)
            loss.backward(); optimizer.step()
            optimizer_steps += 1; examples_seen += len(row_ids)
            for name in totals:
                totals[name] += float(parts[name].item()) * len(row_ids)
            rows_seen += len(row_ids)
            report_progress(rows_seen)
        report_progress(rows_seen, force=True)
        averages = {name: totals[name] / rows_seen for name in totals}
        representation_weight = float(representation["weight"])
        print(
            f"[Stage A/ooc] epoch {epoch + 1}: objective={objective.objective} "
            f"CE={averages['ce']:.6f} metric={averages['metric']:.6f} "
            f"total={averages['total']:.6f} rows={rows_seen:,}"
        )
        append_training_history(config, {
            "stage": "A", "encoder_role": encoder_role, "dataset": "ALL",
            "epoch": epoch + 1, "objective": objective.objective,
            "learning_rate": optimizer.param_groups[0]["lr"], "rows": rows_seen,
            "optimizer_steps": optimizer_steps, "examples_seen": examples_seen,
            "epoch_seconds": time.monotonic() - epoch_started,
            "train_ce_loss": averages["ce"],
            "train_representation_loss": averages["metric"],
            "train_weighted_representation_loss": representation_weight * averages["metric"],
            "train_representation_fraction": (
                representation_weight * averages["metric"] / averages["total"]
                if averages["total"] else 0.0
            ),
            "train_total_loss": averages["total"],
        })
        save_progress(checkpoint_dir, "A", {
            "epoch": epoch + 1, "encoder_state": encoder.state_dict(),
            "objective_state": objective.state_dict(), "optimizer_state": optimizer.state_dict(),
            "optimizer_steps": optimizer_steps, "examples_seen": examples_seen,
            "representation_coverage": _coverage_checkpoint_value(coverage),
        })
    combined_split_signature = _hash(context.split_signatures)
    metadata = stage_a_metadata(
        config,
        data,
        split_signature=combined_split_signature,
        feature_columns=context.feature_columns,
        encoder_role=encoder_role,
    )
    metadata["training_summary"] = {
        "optimizer_steps": optimizer_steps,
        "examples_seen": examples_seen,
        "epochs_completed": int(config["training"]["epochs_a"]),
        "wall_seconds": time.monotonic() - started,
        "selected_epoch": int(config["training"]["epochs_a"]),
    }
    _write_representation_coverage(checkpoint_dir, data.class_names, coverage)
    anchors_seen = int(np.asarray(coverage["anchors_seen"]).sum())
    valid_anchors = int(np.asarray(coverage["anchors_with_positive"]).sum())
    metadata["training_summary"]["representation_valid_anchor_fraction"] = (
        valid_anchors / anchors_seen if anchors_seen else 0.0
    )
    metadata["representation_coverage_file"] = REPRESENTATION_COVERAGE_FILE
    save_stage_a(
        checkpoint_dir,
        encoder.state_dict(),
        data.class_names,
        metadata=metadata,
        representation_state=objective.state_dict(),
        representation_config=representation,
    )
    clear_progress(checkpoint_dir, "A")
    return encoder


def _frozen_encoder(
    config: dict, context: OutOfCoreContext, device, role: str = "encoder"
) -> SharedEncoder:
    data = context.data; model_cfg = config["model"]
    encoder = build_encoder(
        data.train.features.shape[1], model_cfg["latent_dim"],
        resolve_encoder_config(model_cfg, role),
    ).to(device)
    if is_identity_encoder(resolve_encoder_config(model_cfg, role)):
        return encoder.eval()  # no parameters and no Stage A to load
    encoder.load_state_dict(load_validated_stage_a(
        config,
        stage_a_metadata(
            config, data, split_signature=_hash(context.split_signatures),
            feature_columns=context.feature_columns, encoder_role=role,
        ),
        role,
    )["encoder_state"])
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder


def run_stage_b_ooc(config: dict, context: OutOfCoreContext):
    data = context.data; device = torch.device(config["training"]["device"])
    torch.manual_seed(config.get("seed", 0))
    bank_kind = bank_kind_for_architecture(config["architecture"])
    expert_names = expert_names_for_architecture(config["architecture"], data.active_datasets)
    input_dim = data.train.features.shape[1]
    # Expert width from the encoder config (64 for M's encoder, 47 for A1's identity encoder);
    # the encoder is built after the bank so the bank's initialization does not depend on it.
    width = encoder_output_dim(input_dim, config["model"]["latent_dim"], config["model"]["encoder"])
    bank = build_expert_bank(
        bank_kind, expert_names, expert_input_dim(config["architecture"], width, config["model"]),
        len(data.class_names), config["model"], input_dim=input_dim,
    ).to(device)
    checkpoint_dir = config["training"]["checkpoint_dir"]
    warmstart_mode = config["training"].get("stage_b", {}).get("warmstart_mode", "dataset")
    if warmstart_mode not in {"dataset", "generic_pooled"}:
        raise ValueError("training.stage_b.warmstart_mode must be dataset or generic_pooled")
    generic_pooled = warmstart_mode == "generic_pooled"
    pooled_weights = None

    primary_role = "gate_encoder" if bank_kind == "private_encoder" else "encoder"
    encoder = _frozen_encoder(config, context, device, primary_role)
    if bank_kind == "private_encoder":
        private_source = _frozen_encoder(config, context, device, "private_encoder")
        initialize_private_expert_encoders(bank, private_source)
    progress = load_progress(checkpoint_dir, "B")
    resume_dataset = 0; resume_epoch = 0; optimizer_state = None
    optimizer_steps = examples_seen = 0
    owned_examples_seen = 0
    started = time.monotonic()
    if progress:
        bank.load_state_dict(progress["expert_bank_state"])
        resume_dataset = int(progress["dataset_i"]); resume_epoch = int(progress["epoch"])
        optimizer_state = progress.get("optimizer_state")
        optimizer_steps = int(progress.get("optimizer_steps", 0))
        examples_seen = int(progress.get("examples_seen", 0))
        owned_examples_seen = int(progress.get("owned_examples_seen", 0))
    batch_size, block_rows, buffer_blocks = _settings(config)
    progress_every = int(config["training"].get("progress_every_rows", 1_000_000))
    if generic_pooled:
        # B1: expert i sees a pooled random stream as long as the i-th largest
        # dataset (the exposure M's experts get), with pooled class weights.
        exposure_budgets = sorted(
            (
                bounds.stop - bounds.start
                for bounds in data.train.dataset_slices.values()
            ),
            reverse=True,
        )
        loop_names = expert_names
        pooled_weights = _loss_weights(
            data.train.class_idx, len(data.class_names), device
        )
    else:
        exposure_budgets = []
        loop_names = data.active_datasets

    for dataset_i, name in enumerate(loop_names):
        if dataset_i < resume_dataset:
            continue
        if generic_pooled:
            bounds = None
            total_rows = int(exposure_budgets[dataset_i])
            weights = pooled_weights
        else:
            bounds = data.train.dataset_slices[name]
            total_rows = bounds.stop - bounds.start
            local_labels = data.train.class_idx[bounds]
            weights = _loss_weights(local_labels, len(data.class_names), device)
        optimizer = _expert_optimizer(expert_train_params(bank, dataset_i), config)
        first_epoch = resume_epoch if dataset_i == resume_dataset else 0
        if dataset_i == resume_dataset and optimizer_state:
            optimizer.load_state_dict(optimizer_state)
        for epoch in range(first_epoch, int(config["training"]["epochs_b"])):
            epoch_started = time.monotonic()
            rng = np.random.default_rng(config.get("seed", 0) + dataset_i * 10_000 + epoch)
            loss_sum = 0.0
            rows_seen = 0
            report_progress = _progress_reporter(
                f"Stage B/ooc:{name} epoch {epoch + 1}", total_rows, progress_every
            )
            batches = (
                pooled_budget_row_batches(
                    len(data.train.class_idx), total_rows, rng,
                    batch_size, block_rows, buffer_blocks,
                )
                if generic_pooled
                else shuffled_row_batches(
                    bounds.start, bounds.stop, rng,
                    batch_size, block_rows, buffer_blocks,
                )
            )
            for row_ids in batches:
                features, labels, _ = _batch(data.train, row_ids, device)
                if getattr(bank, "expects_raw_input", False):
                    expert_input = features
                else:
                    with torch.no_grad():
                        expert_input = encoder(features)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(
                    expert_forward_one(bank, dataset_i, expert_input), labels, weight=weights
                )
                loss.backward(); optimizer.step()
                optimizer_steps += 1
                examples_seen += len(row_ids)
                owned_examples_seen += len(row_ids)
                loss_sum += float(loss.item()) * len(row_ids)
                rows_seen += len(row_ids)
                report_progress(rows_seen)
            report_progress(rows_seen, force=True)
            print(
                f"[Stage B/ooc:{name}] epoch {epoch + 1}: "
                f"CE={loss_sum / rows_seen:.6f} rows={rows_seen:,}"
            )
            append_training_history(config, {
                "stage": "B",
                "encoder_role": "private_expert" if bank_kind == "private_encoder" else "expert",
                "dataset": name, "epoch": epoch + 1, "objective": "ce",
                "learning_rate": optimizer.param_groups[0]["lr"],
                "rows": rows_seen,
                "optimizer_steps": optimizer_steps, "examples_seen": examples_seen,
                "epoch_seconds": time.monotonic() - epoch_started,
                "train_ce_loss": loss_sum / rows_seen,
                "train_total_loss": loss_sum / rows_seen,
            })
            save_progress(checkpoint_dir, "B", {
                "dataset_i": dataset_i, "epoch": epoch + 1,
                "expert_bank_state": bank.state_dict(), "optimizer_state": optimizer.state_dict(),
                "optimizer_steps": optimizer_steps, "examples_seen": examples_seen,
                "owned_examples_seen": owned_examples_seen,
            })
        # Mark this expert complete before moving to the next one.
        save_progress(checkpoint_dir, "B", {
            "dataset_i": dataset_i + 1, "epoch": 0,
            "expert_bank_state": bank.state_dict(), "optimizer_state": None,
            "optimizer_steps": optimizer_steps, "examples_seen": examples_seen,
            "owned_examples_seen": owned_examples_seen,
        })
    save_stage_b(
        checkpoint_dir,
        bank.state_dict(),
        expert_names,
        bank_kind,
        training_summary={
            "optimizer_steps": optimizer_steps,
            "examples_seen": examples_seen,
            "epochs_completed": int(config["training"]["epochs_b"]),
            "wall_seconds": time.monotonic() - started,
            "selected_epoch": int(config["training"]["epochs_b"]),
            "owned_examples_seen": 0 if generic_pooled else owned_examples_seen,
            "pooled_examples_seen": owned_examples_seen if generic_pooled else 0,
        },
    )
    if not generic_pooled:
        write_owned_expert_validation_ooc(
            encoder, bank, context, config,
            stage_file(checkpoint_dir, "B", "Validation_Expert_Owned_StageB.csv"),
        )
    clear_progress(checkpoint_dir, "B")
    return bank

def build_ooc_model(config: dict, context: OutOfCoreContext, device) -> torch.nn.Module:
    data = context.data; model_cfg = config["model"]
    role = "gate_encoder" if config["architecture"] in PRIVATE_ENCODER_ARCHITECTURES else "encoder"
    encoder = build_encoder(
        data.train.features.shape[1], model_cfg["latent_dim"],
        resolve_encoder_config(model_cfg, role),
    ).to(device)
    if not is_identity_encoder(resolve_encoder_config(model_cfg, role)):
        encoder.load_state_dict(load_validated_stage_a(
            config,
            stage_a_metadata(
                config, data, split_signature=_hash(context.split_signatures),
                feature_columns=context.feature_columns, encoder_role=role,
            ),
            role,
        )["encoder_state"])
    model = build_model(config["architecture"], encoder, data.active_datasets, data.class_names, model_cfg).to(device)
    check_parameter_count(model, config, data.train.features.shape[1], len(data.class_names))
    stage_b = load_configured_stage_b(
        config,
        expected_dataset_names=list(model.expert_bank.dataset_names),
        expected_bank_kind=bank_kind_for_architecture(config["architecture"]),
    )
    model.expert_bank.load_state_dict(stage_b["expert_bank_state"])
    apply_stage_c_trainability(model, config)
    return model


def _validation_macro_f1(model, split, num_classes: int, device, chunk_rows: int) -> float:
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(split.class_idx), chunk_rows):
            stop = min(start + chunk_rows, len(split.class_idx))
            features = np.asarray(split.features[start:stop], dtype=np.float32)
            truth = np.asarray(split.class_idx[start:stop], dtype=np.int64)
            prediction = model.predict(torch.from_numpy(features).to(device, non_blocking=True)).cpu().numpy()
            confusion += np.bincount(
                truth * num_classes + prediction, minlength=num_classes * num_classes
            ).reshape(num_classes, num_classes)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    tp = np.diag(confusion)
    precision = np.divide(tp, predicted, out=np.zeros(num_classes), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros(num_classes), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(num_classes), where=(precision + recall) != 0)
    return float(f1[support > 0].mean())


def _expert_anchor(model) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().clone()
        for name, parameter in model.expert_bank.named_parameters()
    }


def _expert_anchor_penalty(model, anchor: dict[str, torch.Tensor]) -> torch.Tensor:
    squared_sum = None
    parameter_count = 0
    for name, parameter in model.expert_bank.named_parameters():
        value = (parameter - anchor[name]).square().sum()
        squared_sum = value if squared_sum is None else squared_sum + value
        parameter_count += parameter.numel()
    if squared_sum is None or parameter_count == 0:
        raise ValueError("expert bank has no parameters to anchor")
    return squared_sum / parameter_count


def run_stage_c_ooc(config: dict, context: OutOfCoreContext):
    data = context.data; device = torch.device(config["training"]["device"])
    torch.manual_seed(config.get("seed", 0))
    model = build_ooc_model(config, context, device)
    stage_b_anchor = _expert_anchor(model)
    apply_stage_c_trainability(model, config)
    lr, weight_decay = optimizer_hparams(config, "c")
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=lr, weight_decay=weight_decay,
    )
    weights = _loss_weights(data.train.class_idx, len(data.class_names), device)
    stage_cfg = config["training"]["stage_c"]
    expert_update_policy = stage_cfg.get("expert_update_policy", "all")
    if expert_update_policy not in {"all", "assigned_only"}:
        raise ValueError("training.stage_c.expert_update_policy must be 'all' or 'assigned_only'")
    anchor_lambda = float(stage_cfg.get("lambda_expert_anchor", 0.0))
    if anchor_lambda < 0:
        raise ValueError("training.stage_c.lambda_expert_anchor must be non-negative")
    reliability_lambda = float(stage_cfg.get("lambda_reliability", 0.0))
    if reliability_lambda < 0:
        raise ValueError("training.stage_c.lambda_reliability must be non-negative")
    supervision = stage_cfg.get("gate_supervision", "light_aux")
    aux_lambda = lambda_dataset_aux(config)
    balance_lambda = float(config["load_balance"]["lambda_balance"])
    checkpoint_dir = config["training"]["checkpoint_dir"]
    start_epoch = 0
    best_val_macro_f1 = -float("inf")
    best_model_state = None
    best_epoch = None
    patience_left = int(config["training"].get("early_stopping_patience", 5))
    selection_mode = config["training"].get("selection_mode", "fixed_epochs")
    if selection_mode not in {"fixed_epochs", "best_val"}:
        raise ValueError("training.selection_mode must be fixed_epochs or best_val")
    optimizer_steps = examples_seen = 0
    started = time.monotonic()
    progress = load_progress(checkpoint_dir, "C")
    if progress:
        model.load_state_dict(progress["model_state"])
        optimizer.load_state_dict(progress["optimizer_state"])
        start_epoch = int(progress["epoch"])
        best_val_macro_f1 = float(progress.get("best_val_macro_f1", best_val_macro_f1))
        best_model_state = progress.get("best_model_state")
        best_epoch = progress.get("best_epoch")
        patience_left = int(progress.get("patience_left", patience_left))
        optimizer_steps = int(progress.get("optimizer_steps", 0))
        examples_seen = int(progress.get("examples_seen", 0))
        print(
            f"[Stage C/ooc] resuming at epoch {start_epoch + 1} "
            f"from completed epoch {start_epoch}",
            flush=True,
        )
    batch_size, block_rows, buffer_blocks = _settings(config)
    progress_every = int(config["training"].get("progress_every_rows", 1_000_000))
    completed_epoch = start_epoch
    for epoch in range(start_epoch, int(config["training"]["epochs_c"])):
        epoch_started = time.monotonic()
        completed_epoch = epoch + 1
        rng = np.random.default_rng(config.get("seed", 0) + 100_000 + epoch)
        totals = {
            "ce": 0.0, "balance": 0.0, "aux": 0.0,
            "anchor": 0.0, "reliability": 0.0,
        }; rows_seen = 0
        model.train()
        report_progress = _progress_reporter(
            f"Stage C/ooc epoch {epoch + 1}", len(data.train.class_idx), progress_every
        )
        for row_ids in shuffled_row_batches(0, len(data.train.class_idx), rng, batch_size, block_rows, buffer_blocks):
            features, labels, dataset_ids = _batch(data.train, row_ids, device)
            output = model(features)
            task_gate_weights = gate_weights_for_task(output["gate_weights"], supervision)
            ownership_ids = dataset_ids if expert_update_policy == "assigned_only" else None
            if isinstance(model, ClassConditionalMoEDatasetNIDS):
                class_gate_weights = model.class_gate_weights(task_gate_weights)
                training_probs = model.combine_class_conditional_probs_for_training(
                    class_gate_weights,
                    output["expert_probs"],
                    ownership_ids,
                    expert_update_policy,
                )
            elif model.routing_mode == "top1":
                training_probs = MoEDatasetNIDS.combine_top1_for_training(
                    task_gate_weights,
                    output["selected_probs"],
                    output["selected_experts"],
                    ownership_ids,
                    expert_update_policy,
                )
            else:
                training_probs = MoEDatasetNIDS.combine_probs_for_training(
                    task_gate_weights, output["expert_probs"], ownership_ids, expert_update_policy
                )
            ce = F.nll_loss(MoEDatasetNIDS.combined_probs_to_log_probs(training_probs), labels, weight=weights)
            balance = load_balance_penalty(output["gate_weights"])
            aux = dataset_aux_loss(output["gate_weights"], dataset_ids) if aux_lambda > 0 else ce.new_zeros(())
            anchor = _expert_anchor_penalty(model, stage_b_anchor) if anchor_lambda > 0 else ce.new_zeros(())
            reliability = (
                model.class_reliability.square().mean()
                if isinstance(model, ClassConditionalMoEDatasetNIDS)
                else ce.new_zeros(())
            )
            loss = (
                ce + balance_lambda * balance + aux_lambda * aux
                + anchor_lambda * anchor + reliability_lambda * reliability
            )
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            optimizer_steps += 1; examples_seen += len(row_ids)
            amount = len(row_ids); rows_seen += amount
            totals["ce"] += float(ce.item()) * amount
            totals["balance"] += float(balance.item()) * amount
            totals["aux"] += float(aux.item()) * amount
            totals["anchor"] += float(anchor.item()) * amount
            totals["reliability"] += float(reliability.item()) * amount
            report_progress(rows_seen)
        report_progress(rows_seen, force=True)
        print(
            f"[Stage C/ooc] epoch {epoch + 1}: CE={totals['ce']/rows_seen:.6f} "
            f"balance={totals['balance']/rows_seen:.6f} aux={totals['aux']/rows_seen:.6f} "
            f"anchor={totals['anchor']/rows_seen:.6f} policy={expert_update_policy} "
            f"reliability={totals['reliability']/rows_seen:.6f} "
            f"gate_supervision={supervision} rows={rows_seen:,}"
        )
        val_macro_f1 = np.nan
        improved: bool | float = np.nan
        if selection_mode == "best_val":
            val_macro_f1 = _validation_macro_f1(
                model, data.val, len(data.class_names), device,
                int(config["training"].get("validation_chunk_rows", 262_144)),
            )
            improved = val_macro_f1 > best_val_macro_f1 + 1e-12
            if improved:
                best_val_macro_f1 = val_macro_f1
                best_epoch = epoch + 1
                best_model_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                patience_left = int(config["training"].get("early_stopping_patience", 5))
            else:
                patience_left -= 1
            print(
                f"[Stage C/ooc] epoch {epoch + 1}: val_macro_f1={val_macro_f1:.6f} "
                f"best={best_val_macro_f1:.6f} patience_left={patience_left}"
            )
        average = {name: value / rows_seen for name, value in totals.items()}
        append_training_history(config, {
            "stage": "C", "encoder_role": "full_model", "dataset": "ALL",
            "epoch": epoch + 1, "objective": "joint",
            "learning_rate": optimizer.param_groups[0]["lr"], "rows": rows_seen,
            "optimizer_steps": optimizer_steps, "examples_seen": examples_seen,
            "epoch_seconds": time.monotonic() - epoch_started,
            "train_ce_loss": average["ce"],
            "train_balance_penalty": average["balance"],
            "train_dataset_aux_loss": average["aux"],
            "train_anchor_penalty": average["anchor"],
            "train_reliability_penalty": average["reliability"],
            "train_total_loss": (
                average["ce"] + balance_lambda * average["balance"]
                + aux_lambda * average["aux"] + anchor_lambda * average["anchor"]
                + reliability_lambda * average["reliability"]
            ),
            "val_macro_f1": val_macro_f1,
            "best_val_macro_f1": (
                best_val_macro_f1 if selection_mode == "best_val" else np.nan
            ),
            "improved": improved,
            "patience_left": patience_left if selection_mode == "best_val" else np.nan,
        })
        save_progress(checkpoint_dir, "C", {
            "epoch": epoch + 1, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "best_val_macro_f1": best_val_macro_f1, "best_model_state": best_model_state,
            "best_epoch": best_epoch, "patience_left": patience_left,
            "optimizer_steps": optimizer_steps, "examples_seen": examples_seen,
        })
        if selection_mode == "best_val" and patience_left <= 0:
            print(f"[Stage C/ooc] early stopping after epoch {epoch + 1}")
            break
    if selection_mode == "best_val" and best_model_state is not None:
        model.load_state_dict(best_model_state)
    bank_kind = bank_kind_for_architecture(config["architecture"])
    selected_epoch = best_epoch if selection_mode == "best_val" else completed_epoch
    summary = {
        "optimizer_steps": optimizer_steps,
        "examples_seen": examples_seen,
        "epochs_completed": completed_epoch,
        "wall_seconds": time.monotonic() - started,
        "selected_epoch": selected_epoch,
    }
    save_stage_c(
        checkpoint_dir, model.state_dict(), data.class_names, data.active_datasets,
        bank_kind, training_summary=summary,
    )
    write_validation_report_ooc(model, context, config)
    if config["architecture"] not in BASIC_MOE_ARCHITECTURES:  # B1's experts own no dataset
        write_owned_expert_validation_ooc(
            model.encoder, model.expert_bank, context, config,
            os.path.join(selection_dir(config), "Validation_Expert_Owned_StageC.csv"),
        )
    summary_path = os.path.join(checkpoint_dir, STAGE_C_SUMMARY_FILE)
    temporary = summary_path + ".tmp"
    with open(temporary, "w") as handle:
        json.dump(
            {
                "best_epoch": selected_epoch,
                "best_validation_macro_f1": best_val_macro_f1 if selection_mode == "best_val" else None,
                "selection_mode": selection_mode,
                "training_summary": summary,
            },
            handle, indent=2, sort_keys=True,
        )
    os.replace(temporary, summary_path)
    clear_progress(checkpoint_dir, "C")
    model.training_summary = {"C": summary}
    return model


def assemble_uniform_stage_c(config: dict, context: OutOfCoreContext):
    """A2: M's Stage-A encoder and Stage-B experts with fixed equal weights.

    Nothing is trained and no epoch is selected; the assembled model is
    written as the Stage-C checkpoint the rest of the pipeline expects.
    """
    data = context.data; device = torch.device(config["training"]["device"])
    model = build_ooc_model(config, context, device)
    model.eval()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable:
        raise ValueError(f"the uniform-average model must have no trainable parameters, found {trainable}")
    summary = {
        "optimizer_steps": 0, "examples_seen": 0, "epochs_completed": 0,
        "wall_seconds": 0.0, "selected_epoch": None,
        "note": "no Stage-C training: fixed equal expert weights, no validation-based selection",
    }
    checkpoint_dir = config["training"]["checkpoint_dir"]
    save_stage_c(
        checkpoint_dir, model.state_dict(), data.class_names, data.active_datasets,
        bank_kind_for_architecture(config["architecture"]), training_summary=summary,
    )
    summary_path = os.path.join(checkpoint_dir, STAGE_C_SUMMARY_FILE)
    with open(summary_path + ".tmp", "w") as handle:
        json.dump({"best_epoch": None, "best_validation_macro_f1": None, "selection_mode": "none",
                   "training_summary": summary}, handle, indent=2, sort_keys=True)
    os.replace(summary_path + ".tmp", summary_path)
    print("[Stage C/uniform] assembled M's encoder and experts with equal weights; nothing trained", flush=True)
    model.training_summary = {"C": summary}
    return model
