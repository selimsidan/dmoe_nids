"""Baseline B4: one pooled random forest (scikit-learn trees), dataset-blind, full size.

Fairness contract with M (docs/METHOD.md): the same pooled training rows, the
same 47 prepared features, no dataset identity, the same square-root
inverse-frequency class weights (computed by M's function, used as per-row
sample weights), no resampling or rebalancing, and choices made on validation
data only.

The forest follows scikit-learn's ``RandomForestClassifier`` procedure tree by
tree: each tree draws a bootstrap sample (with replacement) of
``rows_per_tree`` rows from all training rows, multiplies the bootstrap counts
by the class weights, and grows a ``DecisionTreeClassifier`` (Gini, unlimited
depth, at least one row per leaf) that considers ``max_features`` random
features at every split. The forest predicts the mean of the trees' leaf class
distributions. Growing trees one by one (rather than through
``RandomForestClassifier``) lets every finished tree be saved, so a
disconnect costs at most the trees in progress; tree t of seed s always uses
the same random numbers, so a resumed run is identical to an uninterrupted one
and the number of parallel workers never changes a result.

Fixed by the contract (not configurable): Gini impurity, no depth or leaf
limit, ``min_samples_leaf`` 1, ``min_samples_split`` 2, bootstrap sampling.
Configured in ``configs/baselines/B4_pooled_random_forest.yaml``:

* ``trees``: forest size of every seed run (100, scikit-learn's default).
* ``rows_per_tree``: bootstrap sample size of each tree, or ``all`` for the
  textbook size n. Chosen once, before any accuracy is seen, by the compute
  rule of ``scripts/forest_pilot.py`` and then fixed here.
* ``tuning``: the only validation choice, ``max_features`` from a small grid,
  made once with ``tuning.trees`` trees of the tuning seed
  (``runs/B4/tuning/chosen.json``) and used unchanged for every seed. The
  seed run of the tuning seed reuses those trees (they are identical).
* ``pilot``: the compute rule (candidates and time budget) of the pilot.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np
import pandas as pd

from .. import paths
from ..evaluation.metrics import confusion_from_predictions, overall_from_confusion
from ..models.forest import RandomForestModel, load_tree, save_tree, tree_arrays_from_sklearn
from .checkpoint import stage_file

ARCHITECTURE = "pooled_random_forest"
STAGES = ["forest"]
FOREST_FILE = "forest.npz"
TREE_DIR = "forest_trees"
PROGRESS_FILE = "forest_progress.json"
SUMMARY_FILE = "stage_c_training_summary.json"
TUNING_DIR = "tuning"
CHOSEN_FILE = "chosen.json"
TUNING_LOG_FILE = "Tuning_Log.csv"
TUNING_CURVE_FILE = "Tuning_Curve.csv"
PILOT_FILE = "pilot.json"
# Fixed by the fairness contract: a fully grown, standard random-forest tree.
FIXED_TREE_PARAMS = {
    "criterion": "gini",
    "splitter": "best",
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "min_weight_fraction_leaf": 0.0,
    "max_leaf_nodes": None,
    "min_impurity_decrease": 0.0,
    "class_weight": None,  # the class weights enter as per-row sample weights (M's weights)
    "ccp_alpha": 0.0,
}
ALLOWED_KEYS = {"trees", "rows_per_tree", "tuning", "pilot"}
ALLOWED_GRID = {"max_features"}
# The paper's data (46.9M training rows) needs about this much memory; the notebooks check it.
MIN_RAM_GIB = 40
# Working memory of one tree in growth, per training row (bootstrap counts, weights, labels and
# scikit-learn's sample buffers), and per bootstrap row (the tree itself).
BYTES_PER_TRAIN_ROW = 56
BYTES_PER_SAMPLED_ROW = 64


# --------------------------------------------------------------------------------------
# Settings


def forest_settings(config: dict) -> dict:
    values = copy.deepcopy(config.get("random_forest") or {})
    unknown = set(values) - ALLOWED_KEYS
    if unknown:
        raise ValueError(f"random_forest has unknown keys {sorted(unknown)}; the fairness contract fixes the tree "
                         f"settings ({sorted(FIXED_TREE_PARAMS)}), see docs/METHOD.md")
    for key in ("trees", "tuning", "pilot"):
        if key not in values:
            raise ValueError(f"random_forest.{key} is missing")
    trees = int(values["trees"])
    tuning = values["tuning"]
    if trees < 1 or not 1 <= int(tuning["trees"]) <= trees:
        raise ValueError("random_forest needs trees >= tuning.trees >= 1")
    grid = tuning.get("grid") or {}
    if set(grid) != ALLOWED_GRID or not grid["max_features"]:
        raise ValueError(f"random_forest.tuning.grid must set exactly {sorted(ALLOWED_GRID)}")
    rows = values.get("rows_per_tree")
    if rows is not None and rows != "all" and int(rows) < 1:
        raise ValueError("random_forest.rows_per_tree must be a positive row count or 'all'")
    return values


def require_rows_per_tree(settings: dict):
    rows = settings.get("rows_per_tree")
    if rows is None:
        raise RuntimeError(
            "B4's rows_per_tree is not set yet. Run the timing pilot once (python scripts/forest_pilot.py), "
            "write its recommended value into configs/baselines/B4_pooled_random_forest.yaml and rerun "
            "(docs/METHOD.md, 'Rows per tree')."
        )
    return rows


def resolve_rows_per_tree(rows, train_rows: int) -> int:
    return int(train_rows) if rows == "all" else int(rows)


def sklearn_max_features(value):
    """Grid values as scikit-learn takes them: 'sqrt' or an integer feature count."""
    return value if isinstance(value, str) else int(value)


def resolved_max_features(value, n_features: int) -> int:
    if value == "sqrt":
        return max(1, int(math.sqrt(n_features)))
    return int(value)


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _read_json(path: str):
    with open(path) as handle:
        return json.load(handle)


def _write_json(value, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, default=str)
    os.replace(path + ".tmp", path)


def condition_dir(condition: str, output_root: str | None = None) -> str:
    return os.path.join(paths.output_root(output_root), "runs", condition)


# --------------------------------------------------------------------------------------
# Memory


def total_ram_bytes() -> int:
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return 0


def available_ram_bytes() -> int:
    """MemAvailable on Linux; total RAM elsewhere."""
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return total_ram_bytes()


def per_tree_bytes(train_rows: int, sampled_rows: int) -> int:
    return BYTES_PER_TRAIN_ROW * int(train_rows) + BYTES_PER_SAMPLED_ROW * int(sampled_rows)


def choose_workers(train_rows: int, sampled_rows: int) -> int:
    """Trees grown in parallel: one per CPU core, fewer if memory is short (never changes results)."""
    cores = int(os.environ.get("DMOE_FOREST_WORKERS", os.cpu_count() or 1))
    free = available_ram_bytes() * 0.9
    fits = int(free // max(per_tree_bytes(train_rows, sampled_rows), 1))
    if fits < 1:
        raise MemoryError(
            f"not enough memory to grow one tree: about {per_tree_bytes(train_rows, sampled_rows) / 2**30:.1f} GiB "
            f"needed, {available_ram_bytes() / 2**30:.1f} GiB available. B4 needs a High-RAM runtime "
            f"(about {MIN_RAM_GIB} GiB for the paper's data)."
        )
    return max(1, min(cores, fits))


# --------------------------------------------------------------------------------------
# Data


def _labels(split, chunk_rows: int = 4_000_000) -> np.ndarray:
    labels = np.empty(len(split.class_idx), dtype=np.int16)
    for start in range(0, len(labels), chunk_rows):
        stop = min(start + chunk_rows, len(labels))
        labels[start:stop] = np.asarray(split.class_idx[start:stop], dtype=np.int16)
    return labels


def _materialize(rows, chunk_rows: int = 1_000_000) -> np.ndarray:
    """Prepared (median-imputed, standardized) float32 rows of a split as one in-memory array."""
    out = np.empty(rows.shape, dtype=np.float32)
    for start in range(0, len(rows), chunk_rows):
        stop = min(start + chunk_rows, len(rows))
        out[start:stop] = rows[start:stop]
    return out


def class_weights(labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Square-root inverse-frequency class weights, normalized to mean 1: M's own function."""
    from .out_of_core_train import _loss_weights

    return _loss_weights(labels, num_classes, "cpu").numpy().astype(np.float64)


class TrainingRows:
    """All pooled training rows in memory, their labels and their per-row class weights."""

    def __init__(self, context):
        data = context.data
        started = time.monotonic()
        self.num_classes = len(data.class_names)
        self.feature_columns = list(context.feature_columns)
        self.y = _labels(data.train)
        self.rows = int(len(self.y))
        need = self.rows * len(self.feature_columns) * 4
        print(f"[B4] loading all {self.rows:,} training rows into memory ({need / 2**30:.1f} GiB)", flush=True)
        self.x = _materialize(data.train.features)
        self.class_weight = class_weights(self.y, self.num_classes)
        self.row_weight = self.class_weight[self.y]
        print(f"[B4] training rows ready in {(time.monotonic() - started) / 60:.1f} min", flush=True)


# --------------------------------------------------------------------------------------
# Trees


def tree_random_numbers(seed: int, tree: int) -> tuple[np.random.Generator, int]:
    """The bootstrap generator and the scikit-learn random_state of tree ``tree`` of seed ``seed``."""
    bootstrap = np.random.default_rng(np.random.SeedSequence([int(seed), int(tree), 0]))
    state = int(np.random.SeedSequence([int(seed), int(tree), 1]).generate_state(1, np.uint32)[0])
    return bootstrap, state


def fit_tree(rows: TrainingRows, *, seed: int, tree: int, sampled_rows: int, max_features) -> dict[str, np.ndarray]:
    """Grow one tree on its bootstrap sample; return its arrays (``dmoe.models.forest`` layout)."""
    from sklearn.tree import DecisionTreeClassifier

    bootstrap, state = tree_random_numbers(seed, tree)
    counts = np.bincount(bootstrap.integers(0, rows.rows, size=int(sampled_rows)), minlength=rows.rows)
    weight = counts * rows.row_weight
    del counts
    model = DecisionTreeClassifier(**FIXED_TREE_PARAMS, max_features=sklearn_max_features(max_features),
                                   random_state=state)
    model.fit(rows.x, rows.y, sample_weight=weight)
    del weight
    return tree_arrays_from_sklearn(model, rows.num_classes)


def tree_path(tree_dir: str, tree: int) -> str:
    return os.path.join(tree_dir, f"tree_{int(tree):04d}.npz")


def grow_trees(rows: TrainingRows, tree_dir: str, *, seed: int, trees: int, sampled_rows: int, max_features,
               label: str) -> dict:
    """Grow trees 0..trees-1 of ``seed`` that are not saved yet; save each one as soon as it is done.

    Returns the progress record (wall time over all sessions, resumptions).
    """
    os.makedirs(tree_dir, exist_ok=True)
    progress_path = os.path.join(tree_dir, PROGRESS_FILE)
    identity = {"seed": int(seed), "sampled_rows": int(sampled_rows), "max_features": max_features,
                "train_rows": rows.rows, "fixed": FIXED_TREE_PARAMS}
    progress = _read_json(progress_path) if os.path.isfile(progress_path) else {
        "identity": identity, "wall_seconds": 0.0, "resumed_with_trees": [], "tree_seconds": {},
    }
    if progress.get("identity") != json.loads(json.dumps(identity)):
        raise ValueError(f"{tree_dir} holds trees grown with different settings; move it away to regrow")
    pending = [t for t in range(trees) if not os.path.isfile(tree_path(tree_dir, t))]
    done = trees - len(pending)
    if not pending:
        return progress
    if done:
        progress["resumed_with_trees"].append(done)
        print(f"[B4 {label}] resuming: {done} of {trees} trees already saved", flush=True)
    workers = min(choose_workers(rows.rows, sampled_rows), len(pending))
    print(f"[B4 {label}] growing {len(pending)} tree(s) on {sampled_rows:,} bootstrap rows each, "
          f"max_features={max_features}, {workers} in parallel", flush=True)
    session_start = time.monotonic()
    wall_before = float(progress["wall_seconds"])

    def job(t: int):
        started = time.monotonic()
        arrays = fit_tree(rows, seed=seed, tree=t, sampled_rows=sampled_rows, max_features=max_features)
        save_tree(arrays, tree_path(tree_dir, t))
        return t, time.monotonic() - started, int(len(arrays["leaf_ptr"]) - 1), int(arrays["max_depth"])

    queue = list(pending)
    with ThreadPoolExecutor(workers) as pool:
        running = {pool.submit(job, queue.pop(0)) for _ in range(min(workers, len(queue)))}
        while running:
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                t, seconds, leaves, depth = future.result()
                done += 1
                progress["tree_seconds"][str(t)] = seconds
                progress["wall_seconds"] = wall_before + time.monotonic() - session_start
                _write_json(progress, progress_path)
                elapsed = time.monotonic() - session_start
                eta = elapsed / max(done - (trees - len(pending)), 1) * (trees - done)
                print(f"[B4 {label}] tree {t} done in {seconds / 60:.1f} min ({leaves:,} leaves, depth {depth}); "
                      f"{done}/{trees} saved, about {eta / 60:.0f} min left", flush=True)
                if queue:
                    running.add(pool.submit(job, queue.pop(0)))
    return progress


def forest_header(rows: TrainingRows, class_names: list[str], *, seed: int, sampled_rows: int, max_features,
                  rows_per_tree) -> dict:
    return {
        "class_names": list(class_names),
        "feature_columns": list(rows.feature_columns),
        "seed": int(seed),
        "rows_per_tree": rows_per_tree,
        "sampled_rows": int(sampled_rows),
        "train_rows": rows.rows,
        "max_features": max_features,
        "max_features_resolved": resolved_max_features(max_features, len(rows.feature_columns)),
        "fixed_tree_params": FIXED_TREE_PARAMS,
        "class_weights": rows.class_weight.tolist(),
        "procedure": "scikit-learn DecisionTreeClassifier per tree on a bootstrap sample (counts x class weights)",
    }


def load_forest(tree_dir: str, trees: int, header: dict) -> RandomForestModel:
    return RandomForestModel.from_trees([load_tree(tree_path(tree_dir, t)) for t in range(trees)], header)


# --------------------------------------------------------------------------------------
# Validation predictions (tuning)


def validation_curve(forest: RandomForestModel, context, chunk_rows: int = 262_144) -> pd.DataFrame:
    """Validation macro-F1 of the first k trees, for every k (one pass over the validation rows)."""
    split = context.data.val
    classes = forest.num_classes
    trees = forest.num_trees
    confusion = np.zeros((trees, classes, classes), dtype=np.int64)

    def predictions_after_each_tree(x: np.ndarray) -> np.ndarray:
        totals = np.zeros((len(x), classes), dtype=np.float64)
        predicted = np.empty((trees, len(x)), dtype=np.int16)
        for t in range(trees):
            forest._accumulate(x, totals, range(t, t + 1))
            predicted[t] = (totals / (t + 1)).astype(np.float32).argmax(axis=1)
        return predicted

    workers = max(1, forest.threads)
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(split.class_idx), chunk_rows):
            stop = min(start + chunk_rows, len(split.class_idx))
            x = np.ascontiguousarray(np.asarray(split.features[start:stop], dtype=np.float32))
            truth = np.asarray(split.class_idx[start:stop], dtype=np.int64)
            bounds = np.linspace(0, len(x), workers + 1).astype(np.int64)
            parts = [x[bounds[i]:bounds[i + 1]] for i in range(workers) if bounds[i + 1] > bounds[i]]
            predicted = np.concatenate(list(pool.map(predictions_after_each_tree, parts)), axis=1)
            for t in range(trees):
                confusion[t] += confusion_from_predictions(truth, predicted[t], classes)
    return pd.DataFrame({
        "trees": np.arange(1, trees + 1),
        "val_macro_f1": [float(overall_from_confusion(confusion[t])["macro_f1"]) for t in range(trees)],
    })


# --------------------------------------------------------------------------------------
# Tuning (once, before the first seed run)


def tuning_dir(condition: str, output_root: str | None = None) -> str:
    return os.path.join(condition_dir(condition, output_root), TUNING_DIR)


def tuning_signature(config: dict, context) -> str:
    settings = forest_settings(config)
    payload = {
        "trees": settings["trees"], "rows_per_tree": settings.get("rows_per_tree"), "tuning": settings["tuning"],
        "fixed": FIXED_TREE_PARAMS, "split_signatures": dict(context.split_signatures),
        "preprocessing_signature": context.preprocessing_signature,
    }
    return _hash(payload)


def _grid_id(value) -> str:
    return f"max_features-{value}"


def read_chosen(condition: str, output_root: str | None = None) -> dict | None:
    path = os.path.join(tuning_dir(condition, output_root), CHOSEN_FILE)
    return _read_json(path) if os.path.isfile(path) else None


def run_tuning(config: dict, context, rows: TrainingRows) -> dict:
    """Choose max_features by validation macro-F1 of a ``tuning.trees`` forest of the tuning seed."""
    settings = forest_settings(config)
    run = config["run"]
    condition, output_root = run["condition"], run["output_root"]
    directory = tuning_dir(condition, output_root)
    signature = tuning_signature(config, context)
    chosen = read_chosen(condition, output_root)
    if chosen and chosen.get("tuning_signature") == signature:
        return chosen
    marker = os.path.join(directory, "tuning_signature.json")
    if (os.path.isfile(marker) and _read_json(marker).get("signature") != signature) or (
            chosen and "max_features" not in chosen):
        raise ValueError(
            f"{directory} holds tuning for different B4 settings or data, or of an earlier condition that used the "
            "ID B4 (for example a retired gradient-boosting baseline). It is never reused: move that folder (and "
            "any runs/B4/seed<k> of the earlier condition) out of runs/ to keep it, then rerun."
        )
    _write_json({"signature": signature}, marker)
    tuning = settings["tuning"]
    seed, trees = int(tuning["seed"]), int(tuning["trees"])
    sampled = resolve_rows_per_tree(require_rows_per_tree(settings), rows.rows)
    log_path = os.path.join(directory, TUNING_LOG_FILE)
    log = pd.read_csv(log_path) if os.path.isfile(log_path) else pd.DataFrame()
    done = set(log["config_id"]) if not log.empty else set()
    curves = []
    for value in tuning["grid"]["max_features"]:
        config_id = _grid_id(value)
        tree_dir = os.path.join(directory, config_id)
        progress = grow_trees(rows, tree_dir, seed=seed, trees=trees, sampled_rows=sampled, max_features=value,
                              label=f"tuning {config_id}")
        curve_path = os.path.join(tree_dir, TUNING_CURVE_FILE)
        if config_id in done and os.path.isfile(curve_path):
            curves.append(pd.read_csv(curve_path).assign(config_id=config_id))
            continue
        header = forest_header(rows, context.data.class_names, seed=seed, sampled_rows=sampled, max_features=value,
                               rows_per_tree=settings["rows_per_tree"])
        forest = load_forest(tree_dir, trees, header)
        print(f"[B4 tuning {config_id}] validation macro-F1 after each of {trees} trees", flush=True)
        curve = validation_curve(forest, context, int(config["evaluation"].get("prediction_chunk_rows", 262_144)))
        curve.to_csv(curve_path, index=False)
        curves.append(curve.assign(config_id=config_id))
        size = forest.size_summary()
        row = {"config_id": config_id, "max_features": value,
               "max_features_resolved": resolved_max_features(value, len(rows.feature_columns)),
               "seed": seed, "trees": trees, "sampled_rows": sampled, "train_rows": rows.rows,
               "val_macro_f1": float(curve["val_macro_f1"].iloc[-1]), "leaves": size["leaves"],
               "max_depth_max": size["max_depth_max"], "wall_seconds": progress["wall_seconds"]}
        print(f"[B4 tuning {config_id}] val_macro_f1={row['val_macro_f1']:.6f} ({trees} trees)", flush=True)
        log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)
        log.to_csv(log_path + ".tmp", index=False)
        os.replace(log_path + ".tmp", log_path)
    pd.concat(curves, ignore_index=True).to_csv(os.path.join(directory, TUNING_CURVE_FILE), index=False)
    order = [_grid_id(v) for v in tuning["grid"]["max_features"]]
    log["grid_order"] = log["config_id"].map(order.index)
    best = log.sort_values(["val_macro_f1", "grid_order"], ascending=[False, True], kind="stable").iloc[0]
    value = tuning["grid"]["max_features"][int(best["grid_order"])]
    chosen = {
        "condition": condition,
        "max_features": value,
        "max_features_resolved": resolved_max_features(value, len(rows.feature_columns)),
        "config_id": str(best["config_id"]),
        "val_macro_f1": float(best["val_macro_f1"]),
        "tuning_seed": seed,
        "tuning_trees": trees,
        "sampled_rows": sampled,
        "candidates": {str(r["config_id"]): float(r["val_macro_f1"]) for _, r in log.iterrows()},
        "rule": "highest validation macro-F1 at tuning.trees trees; ties to the earlier grid value",
        "tuning_signature": signature,
    }
    _write_json(chosen, os.path.join(directory, CHOSEN_FILE))
    print(f"[B4 tuning] chosen max_features={value} (val_macro_f1={chosen['val_macro_f1']:.6f})", flush=True)
    return chosen


# --------------------------------------------------------------------------------------
# One seed run


def train_forest_unit(config: dict, context) -> RandomForestModel:
    """One B4 seed: tune once if needed, grow ``trees`` trees, save ``stage_C/forest.npz``."""
    settings = forest_settings(config)
    checkpoint_dir = config["training"]["checkpoint_dir"]
    final_path = stage_file(checkpoint_dir, "C", FOREST_FILE)
    summary_path = os.path.join(checkpoint_dir, SUMMARY_FILE)
    if os.path.isfile(final_path) and os.path.isfile(summary_path):
        print("[B4] forest already complete; loading it", flush=True)
        return _load_with_summary(final_path, summary_path)
    rows_per_tree = require_rows_per_tree(settings)
    run = config["run"]
    condition, seed = run["condition"], int(run["seed"])
    rows = TrainingRows(context)
    chosen = run_tuning(config, context, rows)
    sampled = resolve_rows_per_tree(rows_per_tree, rows.rows)
    trees = int(settings["trees"])
    max_features = chosen["max_features"]
    tree_dir = os.path.join(checkpoint_dir, TREE_DIR)
    if seed == int(chosen["tuning_seed"]):
        # The tuning trees of the chosen value are trees 0..k-1 of this seed (same random numbers).
        source = os.path.join(tuning_dir(condition, run["output_root"]), chosen["config_id"])
        copied = 0
        for t in range(int(chosen["tuning_trees"])):
            target = tree_path(tree_dir, t)
            if os.path.isfile(tree_path(source, t)) and not os.path.isfile(target):
                os.makedirs(tree_dir, exist_ok=True)
                shutil.copy2(tree_path(source, t), target)
                copied += 1
        if copied:
            print(f"[B4 seed {seed}] reusing {copied} identical tuning tree(s) of {chosen['config_id']}", flush=True)
    progress = grow_trees(rows, tree_dir, seed=seed, trees=trees, sampled_rows=sampled, max_features=max_features,
                          label=f"seed {seed}")
    header = forest_header(rows, context.data.class_names, seed=seed, sampled_rows=sampled,
                           max_features=max_features, rows_per_tree=rows_per_tree)
    forest = load_forest(tree_dir, trees, header)
    del rows
    forest.save(final_path)
    size = forest.size_summary()
    summary = {
        "best_epoch": None,
        "best_validation_macro_f1": None,
        "selection_mode": "none (max_features chosen once in tuning)",
        "training_summary": {
            "optimizer_steps": 0, "epochs_completed": 0, "selected_epoch": None,
            "examples_seen": int(trees * sampled), "wall_seconds": float(progress["wall_seconds"]),
        },
        "forest": {
            **size, "max_features": max_features, "max_features_resolved": chosen["max_features_resolved"],
            "rows_per_tree": rows_per_tree, "sampled_rows": sampled, "train_rows": header["train_rows"],
            "tuning": chosen, "resumed_with_trees": progress.get("resumed_with_trees", []),
            "fixed_tree_params": FIXED_TREE_PARAMS,
        },
    }
    _write_json(summary, summary_path)
    # The assembled forest replaces the per-tree checkpoints (the tuning trees stay in runs/<B4>/tuning).
    shutil.rmtree(tree_dir, ignore_errors=True)
    print(f"[B4 seed {seed}] forest saved: {size['trees']} trees, {size['leaves']:,} leaves, "
          f"{size['stored_numbers']:,} stored numbers", flush=True)
    return _load_with_summary(final_path, summary_path)


def _load_with_summary(final_path: str, summary_path: str) -> RandomForestModel:
    forest = RandomForestModel.load(final_path)
    summary = _read_json(summary_path)
    forest.training_summary = {"C": summary["training_summary"]}
    forest.forest_info = summary.get("forest", {})
    return forest


# --------------------------------------------------------------------------------------
# Timing pilot: fixes rows_per_tree once, by a compute rule decided before any accuracy is seen


def run_pilot(config: dict, context, out_path: str) -> dict:
    """Time one batch of parallel trees per candidate size and apply the rule in ``random_forest.pilot``.

    Candidates are tried from the smallest up; the pilot stops at the first
    one that does not fit. A candidate fits when the projected time of one
    seed run (growing ``trees`` trees plus predicting the validation and
    test rows) is within ``max_hours_per_seed`` and the measured peak memory
    is within ``ram_fraction`` of the machine's RAM. The pilot grows its
    trees with the most expensive ``max_features`` of the tuning grid, never
    looks at labels of validation or test rows, and saves no tree.
    """
    import resource

    settings = forest_settings(config)
    pilot = settings["pilot"]
    rows = TrainingRows(context)
    n_features = len(rows.feature_columns)
    max_features = max(settings["tuning"]["grid"]["max_features"], key=lambda v: resolved_max_features(v, n_features))
    trees = int(settings["trees"])
    predict_rows = len(context.data.val.class_idx) + len(context.data.test.class_idx)
    sample = np.ascontiguousarray(np.asarray(context.data.val.features[:200_000], dtype=np.float32))
    ram = total_ram_bytes()
    results = []
    record = {"rule": pilot, "trees": trees, "train_rows": rows.rows, "max_features_timed": max_features,
              "cpu_count": os.cpu_count(), "ram_bytes": ram, "candidates": results}
    for candidate in pilot["candidates"]:
        sampled = resolve_rows_per_tree(candidate, rows.rows)
        if sampled > rows.rows and candidate != "all":
            continue
        workers = choose_workers(rows.rows, sampled)
        print(f"[B4 pilot] {candidate}: growing {workers} tree(s) in parallel on {sampled:,} rows each", flush=True)
        started = time.monotonic()
        with ThreadPoolExecutor(workers) as pool:
            grown = list(pool.map(lambda t: fit_tree(rows, seed=10_000, tree=t, sampled_rows=sampled,
                                                     max_features=max_features), range(workers)))
        batch_seconds = time.monotonic() - started
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if os.uname().sysname == "Linux" else 1)
        forest = RandomForestModel.from_trees(grown, {"class_names": list(context.data.class_names),
                                                       "feature_columns": rows.feature_columns})
        started = time.monotonic()
        forest.predict_proba(sample)
        predict_seconds_per_tree_row = (time.monotonic() - started) / (len(sample) * forest.num_trees)
        bytes_per_tree = sum(sum(v.nbytes for v in tree.values()) for tree in grown) / len(grown)
        train_hours = math.ceil(trees / workers) * batch_seconds / 3600
        predict_hours = predict_seconds_per_tree_row * predict_rows * trees / 3600
        result = {
            "candidate": candidate, "sampled_rows": sampled, "workers": workers,
            "batch_seconds": batch_seconds, "projected_train_hours_per_seed": train_hours,
            "projected_predict_hours_per_seed": predict_hours,
            "projected_hours_per_seed": train_hours + predict_hours,
            "leaves_per_tree_mean": float(np.mean([len(t["leaf_ptr"]) - 1 for t in grown])),
            "max_depth_max": int(max(int(t["max_depth"]) for t in grown)),
            "forest_array_gib_per_seed": bytes_per_tree * trees / 2**30,
            "peak_memory_gib": peak / 2**30,
        }
        result["fits"] = bool(result["projected_hours_per_seed"] <= float(pilot["max_hours_per_seed"])
                              and peak <= float(pilot["ram_fraction"]) * ram)
        results.append(result)
        print(f"[B4 pilot] {candidate}: {batch_seconds / 60:.1f} min per batch -> about "
              f"{result['projected_hours_per_seed']:.1f} h per seed ({train_hours:.1f} h growing, "
              f"{predict_hours:.1f} h predicting), peak memory {result['peak_memory_gib']:.1f} GiB, "
              f"forest {result['forest_array_gib_per_seed']:.1f} GiB: {'fits' if result['fits'] else 'does not fit'}",
              flush=True)
        _write_json(record, out_path)
        del grown, forest
        if not result["fits"]:
            break
    fitting = [r["candidate"] for r in results if r["fits"]]
    record["recommended_rows_per_tree"] = fitting[-1] if fitting else None
    _write_json(record, out_path)
    return record
