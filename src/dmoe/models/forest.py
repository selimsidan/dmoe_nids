"""A trained random forest stored as plain arrays, with its own NumPy predictor (baseline B4).

The trees are grown by scikit-learn (``dmoe.training.random_forest_baseline``)
and exported to arrays, so a saved forest is one ``forest.npz`` that loads
with ``allow_pickle=False``: no pickled objects, no scikit-learn version
dependence, and the arrays are exactly what the model's size counts.

Array layout (all trees concatenated; node and leaf indices are local to their tree):

* ``node_offset`` (trees + 1): the nodes of tree t are ``node_offset[t]:node_offset[t + 1]``.
* ``left``, ``right`` (int32): child node of every node. A leaf points to itself
  in both, so traversal simply stops moving.
* ``feature`` (int16), ``threshold`` (float64): the split ``x[feature] <= threshold``
  goes left. Thresholds stay float64, as in scikit-learn, so every comparison
  of a float32 feature value gives the same answer as ``DecisionTreeClassifier``.
* ``leaf_index`` (int32): leaf number of a node within its tree, -1 for split nodes.
* ``leaf_offset`` (trees + 1): the leaves of tree t are ``leaf_offset[t]:leaf_offset[t + 1]``.
* ``leaf_ptr``, ``leaf_class`` (uint8), ``leaf_prob`` (float32): each leaf's class
  distribution in compressed sparse rows (pure leaves store one entry).
* ``max_depth`` (int32, per tree) and ``header`` (JSON: classes, features, settings).

The forest's class probability is the mean over trees of each tree's leaf
distribution (scikit-learn's ``RandomForestClassifier.predict_proba``). Trees
are summed in a fixed order in float64; parallel threads split the rows, never
the trees, so results do not depend on the number of threads.

Size convention (docs/METHOD.md): every split node stores 2 numbers (feature
and threshold) and every leaf stores one probability per class, so the forest
stores ``2 * split_nodes + classes * leaves`` numbers. This is the number
reported in the parameter column.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

FORMAT_VERSION = 1
ARRAY_KEYS = (
    "node_offset", "left", "right", "feature", "threshold", "leaf_index",
    "leaf_offset", "leaf_ptr", "leaf_class", "leaf_prob", "max_depth",
)
PARAMETER_CONVENTION = "forest_stored_numbers: 2 per split node (feature, threshold) + 1 per class per leaf"


def tree_arrays_from_sklearn(tree, num_classes: int) -> dict[str, np.ndarray]:
    """Arrays of one fitted ``DecisionTreeClassifier`` in this module's per-tree layout.

    ``tree.classes_`` must be class indices (the global class numbering); a
    class absent from the tree's training labels simply never appears in a leaf.
    """
    t = tree.tree_
    nodes = int(t.node_count)
    left = np.asarray(t.children_left, dtype=np.int64)
    right = np.asarray(t.children_right, dtype=np.int64)
    is_leaf = left == -1
    own = np.arange(nodes, dtype=np.int64)
    left = np.where(is_leaf, own, left).astype(np.int32)
    right = np.where(is_leaf, own, right).astype(np.int32)
    feature = np.where(is_leaf, 0, np.asarray(t.feature)).astype(np.int16)
    threshold = np.where(is_leaf, 0.0, np.asarray(t.threshold, dtype=np.float64))
    leaf_nodes = np.flatnonzero(is_leaf)
    leaf_index = np.full(nodes, -1, dtype=np.int32)
    leaf_index[leaf_nodes] = np.arange(len(leaf_nodes), dtype=np.int32)
    values = np.asarray(t.value[leaf_nodes, 0, :], dtype=np.float64)
    totals = values.sum(axis=1, keepdims=True)
    values = np.divide(values, totals, out=np.zeros_like(values), where=totals > 0)
    classes = np.asarray(tree.classes_).astype(np.int64)
    if classes.min() < 0 or classes.max() >= num_classes:
        raise ValueError(f"tree classes {classes.tolist()} are outside 0..{num_classes - 1}")
    rows, columns = np.nonzero(values)
    counts = np.bincount(rows, minlength=len(leaf_nodes))
    leaf_ptr = np.zeros(len(leaf_nodes) + 1, dtype=np.int64)
    np.cumsum(counts, out=leaf_ptr[1:])
    return {
        "left": left, "right": right, "feature": feature, "threshold": threshold, "leaf_index": leaf_index,
        "leaf_ptr": leaf_ptr, "leaf_class": classes[columns].astype(np.uint8),
        "leaf_prob": values[rows, columns].astype(np.float32),
        "max_depth": np.asarray(int(t.max_depth), dtype=np.int32),
    }


def save_tree(arrays: dict[str, np.ndarray], path: str) -> None:
    """One tree's arrays (training checkpoint), written atomically."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = path + ".tmp.npz"
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def load_tree(path: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


class RandomForestModel:
    """A forest behind the interface the evaluation code uses (``forward(x)`` -> class probabilities).

    ``forward`` takes only the feature rows, in the order of the 47 feature
    columns recorded in the header; nothing else can reach the model.
    """

    architecture = "pooled_random_forest"
    routing_mode = None
    expert_names: list[str] = []

    def __init__(self, arrays: dict[str, np.ndarray], header: dict):
        missing = [key for key in ARRAY_KEYS if key not in arrays]
        if missing:
            raise ValueError(f"forest arrays are missing {missing}")
        self.arrays = {key: np.asarray(arrays[key]) for key in ARRAY_KEYS}
        self.header = dict(header)
        self.class_names = list(header["class_names"])
        self.feature_columns = list(header["feature_columns"])
        self.architecture = str(header.get("architecture", "pooled_random_forest"))  # B5 records its own
        self.training_summary: dict = {}
        self.threads = int(os.environ.get("DMOE_FOREST_THREADS", os.cpu_count() or 1))
        a = self.arrays
        if len(a["node_offset"]) != self.num_trees + 1 or len(a["leaf_offset"]) != self.num_trees + 1:
            raise ValueError("forest offsets do not match the number of trees")
        if int(a["node_offset"][-1]) != len(a["left"]) or int(a["leaf_offset"][-1]) + 1 != len(a["leaf_ptr"]):
            raise ValueError("forest arrays have inconsistent lengths")
        if a["feature"].size and int(a["feature"].max()) >= len(self.feature_columns):
            raise ValueError("a split uses a feature index outside the recorded feature columns")

    # ------------------------------------------------------------------ construction and storage

    @classmethod
    def from_trees(cls, trees: list[dict[str, np.ndarray]], header: dict) -> "RandomForestModel":
        """Concatenate per-tree arrays (from ``tree_arrays_from_sklearn``) in the given order."""
        if not trees:
            raise ValueError("a forest needs at least one tree")
        node_counts = [len(t["left"]) for t in trees]
        leaf_counts = [len(t["leaf_ptr"]) - 1 for t in trees]
        entry_counts = [len(t["leaf_class"]) for t in trees]
        entry_starts = np.concatenate([[0], np.cumsum(entry_counts)])
        arrays = {
            "node_offset": np.concatenate([[0], np.cumsum(node_counts)]).astype(np.int64),
            "leaf_offset": np.concatenate([[0], np.cumsum(leaf_counts)]).astype(np.int64),
            "left": np.concatenate([t["left"] for t in trees]).astype(np.int32),
            "right": np.concatenate([t["right"] for t in trees]).astype(np.int32),
            "feature": np.concatenate([t["feature"] for t in trees]).astype(np.int16),
            "threshold": np.concatenate([t["threshold"] for t in trees]).astype(np.float64),
            "leaf_index": np.concatenate([t["leaf_index"] for t in trees]).astype(np.int32),
            "leaf_ptr": np.concatenate(
                [t["leaf_ptr"][:-1] + start for t, start in zip(trees, entry_starts[:-1])] + [entry_starts[-1:]]
            ).astype(np.int64),
            "leaf_class": np.concatenate([t["leaf_class"] for t in trees]).astype(np.uint8),
            "leaf_prob": np.concatenate([t["leaf_prob"] for t in trees]).astype(np.float32),
            "max_depth": np.asarray([int(t["max_depth"]) for t in trees], dtype=np.int32),
        }
        return cls(arrays, {"format_version": FORMAT_VERSION, **header})

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        temporary = path + ".tmp.npz"
        np.savez_compressed(
            temporary, **self.arrays, header=np.array(json.dumps(self.header, sort_keys=True, default=str)),
        )
        os.replace(temporary, path)
        return path

    @classmethod
    def load(cls, path: str) -> "RandomForestModel":
        with np.load(path, allow_pickle=False) as saved:
            header = json.loads(str(saved["header"]))
            if header.get("format_version") != FORMAT_VERSION:
                raise ValueError(f"{path}: unsupported forest format {header.get('format_version')}")
            arrays = {key: saved[key] for key in ARRAY_KEYS}
        return cls(arrays, header)

    # ------------------------------------------------------------------ size

    @property
    def num_trees(self) -> int:
        return int(len(self.arrays["max_depth"]))

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def num_leaves(self) -> int:
        return int(self.arrays["leaf_offset"][-1])

    @property
    def num_split_nodes(self) -> int:
        return int(self.arrays["node_offset"][-1]) - self.num_leaves

    def stored_numbers(self) -> int:
        """The size convention of the paper: 2 per split node, one per class per leaf."""
        return 2 * self.num_split_nodes + self.num_classes * self.num_leaves

    def size_summary(self) -> dict:
        depth = self.arrays["max_depth"]
        return {
            "trees": self.num_trees,
            "leaves": self.num_leaves,
            "split_nodes": self.num_split_nodes,
            "stored_numbers": self.stored_numbers(),
            "parameter_convention": PARAMETER_CONVENTION,
            "max_depth_mean": float(depth.mean()),
            "max_depth_max": int(depth.max()),
            "leaves_per_tree_mean": self.num_leaves / self.num_trees,
            "array_bytes": int(sum(value.nbytes for value in self.arrays.values())),
        }

    # ------------------------------------------------------------------ prediction

    def _tree_view(self, t: int):
        a = self.arrays
        n0, n1 = int(a["node_offset"][t]), int(a["node_offset"][t + 1])
        return (a["left"][n0:n1], a["right"][n0:n1], a["feature"][n0:n1], a["threshold"][n0:n1],
                a["leaf_index"][n0:n1], int(a["leaf_offset"][t]))

    def leaves(self, x: np.ndarray, t: int) -> np.ndarray:
        """Global leaf row (into ``leaf_ptr``) reached by every row of ``x`` in tree ``t``."""
        left, right, feature, threshold, leaf_index, leaf_start = self._tree_view(t)
        rows = len(x)
        node = np.zeros(rows, dtype=np.int32)
        active = np.arange(rows)
        while active.size:
            current = node[active]
            go_left = x[active, feature[current]] <= threshold[current]
            following = np.where(go_left, left[current], right[current])
            node[active] = following
            active = active[following != current]
        return leaf_index[node].astype(np.int64) + leaf_start

    def _accumulate(self, x: np.ndarray, totals: np.ndarray, trees: range) -> None:
        a = self.arrays
        rows, classes = totals.shape
        for t in trees:
            leaf = self.leaves(x, t)
            start = a["leaf_ptr"][leaf]
            count = a["leaf_ptr"][leaf + 1] - start
            entries = int(count.sum())
            sample = np.repeat(np.arange(rows, dtype=np.int64), count)
            entry = np.repeat(start - (np.cumsum(count) - count), count) + np.arange(entries, dtype=np.int64)
            totals += np.bincount(
                sample * classes + a["leaf_class"][entry].astype(np.int64),
                weights=a["leaf_prob"][entry].astype(np.float64), minlength=rows * classes,
            ).reshape(rows, classes)

    def predict_proba(self, x, trees: int | None = None) -> np.ndarray:
        """Mean class distribution of the first ``trees`` trees (all by default), float64."""
        x = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
        if x.ndim != 2 or x.shape[1] != len(self.feature_columns):
            raise ValueError(f"expected rows with {len(self.feature_columns)} features, got shape {x.shape}")
        count = self.num_trees if trees is None else int(trees)
        totals = np.zeros((len(x), self.num_classes), dtype=np.float64)
        workers = max(1, min(self.threads, len(x) // 4096 or 1))
        bounds = np.linspace(0, len(x), workers + 1).astype(np.int64)
        parts = [(int(bounds[i]), int(bounds[i + 1])) for i in range(workers) if bounds[i + 1] > bounds[i]]
        if len(parts) == 1:
            self._accumulate(x, totals, range(count))
        else:
            with ThreadPoolExecutor(len(parts)) as pool:
                list(pool.map(lambda p: self._accumulate(x[p[0]:p[1]], totals[p[0]:p[1]], range(count)), parts))
        return totals / count

    # ------------------------------------------------------------------ torch-style interface

    def forward(self, x):
        import torch

        values = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
        return {"combined_probs": torch.from_numpy(self.predict_proba(values).astype(np.float32))}

    def __call__(self, x):
        return self.forward(x)

    def eval(self):
        return self

    def to(self, _device):
        return self

    def parameters(self):
        return iter(())
