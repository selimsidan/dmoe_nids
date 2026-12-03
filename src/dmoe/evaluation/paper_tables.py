"""Paper exhibits generated from ``OUTPUT_ROOT/summary`` into ``OUTPUT_ROOT/paper``.

Every number comes from the aggregated result files; nothing is typed by
hand. Cells read ``mean \\pm SD``; the number of seeds is printed in each
table (per cell when conditions differ). Only the best mean macro-F1 of each
column is bolded; weighted-F1 is never bolded.

Files (each table as ``.tex`` and ``.csv``, each figure as ``.pdf`` and ``.png``):

* ``Table_Main``: M against the baselines B1 to B5, overall and per-dataset macro-F1, parameters.
  B4 and B5 (random forests) have no weights: their Params cells count the
  numbers their trees store and are marked with an asterisk explained in the caption.
* ``Table_Ablations``: M against A1 to A3 with the paired difference from M.
* ``Table_Per_Dataset``: every condition and dataset: macro-F1, balanced accuracy, MCC, weighted-F1.
* ``Table_Per_Class``: per-class F1 of M and the baselines.
* ``Table_Ablation_Per_Class``: per-class F1 of A1, A2 and M, and the paired
  per-class F1 and precision differences of the steps A1 -> A2 and A2 -> M;
  classes found in one dataset are listed first.
* ``Table_Ablation_Foreign_FP``: per class, the test rows of datasets that do
  not contain the class predicted as that class, for A1, A2 and M.
* ``Figure_Static_Weights_A2``: A2's fixed expert weight per class,
  softmax over experts of R, averaged over seeds.
* ``Figure_Routing_<condition>``: mean gate weight by origin dataset, averaged over seeds.
* ``Figure_Confusion_<condition>``: test confusion matrix summed over seeds.

Only the conditions in ``ALL_CONDITIONS`` are read; summary rows, run folders
and confusion matrices of any other condition are ignored.
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pandas as pd

from .. import paths
from .figures import heatmap_figure, save_figure

MAIN_CONDITIONS = ["M", "B1", "B2", "B3", "B4", "B5"]
ABLATION_CONDITIONS = ["M", "A1", "A2", "A3"]
ALL_CONDITIONS = ["M", "B1", "B2", "B3", "B4", "B5", "A1", "A2", "A3"]
STORED_NUMBERS_NOTE = ("*Random forests have no weights; their size counts the numbers their trees store "
                       "(2 per split node, one per class per leaf).")


def _read(summary_dir: str, name: str) -> pd.DataFrame:
    path = os.path.join(summary_dir, f"{name}.csv")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} is missing; run scripts/aggregate.py first")
    return pd.read_csv(path)


def _read_optional(summary_dir: str, name: str) -> pd.DataFrame | None:
    path = os.path.join(summary_dir, f"{name}.csv")
    return pd.read_csv(path) if os.path.isfile(path) else None


def _cell(mean: float, sd: float, digits: int = 4) -> str:
    if not np.isfinite(mean):
        return "--"
    if not np.isfinite(sd):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} $\\pm$ {sd:.{digits}f}"


def _bold(text: str) -> str:
    return f"\\textbf{{{text}}}"


def _latex_escape(text: str) -> str:
    return str(text).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def latex_table(frame: pd.DataFrame, caption: str, label: str, bold: set[tuple[int, str]] | None = None) -> str:
    """A booktabs tabular; ``bold`` holds (row position, column) pairs to bold."""
    bold = bold or set()
    columns = list(frame.columns)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\linewidth}{!}{%",
        f"\\begin{{tabular}}{{l{'c' * (len(columns) - 1)}}}",
        "\\toprule",
        " & ".join(_latex_escape(c) for c in columns) + " \\\\",
        "\\midrule",
    ]
    for position, (_, row) in enumerate(frame.iterrows()):
        cells = []
        for column in columns:
            value = row[column]
            text = value if isinstance(value, str) and "$" in value else _latex_escape(value)
            cells.append(_bold(text) if (position, column) in bold else text)
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]
    return "\n".join(lines)


def _write_table(frame: pd.DataFrame, numeric: pd.DataFrame, out_dir: str, stem: str, caption: str,
                 bold: set[tuple[int, str]]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    numeric.to_csv(os.path.join(out_dir, f"{stem}.csv"), index=False)
    with open(os.path.join(out_dir, f"{stem}.tex"), "w") as handle:
        handle.write(latex_table(frame, caption, f"tab:{stem.lower()}", bold))


def _best_rows(values: list[float]) -> set[int]:
    finite = [v for v in values if np.isfinite(v)]
    if not finite:
        return set()
    best = max(finite)
    return {i for i, v in enumerate(values) if np.isfinite(v) and np.isclose(v, best, rtol=0, atol=1e-12)}


def _n_note(ns: set[int]) -> str:
    return f"n = {ns.pop()} seeds" if len(ns) == 1 else "n differs between conditions; see the n column"


class Summary:
    def __init__(self, summary_dir: str):
        self.dir = summary_dir
        self.overall = _read(summary_dir, "Summary_Overall")
        self.per_dataset = _read(summary_dir, "Summary_Per_Dataset")
        self.per_class = _read(summary_dir, "Summary_Per_Class")
        self.paired = _read(summary_dir, "Paired_vs_M")
        # Present only when at least one step of the ablation decomposition is complete.
        self.ablation_per_class = _read_optional(summary_dir, "Ablation_Per_Class")
        self.ablation_paired = _read_optional(summary_dir, "Ablation_Per_Class_Paired")
        with open(os.path.join(summary_dir, "Summary_Info.json")) as handle:
            self.info = json.load(handle)
        self.display = self.info.get("display_names", {})

    def stat(self, condition: str, metric: str, origin: str | None = None) -> tuple[float, float, int]:
        frame = self.overall if origin is None else self.per_dataset[self.per_dataset["origin"] == origin]
        row = frame[(frame["condition"] == condition) & (frame["metric"] == metric)]
        if row.empty:
            return float("nan"), float("nan"), 0
        row = row.iloc[0]
        return float(row["mean"]), float(row["sd"]), int(row["n"])

    def params(self, condition: str):
        row = self.overall[self.overall["condition"] == condition]
        return int(row["total_parameters"].iloc[0]) if not row.empty and pd.notna(row["total_parameters"].iloc[0]) else None

    def counts_stored_numbers(self, condition: str) -> bool:
        row = self.overall[self.overall["condition"] == condition]
        if row.empty or "parameter_convention" not in row:
            return False
        value = row["parameter_convention"].iloc[0]
        return isinstance(value, str) and value.startswith("forest_stored_numbers")

    def params_cell(self, condition: str) -> str:
        params = self.params(condition)
        if not params:
            return "--"
        return f"{params:,}*" if self.counts_stored_numbers(condition) else f"{params:,}"

    def datasets(self) -> list[str]:
        return list(dict.fromkeys(self.per_dataset["origin"]))

    def available(self, conditions: list[str]) -> list[str]:
        present = set(self.overall["condition"])
        return [c for c in conditions if c in present]


def _dataset_label(name: str, display: dict[str, str]) -> str:
    return display.get(name, name)


def main_table(summary: Summary, out_dir: str, conditions: list[str], stem: str, caption: str,
               dataset_display: dict[str, str]) -> None:
    conditions = summary.available(conditions)
    if not conditions:
        return
    datasets = summary.datasets()
    columns = ["Condition", "Params", "n", "Macro-F1", *[_dataset_label(d, dataset_display) for d in datasets]]
    rows, numeric, ns = [], [], set()
    means: dict[str, list[float]] = {c: [] for c in columns[3:]}
    for condition in conditions:
        mean, sd, n = summary.stat(condition, "macro_f1")
        ns.add(n)
        row = {"Condition": summary.display.get(condition, condition), "Params": summary.params_cell(condition),
               "n": str(n), "Macro-F1": _cell(mean, sd)}
        num = {"condition": condition, "params": summary.params(condition), "n": n, "macro_f1_mean": mean, "macro_f1_sd": sd}
        means["Macro-F1"].append(mean)
        for dataset, label in zip(datasets, columns[4:]):
            m, s, _ = summary.stat(condition, "macro_f1", dataset)
            row[label] = _cell(m, s)
            num[f"{dataset}__macro_f1_mean"], num[f"{dataset}__macro_f1_sd"] = m, s
            means[label].append(m)
        rows.append(row)
        numeric.append(num)
    bold = {(i, column) for column, values in means.items() for i in _best_rows(values)}
    caption = f"{caption} Test macro-F1, mean $\\pm$ SD over seeds ({_n_note(ns)}); best per column in bold."
    if any(summary.counts_stored_numbers(c) for c in conditions):
        caption = f"{caption} {STORED_NUMBERS_NOTE}"
    _write_table(pd.DataFrame(rows, columns=columns), pd.DataFrame(numeric), out_dir, stem, caption, bold)


def ablation_table(summary: Summary, out_dir: str) -> None:
    conditions = summary.available(ABLATION_CONDITIONS)
    if not conditions:
        return
    rows, numeric, ns, means = [], [], set(), []
    for condition in conditions:
        mean, sd, n = summary.stat(condition, "macro_f1")
        ns.add(n)
        means.append(mean)
        paired = summary.paired[(summary.paired["condition"] == condition) & (summary.paired["origin"] == "ALL")
                                & (summary.paired["metric"] == "macro_f1")]
        if condition == "M" or paired.empty:
            diff_text, favoring, n_common = "--", "--", None
            diff_mean = diff_sd = float("nan")
        else:
            p = paired.iloc[0]
            diff_mean, diff_sd, n_common = float(p["difference_mean"]), float(p["difference_sd"]), int(p["n_common_seeds"])
            diff_text = _cell(diff_mean, diff_sd)
            favoring = f"{int(p['seeds_favoring_reference'])}/{n_common}"
        params = summary.params(condition)
        rows.append({"Condition": summary.display.get(condition, condition), "Params": summary.params_cell(condition),
                     "n": str(n), "Macro-F1": _cell(mean, sd), "M minus condition": diff_text, "Seeds favouring M": favoring})
        numeric.append({"condition": condition, "params": params, "n": n, "macro_f1_mean": mean, "macro_f1_sd": sd,
                        "difference_vs_m_mean": diff_mean, "difference_vs_m_sd": diff_sd, "n_common_seeds": n_common})
    bold = {(i, "Macro-F1") for i in _best_rows(means)}
    caption = (f"Ablations. Test macro-F1, mean $\\pm$ SD over seeds ({_n_note(ns)}); the difference uses the seeds "
               "both conditions completed. A1, A2 and A3 are not capacity matched (see Params).")
    _write_table(pd.DataFrame(rows), pd.DataFrame(numeric), out_dir, "Table_Ablations", caption, bold)


def per_dataset_table(summary: Summary, out_dir: str, dataset_display: dict[str, str]) -> None:
    conditions = summary.available(ALL_CONDITIONS)
    metrics = [("macro_f1", "Macro-F1"), ("balanced_accuracy", "Bal. acc."), ("matthews_corrcoef", "MCC"),
               ("weighted_f1", "Weighted-F1 (ref.)")]
    rows, numeric, bold = [], [], set()
    for dataset in summary.datasets():
        block_start = len(rows)
        macro = []
        for condition in conditions:
            row = {"Dataset": _dataset_label(dataset, dataset_display), "Condition": summary.display.get(condition, condition)}
            num = {"dataset": dataset, "condition": condition}
            for metric, label in metrics:
                m, s, n = summary.stat(condition, metric, dataset)
                row[label] = _cell(m, s)
                num[f"{metric}_mean"], num[f"{metric}_sd"], num["n"] = m, s, n
                if metric == "macro_f1":
                    macro.append(m)
            rows.append(row)
            numeric.append(num)
        bold |= {(block_start + i, "Macro-F1") for i in _best_rows(macro)}
    caption = "Per-dataset test results, mean $\\pm$ SD over seeds. Best macro-F1 per dataset in bold; weighted-F1 is reference only."
    _write_table(pd.DataFrame(rows), pd.DataFrame(numeric), out_dir, "Table_Per_Dataset", caption, bold)


def per_class_table(summary: Summary, out_dir: str) -> None:
    conditions = summary.available(MAIN_CONDITIONS)
    frame = summary.per_class[summary.per_class["metric"] == "f1"]
    classes = list(dict.fromkeys(frame["class"]))
    rows, numeric, bold = [], [], set()
    for position, class_name in enumerate(classes):
        row, num, values = {"Class": class_name}, {"class": class_name}, []
        for condition in conditions:
            match = frame[(frame["class"] == class_name) & (frame["condition"] == condition)]
            m, s = (float(match["mean"].iloc[0]), float(match["sd"].iloc[0])) if not match.empty else (float("nan"), float("nan"))
            label = summary.display.get(condition, condition)
            row[label] = _cell(m, s, 3)
            num[f"{condition}_f1_mean"], num[f"{condition}_f1_sd"] = m, s
            values.append(m)
        bold |= {(position, summary.display.get(conditions[i], conditions[i])) for i in _best_rows(values)}
        rows.append(row)
        numeric.append(num)
    caption = "Per-class test F1 (all datasets pooled), mean $\\pm$ SD over seeds; best per class in bold."
    _write_table(pd.DataFrame(rows), pd.DataFrame(numeric), out_dir, "Table_Per_Class", caption, bold)


ABLATION_STEP_CONDITIONS = ["A1", "A2", "M"]
ABLATION_STEPS = [("A2", "A1"), ("M", "A2")]


def _short_dataset(name: str, dataset_display: dict[str, str]) -> str:
    label = _dataset_label(name, dataset_display)
    return label.removeprefix("NF-").removesuffix("-v3")


def _ablation_class_order(frame: pd.DataFrame) -> list[tuple[str, str, int]]:
    """(class, origin_datasets, dataset_count): one-dataset classes first (by dataset), then shared ones."""
    classes = frame.drop_duplicates("class")[["class", "origin_datasets", "dataset_count"]]
    classes = classes.assign(origin_datasets=classes["origin_datasets"].fillna("").astype(str))
    single = classes[classes["dataset_count"] <= 1].sort_values(["origin_datasets", "class"])
    shared = classes[classes["dataset_count"] > 1].sort_values(["dataset_count", "class"], ascending=[False, True])
    return [tuple(row) for row in pd.concat([single, shared])[["class", "origin_datasets", "dataset_count"]].to_numpy()]


def _datasets_cell(origin_datasets: str, dataset_display: dict[str, str]) -> str:
    names = [n for n in origin_datasets.split("|") if n]
    return ", ".join(_short_dataset(n, dataset_display) for n in names) or "--"


def _stat_lookup(frame: pd.DataFrame, condition: str, class_name: str, metric: str) -> tuple[float, float]:
    match = frame[(frame["condition"] == condition) & (frame["class"] == class_name) & (frame["metric"] == metric)]
    if match.empty:
        return float("nan"), float("nan")
    return float(match["mean"].iloc[0]), float(match["sd"].iloc[0])


def _difference_lookup(frame: pd.DataFrame, reference: str, condition: str, class_name: str,
                       metric: str) -> tuple[float, float, int | None, int | None]:
    match = frame[(frame["reference"] == reference) & (frame["condition"] == condition)
                  & (frame["class"] == class_name) & (frame["metric"] == metric)]
    if match.empty:
        return float("nan"), float("nan"), None, None
    row = match.iloc[0]
    return (float(row["difference_mean"]), float(row["difference_sd"]),
            int(row["seeds_favoring_reference"]), int(row["n_common_seeds"]))


def ablation_per_class_tables(summary: Summary, out_dir: str, dataset_display: dict[str, str]) -> None:
    """Per-class view of A1 -> A2 -> M: where the learned class blend and the per-row gate gain or lose."""
    stats, paired = summary.ablation_per_class, summary.ablation_paired
    if stats is None or paired is None or stats.empty:
        return
    conditions = [c for c in ABLATION_STEP_CONDITIONS if c in set(stats["condition"])]
    steps = [(a, b) for a, b in ABLATION_STEPS if a in conditions and b in conditions]
    order = _ablation_class_order(stats)
    datasets_total = max(int(stats["dataset_count"].max()), 1)

    rows, numeric, bold = [], [], set()
    for position, (class_name, origins, count) in enumerate(order):
        row = {"Class": class_name, "Datasets": _datasets_cell(origins, dataset_display)}
        num = {"class": class_name, "origin_datasets": origins, "dataset_count": int(count)}
        f1_values = []
        for condition in conditions:
            m, s = _stat_lookup(stats, condition, class_name, "f1")
            row[f"F1 {condition}"] = _cell(m, s, 3)
            num[f"{condition}_f1_mean"], num[f"{condition}_f1_sd"] = m, s
            f1_values.append(m)
        bold |= {(position, f"F1 {conditions[i]}") for i in _best_rows(f1_values)}
        for metric, label in (("f1", "F1"), ("precision", "Prec.")):
            for reference, condition in steps:
                m, s, favoring, n = _difference_lookup(paired, reference, condition, class_name, metric)
                row[f"{label} {reference}$-${condition}"] = _cell(m, s, 3)
                key = f"{metric}_{reference}_minus_{condition}"
                num[f"{key}_mean"], num[f"{key}_sd"] = m, s
                num[f"{key}_seeds_favoring_{reference}"], num[f"{key}_n_common_seeds"] = favoring, n
        rows.append(row)
        numeric.append(num)
    caption = ("Per-class test F1 (all datasets pooled) of the uniform average (A1), the static class mixture (A2) "
               "and M, mean $\\pm$ SD over seeds, with the paired per-class differences of each step on the seeds "
               "both conditions completed (A2$-$A1: the learned fixed expert blend per class; M$-$A2: the per-row "
               "gate). Classes found in only one dataset are listed first. Best F1 per class in bold.")
    _write_table(pd.DataFrame(rows), pd.DataFrame(numeric), out_dir, "Table_Ablation_Per_Class", caption, bold)

    rows, numeric = [], []
    for class_name, origins, count in order:
        if int(count) >= datasets_total:
            continue  # found in every dataset: no row can be a foreign false positive
        row = {"Class": class_name, "Datasets": _datasets_cell(origins, dataset_display)}
        num = {"class": class_name, "origin_datasets": origins, "dataset_count": int(count)}
        for condition in conditions:
            m, s = _stat_lookup(stats, condition, class_name, "foreign_false_positives")
            rate, _ = _stat_lookup(stats, condition, class_name, "foreign_false_positive_rate")
            row[condition] = _cell(m, s, 0)
            num[f"{condition}_foreign_fp_mean"], num[f"{condition}_foreign_fp_sd"] = m, s
            num[f"{condition}_foreign_fp_rate_mean"] = rate
        rows.append(row)
        numeric.append(num)
    caption = ("Foreign false positives per class: test rows of datasets that do not contain the class, predicted "
               "as that class (mean $\\pm$ SD over seeds). Classes found in every dataset are omitted.")
    _write_table(pd.DataFrame(rows), pd.DataFrame(numeric), out_dir, "Table_Ablation_Foreign_FP", caption, set())


def static_weights_figure(output_root: str, out_dir: str, dataset_display: dict[str, str]) -> None:
    """A2's fixed expert weight per class (softmax over experts of R), averaged over seeds."""
    from .aggregate import collect_runs

    frames = []
    for run in collect_runs(output_root, ["A2"]):
        path = os.path.join(run.run_dir, "eval", "test", "Class_Conditional_Reliability.csv")
        if os.path.isfile(path):
            frames.append(pd.read_csv(path))
    if not frames:
        return
    experts = list(dict.fromkeys(frames[0]["expert"]))
    classes = list(dict.fromkeys(frames[0]["class"]))
    stack = [f.pivot(index="expert", columns="class", values="reliability_only_expert_preference")
              .loc[experts, classes].to_numpy() for f in frames]
    mean = np.mean(stack, axis=0)
    fig = heatmap_figure(
        mean, [_short_dataset(e, dataset_display) for e in experts], classes,
        f"Static class mixture (A2): expert weight per class (n = {len(frames)} seeds)",
        xlabel="Class", ylabel="Expert", colorbar_label="expert weight", vmin=0.0, vmax=1.0,
    )
    save_figure(fig, out_dir, "Figure_Static_Weights_A2")


def routing_figures(output_root: str, out_dir: str, display: dict[str, str], dataset_display: dict[str, str]) -> None:
    from .aggregate import collect_runs

    runs = collect_runs(output_root, ALL_CONDITIONS)
    for condition in sorted({r.condition for r in runs}):
        frames = [
            pd.read_csv(os.path.join(r.run_dir, "eval", "test", "Gate_By_Dataset.csv"))
            for r in runs if r.condition == condition
            and os.path.isfile(os.path.join(r.run_dir, "eval", "test", "Gate_By_Dataset.csv"))
        ]
        if not frames:
            continue
        columns = [c for c in frames[0].columns if c.startswith("mean_gate__")]
        mean = sum(f[columns].to_numpy() for f in frames) / len(frames)
        experts = [c.replace("mean_gate__", "") for c in columns]
        fig = heatmap_figure(
            mean, [_dataset_label(o, dataset_display) for o in frames[0]["origin"]],
            [_dataset_label(e, dataset_display) for e in experts],
            f"{display.get(condition, condition)}: mean gate weight (n = {len(frames)} seeds)",
            xlabel="Expert", ylabel="Origin dataset", colorbar_label="mean gate weight", vmin=0.0, vmax=1.0,
        )
        save_figure(fig, out_dir, f"Figure_Routing_{condition}")


def confusion_figures(summary_dir: str, out_dir: str) -> None:
    base = os.path.join(summary_dir, "confusion")
    if not os.path.isdir(base):
        return
    for condition in sorted(set(os.listdir(base)) & set(ALL_CONDITIONS)):
        for extension in ("pdf", "png"):
            source = os.path.join(base, condition, f"Confusion_Matrix_{condition}_summed.{extension}")
            if os.path.isfile(source):
                shutil.copy2(source, os.path.join(out_dir, f"Figure_Confusion_{condition}.{extension}"))


def make_paper_tables(output_root: str | None = None, dataset_display: dict[str, str] | None = None) -> str:
    root = output_root or paths.output_root()
    summary_dir = paths.summary_dir(root)
    out_dir = paths.paper_dir(root)
    os.makedirs(out_dir, exist_ok=True)
    summary = Summary(summary_dir)
    if dataset_display is None:
        from ..training.config import BASE_CONFIG, load_yaml

        dataset_display = load_yaml(BASE_CONFIG).get("data", {}).get("display_names", {})
    main_table(summary, out_dir, MAIN_CONDITIONS, "Table_Main",
               "Dataset-expert MoE against the baselines.",
               dataset_display)
    ablation_table(summary, out_dir)
    per_dataset_table(summary, out_dir, dataset_display)
    per_class_table(summary, out_dir)
    ablation_per_class_tables(summary, out_dir, dataset_display)
    routing_figures(root, out_dir, summary.display, dataset_display)
    static_weights_figure(root, out_dir, dataset_display)
    confusion_figures(summary_dir, out_dir)
    return out_dir
