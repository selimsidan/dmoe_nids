"""B4 timing pilot: fix the bootstrap rows per tree by a compute rule, before any accuracy is seen.

Run once, on the machine type that will train B4 (a High-RAM runtime). For
each candidate in ``random_forest.pilot.candidates`` (smallest first) it grows
one batch of trees in parallel on all training rows, measures time and memory,
and projects one seed run (growing ``trees`` trees and predicting the
validation and test rows). It stops at the first candidate that does not fit
the rule (``max_hours_per_seed``, ``ram_fraction``) and recommends the largest
one that does. Labels of validation and test rows are never read and no tree
is kept. The result is written to ``OUTPUT_ROOT/runs/B4/pilot.json``; copy the
recommended value into ``rows_per_tree`` of
``configs/baselines/B4_pooled_random_forest.yaml``.

Example: python scripts/forest_pilot.py
"""
from __future__ import annotations

import argparse
import json
import os

from _common import add_root_arguments, apply_roots

from dmoe.training.campaign import load_campaign, resolve_unit_config
from dmoe.training.config import CAMPAIGN_CONFIG, TREE_ARCHITECTURES
from dmoe.training.out_of_core_data import prepare_out_of_core_data
from dmoe.training.random_forest_baseline import PILOT_FILE, condition_dir, run_pilot


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--campaign", default=CAMPAIGN_CONFIG)
    parser.add_argument("--condition", default="B4")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    add_root_arguments(parser)
    args = parser.parse_args(argv)
    roots = apply_roots(args)
    output = roots["output"].path
    campaign = load_campaign(args.campaign)
    config = resolve_unit_config(campaign, args.condition, 0, output_root=output, overrides=args.overrides)
    if config["architecture"] not in TREE_ARCHITECTURES:
        raise SystemExit(f"{args.condition} is not a random-forest condition")
    out_path = os.path.join(condition_dir(args.condition, output), PILOT_FILE)
    record = run_pilot(config, prepare_out_of_core_data(config), out_path)
    print(json.dumps({k: v for k, v in record.items() if k != "candidates"}, indent=2, default=str))
    recommended = record["recommended_rows_per_tree"]
    if recommended is None:
        print("[pilot] no candidate fits the rule; see the candidates in", out_path)
    else:
        print(f"[pilot] recommended rows_per_tree: {recommended} "
              f"(write it into configs/baselines/B4_pooled_random_forest.yaml); details in {out_path}")


if __name__ == "__main__":
    main()
