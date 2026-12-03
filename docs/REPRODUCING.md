# Reproducing the experiments

## The campaign

`configs/campaign.yaml` defines the whole experiment: nine conditions, five
seeds, the split policy and which stages each condition reuses.

| Condition | Trains | Reuses from M (same seed) | Hardware |
|---|---|---|---|
| M | Stage A, B, C | | GPU |
| B1 generic MoE | Stage B, C | Stage A | GPU |
| B2 capacity-matched pooled MLP | Stage B, C (head only) | Stage A | GPU |
| B3 hard-routing two-stage baseline | Stage C (router only) | Stage A, Stage B | GPU |
| B4 pooled Random Forest | its tuning (once), then 100 trees | nothing | CPU, High-RAM (about 40 GiB) |
| B5 size-matched Random Forest | its tuning (once; seed 0 is a tuning candidate), then the chosen forest | nothing | CPU, High-RAM (about 40 GiB) |
| A1 no gating (uniform average) | nothing (Stage C is assembled, not trained) | Stage A, Stage B | GPU or CPU |
| A2 static class mixture | Stage C (the 4 x 22 reliability matrix R only) | Stage A, Stage B | GPU |
| A3 private encoders | Stage B, C | Stage A (copied into every encoder) | GPU |

One *unit* is one (condition, seed). Units run seed by seed
and, within a seed, in the order above, so M of a seed always exists before
the conditions that reuse it (B4 and B5 reuse nothing; their place in the order does
not matter). Sharing M's Stage A gives B1, B2, B3, A1, A2 and
A3 the same encoder starting point as M, so differences come from what each
condition changes; A1 and A2 also share M's experts, so they differ from M only
in how the experts are combined.

```bash
python scripts/run_campaign.py                              # plan: what is done, what is pending
python scripts/run_campaign.py --execute                    # train everything pending
python scripts/run_campaign.py --only M --seeds 3 4 --execute
python scripts/run_campaign.py --only B1 B2 B3 --execute --runs-per-session 1
```

Without `--execute` nothing is trained. A unit whose parent is missing is
reported by name (for example `needs M seed 3 Stage B: run that first`).

## B4 (random forest)

B4 runs on the CPU and keeps all 46.9M training rows in memory, so it needs a
High-RAM runtime (about 40 GiB; a Colab High-RAM runtime, with or without a
GPU, is enough). On a smaller runtime notebook 01 leaves B4 out of the session
and says so; run it later with `CONDITIONS = ['B4']`.

1. **Once: the timing pilot** (`python scripts/forest_pilot.py`, on the
   machine type that will train B4). It fixes the bootstrap rows per tree by
   the compute rule in METHOD.md and writes `runs/B4/pilot.json`. The paper's
   value (`rows_per_tree: all`) is already in
   `configs/baselines/B4_pooled_random_forest.yaml`, so reproducing the paper
   does not need the pilot; with `rows_per_tree: null`, B4 refuses to train
   and names the pilot. With all rows, one seed takes about 2.6 h on an
   8-core, 51 GiB runtime, plus about 2.5 GiB of forest on disk (twice:
   checkpoint and bundle).
2. **The first B4 unit tunes** `max_features` (two 30-tree forests of seed 0,
   validation macro-F1, `runs/B4/tuning/`), then trains its seed. Later units
   reuse the choice.
3. **Every unit grows 100 trees**, saving each one as it finishes
   (`checkpoints/forest_trees/`); a rerun after a disconnect continues from
   the saved trees and gives the identical forest. When all trees exist they
   are assembled into `checkpoints/stage_C/forest.npz` and the per-tree files
   are removed.

## B5 (size-matched random forest)

B5 needs the same High-RAM runtime as B4 and is left out of smaller runtimes
the same way (`CONDITIONS = ['B5']` later). It has no pilot: it uses B4's
`rows_per_tree`. The first B5 unit grows the 14 candidate forests of seed 0
(7 leaf limits x 2 `max_features`, each filling M's 22,420-number budget;
230 small trees per `max_features`), chooses one on validation macro-F1
(`runs/B5/tuning/`), and its seed 0 is the chosen candidate. Each later seed
grows the chosen forest (at most 118 small trees). Trees are saved as they
finish, so a disconnect resumes as for B4.

Trees grow in parallel, one per CPU core (fewer if memory is short); the
number of workers changes only the speed, never a result
(`DMOE_FOREST_WORKERS` sets it).

## Seeds

* The default list is `seeds: [0, 1, 2, 3, 4]` in `configs/campaign.yaml`.
* Any list works on the command line or in the notebooks (`--seeds 3 4`,
  `SEEDS = [5, 6]`). Adding seeds later trains only the new ones.
* A unit counts as complete when `runs/<condition>/seed<k>/manifest.json`
  says so and its recorded config hash equals the current one. Changing any
  setting that affects results makes the affected units pending again; paths
  and logging settings do not.
* A run folder whose stage checkpoints come from a different configuration
  (for example a folder left from an earlier experiment under the same
  condition ID) is never reused: the run contract check stops with an error
  naming the folder, which must then be moved away.
* Aggregation uses whatever seeds are complete, prints n per condition, warns
  when conditions have different seed sets, and pairs conditions only on the
  seeds both have.
* Aggregation, `scripts/sync_results.py` and `scripts/publish_hub.py` read
  only the conditions listed in `configs/campaign.yaml` by default. Run
  folders of conditions no longer in the campaign may stay in `OUTPUT_ROOT`;
  they are ignored, not deleted.

## The fixed split

All conditions and seeds use one train/validation/test split
(`split: {mode: fixed, split_seed: 0}`): within each dataset, each class is
divided 70/15/15 (classes with fewer than 3 rows go to train). The training
seed therefore changes only weight initialization, batch order and dropout,
and every comparison is made on identical test rows. The seed-to-seed
standard deviation measures training variability, not split variability.

`mode: per_seed` (split seed equal to training seed) is available in
`campaign.yaml` for a split-variability study.

The split is built once (two streaming passes over each CSV) and cached under
`OUTPUT_ROOT/cache/splits/`. Its signature covers the CSV contents (SHA-256),
the label mapping, the features, the fractions and the split seed, so
identical files produce identical splits on any machine. Each session copies
the cache to fast local disk (`SCRATCH_ROOT`). One scaler is fitted on the
pooled training rows only (enforced by an assertion) and reused by every run.

Runs trained on different splits are never mixed: aggregation and full
re-evaluation refuse them.

## Determinism

Every run seeds Python, NumPy and PyTorch, uses deterministic cuDNN and
`torch.use_deterministic_algorithms(True)`, and draws batch orders from NumPy
generators seeded per stage and epoch.

**Guarantee:** the same code, data, seeds, library versions and GPU model give
identical weights and metrics. A different GPU model, CUDA or cuDNN version can
change the last decimals because floating-point reductions may run in a
different order. The GPU, CUDA, cuDNN and library versions are recorded in
every run manifest and bundle. Evaluation, aggregation (bootstrap seed
`aggregation_seed: 0`) and prediction need no seed.

## Selection rules

* Stage C keeps the epoch with the best **validation** macro-F1 (patience 5).
* The recommended seed of each condition is the one with the best validation
  macro-F1 (ties go to the lower seed). Only M's is advertised.
* The test split is never used for any choice.

## Colab

`01_reproduce_all` trains every condition for the chosen seeds and then builds
the cross-seed summary and paper tables (`02_evaluate` with `MODE = "tables"`
does the latter on its own).

* Every neural condition runs on a T4 GPU runtime; B4 and B5 need a
  High-RAM runtime (see above). `CONDITIONS` selects any subset,
  so separate sessions can train different conditions at the same time; they
  write to different folders (start M first: the others reuse its stages).
* Edit only the SETTINGS cell. `RUNS_PER_SESSION = 1` trains one unit per
  execution; `None` trains until done or disconnected. Rerunning the notebook
  resumes where it stopped (completed units are skipped, an interrupted unit
  resumes from its last finished epoch).
* Output streams in the notebook and into `runs/<condition>/seed<k>/log.txt`.

**Colab secrets** (key icon in the left sidebar), all optional:

| Secret | Used for |
|---|---|
| `NIDS_DATA_DIR` | data folder, if not `MyDrive/NIDS_datasets` |
| `NIDS_OUTPUT_DIR` | output folder, if not `MyDrive/NIDS_outputs` |
| `GITHUB_TOKEN` | only to clone a private fork |
| `HF_TOKEN` | only to publish bundles to the Hugging Face Hub |

## Compute

TODO: wall time per unit for each condition on the hardware used for the
paper, and the total for 9 conditions x 5 seeds. `eval/Resource_Accounting.csv`
of each run records training and inference time.

## After training

```bash
python scripts/aggregate.py              # OUTPUT_ROOT/summary/
python scripts/make_paper_tables.py      # OUTPUT_ROOT/paper/
python scripts/bias_tuning.py            # supplementary: per-class offsets tuned on validation
python scripts/sync_results.py           # copy small result files into results/ and paper/
python scripts/publish_hub.py            # dry run of the Hugging Face upload (needs hub.repo_id)
```
