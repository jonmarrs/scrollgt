# Contributing to ScrollGT

The most useful contribution is **an external score on a held-out target** — a row from a
model that ScrollGT's authors did not train. That is the whole point of the benchmark.

## Submit a leaderboard row

1. Produce a probability map over **exactly** the target region. Open the target's
   `meta.json` for the SOTA S3 zarr path, pyramid level, and `y0/x0/size` (e.g.
   `data/scroll1_20231210121321/meta.json`). Save your prediction as an 8-bit PNG
   (interpreted as `prob = pixel/255`) or a `.npy` float array in `[0, 1]`, matching the
   ground-truth tile's height and width.

2. Score it:
   ```bash
   scrollgt score my_prediction.png data/scroll1_20231210121321 --json-out card.json
   ```

3. Open an issue or PR titled `leaderboard: <model name> on <target>` containing:
   - the `card.json` scorecard,
   - one sentence on the model,
   - **an explicit statement of exposure**: did the model see this segment (or its 2023
     labels) in training? Held-out rows are the ones that matter.

We add verified rows to `baselines/BASELINES.md`. Compare with its current model rows
and the target's computed floors, and disclose exposure before interpreting a difference
as generalization. Existing clean held-out students already score ROC-AUC 0.731–0.746;
0.60 is not a new-performance threshold.

## Submit a row on the column target (`pherc1667_merged_columns`)

The PHerc-1667 target has **no pixel ground truth** — scoring measures *consistency with
the published reading* at column granularity, never letter accuracy. The flow differs:

1. The bucket ships no surface volume for the merged segment, so render one first with the
   [full-3D-validated renderer](https://github.com/jonmarrs/vesuvius-autoresearch/blob/main/docs/SURFACE_RENDERER.md).
   `data/pherc1667_merged_columns/README.md` has copy-paste `--region` commands per column
   and the full-band protocol.
2. Predict a probability map at grid resolution over your rendered extent, then:
   ```bash
   scrollgt score-columns my_pred.npy data/pherc1667_merged_columns --origin <Y> <X>
   ```
   where `--origin` is your extent's grid top-left. Multi-column extents are required for a
   meaningful `col_gutter_auc` (a single column has no gutters); the full band (all 22
   columns, n=18v17) is the definitive protocol.
3. **Include your prediction map with the row.** Because the column layout is public, a
   high `col_gutter_auc` proves layout-consistency, not reading — the map is a required
   part of the evidence, and `line_period_peak_mean` is a supporting diagnostic only (a
   periodicity score alone can be an inference-banding artifact, as the legacy-detector
   baseline shows). State your PHerc-1667 exposure explicitly.

## Submit a row on a fiber connectivity target (`fibers_*`)

These targets score an **instance labelling**, not a probability map: which voxels belong to
which fiber. Everything needed ships in the repo, so no GPU, model download, or network access
is involved.

**Twenty-one cubes in two size classes: ten at 256³ and eleven at 512³.** Take the array shape
from the target's own `meta.json["shape"]` — never assume 256³, since `score-fibers` rejects a
mismatched shape with a `ValueError`, and eleven of the targets are 512³.

1. Produce `labels.npy` — an integer array of exactly `meta.json["shape"]`, `0` = background,
   one distinct id per predicted fiber instance:
   ```python
   import json, numpy as np
   shape = tuple(json.load(open(f"{target}/meta.json"))["shape"])   # 256³ or 512³
   labels = np.zeros(shape, np.int32)
   ```
   The reference fiber mask is in the target's `mask.npz` if you want to label that rather
   than segment your own. The floors', our tracer's and Loomline's rows are labellings of that same mask, so
   differences among them come from the labelling; villa's neural tracer labels its own centrelines.
2. Score it:
   ```bash
   scrollgt score-fibers labels.npy data/fibers_<cube> --json-out card.json
   ```
   Add `--recompute-floors` to verify the published floors from the shipped mask yourself
   rather than reading them from `meta.json`. Recomputing every floor takes longer than
   scoring one. With 0.9.1, connected-components reproduction on all eleven 512³ cubes
   completes under a 7 GiB address-space limit at 2.55–2.57 GiB peak RSS in the checked
   Linux environment. See [the measurements and commands](docs/FIBER_SCORER_MEMORY.md);
   those checks do not time or recompute all four floors.
3. **Report both ERL variants together, with the tolerance.** Raw ERL alone is gameable — a
   single instance covering the whole cube scores about three quarters of the oracle while its
   merge-penalized ERL is exactly 0.00 — so a row quoting one number without the other will be
   sent back. Splits and merges are reported separately and must never be summed. Since 0.7.0
   (scoring version 3) both ERLs divide by the ground-truth length. A figure published with
   0.6.0 or earlier is the `erl_covered` / `erl_merge_penalized_covered` field now, not `erl`.
4. **Never average ERL across size classes, and never compare a score to the other class's
   ceiling.** ERL is expected run length in voxels (`Σr²/L_gt`), a length statistic: a 512³ cube
   admits fibers up to twice as long per axis, so its ERL runs roughly double for purely
   geometric reasons — shipped oracles are 201–251 at 256³ and 389–562 at 512³. Every
   scorecard prints its own class and that class's oracle for this reason, and
   `aggregate_fiber_scores` raises on a mixed-class input rather than returning a misleading
   mean. Report the two classes as separate tables, and held-out cubes apart from in-sample ones
   (`aggregate_fiber_scores` refuses to mix those too).
5. **Score at least all ten 256³ cubes** (eight in sample, two held out), and say which you ran.
   The eleven 512³ cubes are optional, since they cost substantially more, but take all of a split
   or none of it. A row covering only some of the 256³ class is not a submission: a leaderboard assembled from whichever cubes went well says nothing
   about a tracer, which is the whole reason this family stopped being one cube. The
   cross-scroll split is **all six `s5_*` cubes** — three at each size class — not one cube;
   the five `s1_*` cubes are the `primary` split. The ten `held_out` cubes (eight `s3_*`, two
   `s5_*`) are the ones the reference mask never trained on. If your own model trained on villa's
   Dataset004, they are in-sample for you; say so. None of the splits is withheld data: the ground
   truth is a public villa dataset and cannot be hidden. Beating connected components on **both**
   metrics is the bar; neither our own tracer nor villa's neural tracer clears it, and neither does Loomline (see
   `baselines/BASELINES.md`).

## Add a target

New registered-GT targets are welcome but must clear **two independent bars**, and both are
binding — a target that clears one and fails the other does not ship.

1. **Orientation.** An **independent, teacher-free** validation of the label's 2D
   orientation (teacher-enrichment is not enough where the released prediction is weak).
   See the orientation-validation methods in the source repo
   ([vesuvius-autoresearch](https://github.com/jonmarrs/vesuvius-autoresearch),
   `reports/detector/orientation_probe_2026-07-11.md`). A gate-passing
   residual/periodicity is necessary but not sufficient; a flat orientation profile means
   the target is withheld.
2. **Placement.** Global placement error at or under the **48 px** gate (level-2 px,
   ~0.46 mm) is **necessary but not sufficient** — `20230702185753_y4000_x2500` clears the
   gate at 46.6 px and is still non-scoring, because local error within a single 64 px
   window reaches ~1.9 windows. So report placement per-target alongside per-768px-tile
   scatter: the field is non-rigid and the global figure is optimistic. This is the
   criterion that currently binds: `20231005123336_y4000_x2500` is withheld at 57.5 px
   (±1 px — the peak is broad) despite a decisively validated orientation, and both `20230702185753` regions are
   non-scoring on local error. On `20230702185753` the cause is measured — cross-scan
   disagreement between the 2023 and 2026 segmentations of that sheet, which re-running the
   registration does not fix. Expect to have to rule that out for a new target rather than
   assume a correctable offset.

See the withheld-target discussion in `baselines/BASELINES.md` for a worked example of each.

## Development

```bash
pip install -e ".[dev]"
pytest -q            # default suite
pytest -m heavy      # plus the ten opt-in 512³ floor reproductions
```

**The `heavy` marker.** `test_published_floors_reproduce_from_shipped_data` recomputes a
cube's connected-components floor from the shipped mask and checks it against the published
value — the regression that keeps the no-GPU reproduction guarantee real. The bounded-memory
scorer no longer needs the earlier multi-GB whole-volume temporaries; the full-corpus check
measures 2.55–2.57 GiB peak RSS for 512³ cubes, with minute-scale runtime per case.
To bound the default suite's runtime, it covers all ten 256³ targets **plus
one** 512³ target, so both size classes stay covered; the remaining ten 512³ parametrizations
are marked `heavy` and deselected by `addopts = ["-m", "not heavy"]` in `pyproject.toml`. Run
them before changing anything that touches fiber packaging or the ERL implementation. A test
asserts that the default run still includes a 512³ target, so the coverage cannot quietly
collapse to one class.

CI runs the default suite on Python 3.10–3.14 plus a CLI smoke on every push (see
`.github/workflows/ci.yml`); the remaining ten 512³ reproductions are opt-in to keep the
five-version matrix's runtime bounded. Keep `src/scrollgt/metrics.py` byte-identical to the source
repo's `detector/metrics.py` — the metric contract is the product, and the two must not
drift.
