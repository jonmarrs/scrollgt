# ScrollGT

[![CI](https://github.com/jonmarrs/scrollgt/actions/workflows/ci.yml/badge.svg)](https://github.com/jonmarrs/scrollgt/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Human ground-truth evaluation for the open Vesuvius Challenge scroll data — registered ink
targets, column-level reading targets, and fiber connectivity targets, each with anti-gaming
floors and our own negative results published.**

> **v0.9.2: the compliance check follows the current prize rules, and the guidance is checked against the shipped
> data.** No score, target or published row changes.
> * **`scrollgt check`** ([#17](https://github.com/jonmarrs/scrollgt/pull/17)). The prize rules no longer discourage
>   windows over 0.5 mm. villa #1751 (2026-09-10) replaced that guidance with "Large windows are fine, but you must
>   demonstrate that the text is not hallucinated". The check now fails only on train/predict overlap. A window over
>   the old guidance gets a NOTE asking for that evidence. `window_compliant` keeps its result and is deprecated.
> * **Guidance checked against the data** ([#16](https://github.com/jonmarrs/scrollgt/pull/16),
>   [audit](docs/GUIDANCE_AUDIT_2026-10-27.md)).
>   * On `scroll1_20231210121321` the all-positive floor is ROC-AUC 0.500 and AP-lift 1.000. Its F1 of 0.311 comes
>     from the ink prevalence alone.
>   * The legacy detector's 0.518 / 1.009 is a near-constant model's measurement, and is now labelled so.
>   * Fiber target sizes are restated from a byte audit: 38.79 MB across the 21 targets.
>   * A fresh download of all 21 NML files matches every recorded SHA-256 and every shipped skeleton array.

> **v0.9.1 — fiber scoring within workstation memory.** The merged
> [memory fix](https://github.com/jonmarrs/scrollgt/pull/14) bounds distance-transform
> temporaries in z slabs. All 21 released connected-components rows reproduce
> exactly across all 315 published field values, under a 7 GiB address-space limit.
> Observed peak RSS is about 0.57 GiB for 256³ cubes and 2.55–2.57 GiB for 512³
> cubes in the checked Linux environment. Scoring version 3, target data and
> published rows are unchanged. [Commands, measurements and scope](docs/FIBER_SCORER_MEMORY.md).

> **v0.9.0 — the scan around each fiber cube: a tool that fetches it, and villa's neural tracer re-run with it as a
> new row. No existing row changes.**
> * **For entrants.** A tracer may now read the public scan past the cube's faces. `tools/context_ct.py` writes a
>   cube's CT padded by up to 128 voxels of the scan it was cut from, converted as the cube's own CT was. With
>   `--check`, it confirms that the core is the cube's own CT, voxel for voxel. Scoring is unchanged: on the cube
>   alone, against its ground truth.
> * **Why.** villa's neural tracer drops any seed whose 77-voxel CT window crosses the edge of the CT it is given
>   (0.8.3). Given the cube alone, that edge is the cube's face. On a scroll it is far away.
> * **A new row, `villa_neural_tracer_scan_context`, on all 21 cubes** (vesuvius-autoresearch findings 97 and 98,
>   both pre-registered). It is `villa_neural_tracer`'s tracer, checkpoint and settings, given 128 voxels of the scan
>   around each cube, with its box still the cube.
>   * Its coverage is 1.76–2.78 times the cube-only row on the 256³ cubes, and 1.19–1.35 times on the 512³ ones.
>   * On merge-penalized ERL it ranks first, ahead of our tracer and connected components, on 10 of the 21 cubes: the
>     eight Scroll-3 cubes and the two held-out Scroll-5 ones. The cube-only row ranks first on 8.
>   * It still trails our tracer on all 11 in-sample cubes, and connected components still leads it on raw ERL on
>     every cube.
> * **Every other row, and the reference mask, use the cube alone.** So do the cube-only `villa_neural_tracer` rows,
>   which stay as published.

> **v0.8.3 — villa's neural tracer on the 256³ cubes: given the cube's CT alone, it cannot seed near the faces; given
> the scan around the cube, its coverage about doubles. No row changes.**
> * **The rule.** It sets each seed's heading from a 77-voxel window of CT around the seed, and drops the seed if the
>   window crosses the edge of the CT it is given. Every entrant here is given the cube alone, so on all 21 cubes its
>   closest traced seed lay 38 voxels from a face (vesuvius-autoresearch finding 96, exploratory,
>   `reports/neural_tracer_boundary.md`). On a scroll, the edge of the CT is far away.
> * **The cost goes with cube size.** On the ten 256³ cubes it drops 0.54–0.70 of its seed dots, and its output is
>   0.28–0.78 of the ground-truth length. On the eleven 512³ cubes those are 0.26–0.36 and 0.83–1.43. Both separate by
>   size across scrolls, while our tracer's coverage does not. Ten of the 13 cubes on which it trails our tracer are
>   256³.
> * **Given the scan around each 256³ cube, it keeps its seeds** (vesuvius-autoresearch finding 97, pre-registered,
>   `reports/neural_tracer_ct_context.md`). The run gave it 128 voxels of real CT around each cube, with the box still
>   the cube and everything else as here.
>   * On the eight in-sample cubes it drops 0.002–0.010 of its seed dots.
>   * Its coverage rises 1.76–2.78× on all ten.
>   * At tolerance 4 it then leads our tracer on 8 of the 10. At tolerance 2 it leads on both held-out cubes and still
>     trails on the eight in-sample ones.
> * **No row changes.** The rows are its score under the protocol every entrant gets. Our tracer's rows and the
>   reference mask also come from the cube alone. Each 256³ cube's `floors_external_source` gives its own values,
>   with and without the scan around it.

> **v0.8.2 — five in-sample fiber cubes: the hand-traced centrelines sit about a voxel off the CT's fibers; and
> villa's neural tracer's in-sample deficit is a tolerance-2 result on the 512³ cubes.**
> * **The measurement.** vesuvius-autoresearch PR #157 (exploratory, `reports/neural_tracer_entrant.md`) measured where
>   the two thin fiber entrants' centrelines sit relative to the ground truth. On 5 of the 11 in-sample cubes, villa's
>   neural tracer and #1934's generator agree on a shift of 1.01–1.53 voxels in a consistent direction. The CT alone,
>   smoothed at sigma 1, puts the fibers' centres 0.51–0.93 voxels off the hand-traced centrelines in the same
>   direction. Moving the neural tracer by the generator's shift raises its share within 2 voxels by 0.06–0.09 on
>   these cubes. These five are where the offset is largest, by a cut chosen after seeing the values. The CT alone
>   puts the fibers' centres a smaller 0.18–0.48 voxels off on 7 of the 8 Scroll-3 cubes, so an offset of a fraction
>   of a voxel may be general.
> * **The tolerance check.** Its in-sample deficit is a tolerance-2 result on the 512³ cubes (0.8.2, finding 94): at
>   tolerance 4 it leads our tracer on all three in-sample 512³ cubes (median 49.50 against 43.69), and still trails
>   on all eight in-sample 256³ cubes and both held-out Scroll-5 cubes. Its Scroll-3 lead holds at tolerance 4 and
>   widens (a median 2.22 times our tracer, against 1.26). Finding 94 was pre-registered; the scores here stay at
>   tolerance 2, and the three cubes' `floors_external_source` say so.
> * **What it means for scores.** At this scorer's 2-voxel tolerance, a thin entrant that follows the CT loses part of
>   its credit on these cubes, while the thick, mask-built entrants hardly notice. It is part of the thin entrants'
>   in-sample gap, not all of it.
> * **No row or ground truth changes.** Each of the five cubes' `meta.json` gives its own shift under
>   `ground_truth.placement_note`. The measurement came after the fact and is not a correction.

> **v0.8.1 — villa's neural tracer: its Scroll-3 lead depends on the pitch it runs at. No row changes.**
> * **The check.** Its checkpoint trained on 8.64–9.6 µm CT, the cubes are 7.91 µm, and no flag changes the pitch its
>   network sees. vesuvius-autoresearch finding 92 (pre-registered, `reports/neural_tracer_pitch.md`) resampled each
>   cube to 9.6 µm, the pitch of its Scroll 1 source, traced it with the same settings and scored it here, in the
>   cube's own frame.
> * **Its Scroll-3 lead depends on running at the cubes' own 7.91 µm.** Resampled to its 9.6 µm training pitch, it
>   scores lower on all 21 cubes (merge-penalized ERL a median 0.63 of the published rows) and leads our tracer on
>   none of the 8 Scroll-3 cubes. Per cube the ratio is 0.44–0.94.
> * **The published rows stay.** They are the native run, the higher of the two on every cube. The note is in
>   [`baselines/BASELINES.md`](baselines/BASELINES.md) and in each target's `floors_external_source`. Pitch is not
>   the main cause of its in-sample deficit: at 9.6 µm it still trails our tracer on all 11 in-sample cubes.
> * **Why it falls is not established.** Its settings are in grid voxels, so at 9.6 µm each is 21% longer in physical
>   units; each cube's trace grid shrinks; and interpolation smooths the CT. Resampling is not a 9.6 µm scan.

> **v0.8.0 — a third fiber entrant: villa's own neural tracer.**
> * **The entrant.** villa's neural fiber tracer ([villa #2045](https://github.com/ScrollPrize/villa/pull/2045),
>   checkpoint `scrollprize/fiber_single_small`, every default), run on all 21 cubes and scored with this scorer
>   (vesuvius-autoresearch finding 91, pre-registered). Its rows are `villa_neural_tracer` in each `meta.json`,
>   beside our tracer's, with their provenance. It trained on Scroll 1 and four automated fiber volumes, and on no
>   Scroll 3 or Scroll 5.
> * **On Scroll 3, which none of the three entrants trained on, it ranks first on merge-penalized ERL** on all 8
>   cubes (median 25.30, against our tracer's 20.98 and connected components' 15.04), with less coverage (median
>   0.480, against 0.551 and 0.826). Connected components still leads on raw ERL on every cube.
> * **On the other 13 cubes it trails our tracer,** including those from Scroll 1, its own training scroll. Why is
>   untested. Tables and caveats are in [`baselines/BASELINES.md`](baselines/BASELINES.md).
> * **No scorer change:** every other row is as in 0.7.0. `tools/import_tracer_rows.py` now takes `--row`, keeps
>   the entrants already listed, and writes nothing if any target's labelling is missing.

> **v0.7.0 — fiber ERL now counts the fiber a labelling misses; one published claim reversed.**
> * **The flaw.** Up to 0.6.0, ERL and ERLpen divided the sum of squared run lengths by the *covered* length, so
>   fiber a labelling missed never entered the score, and deleting short fragments raised it. On
>   `s1_00497_01497_03997_256`, deleting our tracer's instances under 400 voxels moved its ERL 35.39 → 41.46 while
>   its coverage fell 0.62 → 0.38 (vesuvius-autoresearch finding 85).
> * **The fix: scoring version 3.** Both ERLs divide by the scored ground-truth length, so a missed point is a run
>   of length zero. Version 3 = version 2 × coverage, exactly. Every row and score card keeps the version-2 values as
>   `erl_covered` and `erl_merge_penalized_covered`, and the card prints them.
> * **Re-scored, not converted.** Floors were recomputed from the shipped mask and our tracer's rows from its saved
>   labellings. A target was rewritten only if every row's version-2 values reproduced its 0.6.0 row exactly; all
>   126 rows on the 21 targets did (`tools/migrate_fiber_rows_v3.py`).
> * **One claim reverses.** Held out, our tracer leads connected components on merge-penalized ERL on **9 of 10**
>   cubes, not 10: on `s3_03494_01494_00494_512` connected components leads, 25.93 against 20.70. In sample it is
>   still 4 of 11, but `s5_14997_01497_01497_256` is now a near-tie (19.94 against 19.88). On raw ERL connected
>   components still leads everywhere, now by 5.0–8.9× rather than 3.7–6.2×, because the tracer covers less fiber.
> * **What moved.** Oracles change by at most 0.01 (coverage 1.0). Connected components' ERL falls by its coverage
>   (×0.53–0.92), and our tracer's falls further (×0.26–0.68). Labelling everything once now scores 74% of the
>   oracle, not 81%.
> * **A score from ≤ 0.6.0 is not comparable** with these floors: read it against `erl_covered`, or re-score.
>   `score-fibers` refuses floors from another version. `tests/test_fiber_gaming.py` pins the fix: deleting
>   fragments raises `erl_covered` and lowers `erl`, on a synthetic labelling and on shipped data.

> **v0.6.0 — a held-out fiber split: ten cubes the reference mask never trained on.**
> * **New targets.** villa's `fiber-skeletons` Dataset004 holds ten annotated cubes absent from the releases
>   `fiber_hz_vt` trained on:
>   * eight from Scroll 3 (PHerc. 332) at 512³, a scroll the mask never saw;
>   * two new Scroll-5 cubes at 256³.
>
>   They ship as split `held_out`, each with oracle, floor and tracer rows. Every row equals the one published by
>   vesuvius-autoresearch finding 83 (pre-registered, `reports/fiber_heldout_split.md`), field for field.
>   `tools/add_fiber_target.py` refuses to write a target otherwise.
> * **On Scroll 3 the mask holds.** Connected components' coverage, which is the mask's recall, has a median of
>   0.826 there, against 0.822 on the in-sample 512³ cubes.
> * **On the two new Scroll-5 cubes it fails.** Coverage is 0.53 and 0.64, against 0.82–0.91 on the in-sample
>   Scroll-5 256³ cubes. It is neither a frame offset nor a threshold artifact: the best rigid shift gains under
>   0.002, and at P ≥ 0.1 coverage reaches only 0.76 and 0.69 (vesuvius-autoresearch finding 84). The cause is
>   unknown, and two cubes cannot separate the candidates.
> * **On merge-penalized ERL our tracer leads connected components on all ten held-out cubes.** Connected
>   components merges whatever the mask joins. On raw ERL, connected components still leads everywhere.
>   *Corrected in 0.7.0: nine of ten under scoring version 3 (see above).*
> * **Held out from the reference mask only.** An entrant whose own model trained on Dataset004 is in-sample on
>   these cubes, and should say so. `aggregate_fiber_scores` refuses to average held-out cards with in-sample
>   ones, and a held-out score card says the mask did not train on its cube.

> **v0.5.0 — three fiber targets moved to villa's current annotations, and a disclosure: the reference mask
> was trained on every fiber target.**
> * **Revised ground truth.** villa's `fiber-skeletons` Dataset004 (2025-07-28) revised three of the cubes
>   ScrollGT had shipped from Dataset001: `s1_00497_02497_02997` (v00 → v01), `s1_08997_02997_02497` (v00 → v01)
>   and `s5_14997_01497_01497` (v01 → v02). The revisions add 22–53% more fibers in the cube and 21–37% more
>   fiber length. (Corrected 2026-10-12 from "28–53%": `s5_14997_01497_01497` goes from 147 to 179 fibers, +22%.)
>   These targets now carry the current annotation. Their oracle, floor and tracer rows are recomputed; the CT,
>   and therefore the mask, is unchanged.
> * **No published ranking reverses.** Connected components' coverage on these cubes falls from 0.88–0.93 to
>   0.76–0.82: half to 70% of the added fiber lies outside the reference mask.
> * **Provenance.** Every target now records the NML it was built from (`ground_truth.nml`: release, file,
>   SHA-256), and score cards carry it as `ground_truth_nml`. For the other eight targets, re-parsing the current
>   release's file reproduces the shipped skeleton array for array.
> * **The reference mask is in-sample.** `scrollprize/fiber_hz_vt`'s training fingerprint (18 cubes: 13 at 256³,
>   5 at 512³) matches villa's Dataset002, which holds all 11 targets in their earlier versions. An entrant built
>   on this mask, as connected components and our tracer are, is scored on a segmentation that has seen the cube.
>   Its score measures the instance step, not generalization. For such an entrant the `cross_scroll` split cannot
>   measure transfer either, because the mask trained on both scrolls.
> * **Re-score** any score against the three revised targets from ≤ 0.4.1; it is not comparable. The before/after
>   table is vesuvius-autoresearch finding 82, pre-registered (`reports/scrollgt_current_annotations.md`).

> **v0.4.1 — our tracer re-measured with the corrected scorer; one published claim reversed.** Re-run
> at its published defaults on all 11 cubes, our tracer still trails connected components on raw ERL
> everywhere. On merge-penalized ERL it is **ahead on 4 of 11**, all three 512³ cubes among them. The
> README previously said it lost on both metrics everywhere, a version-1 result. Its labellings, scored
> with version 1, reproduce the old tracer rows exactly, so the reversal is the scorer's, not the tracer's.
> The rows are listed in `meta.json` as `floors_external`, with their source.

> **v0.4.0 — fiber scores corrected; every published fiber number changed.** Up to 0.3.2, fiber
> scoring read runs in the order edge rows happen to be stored, not along the fiber, so a reshuffle
> of the same ground truth's rows moved a published floor by up to 25%. Luke Finigan found and fixed
> it in [scrollgt#1](https://github.com/jonmarrs/scrollgt/pull/1): edges are now walked in path
> order, and a run ends where the fiber leaves the cube. All 11 targets were rescored:
>
> | published value | change |
> |---|---|
> | oracle ERL | −0.1% to −7.5% |
> | connected-components ERL | +0.0% to +14.3% |
> | connected-components splits | −20% to −57% |
> | coverage | within 0.0003 |
>
> **A score from ≤ 0.3.2 is not comparable with these floors; re-score with 0.4.0.** Scores and
> `meta.json` now carry `scoring_version` (2), and `score-fibers` refuses to read a score against
> floors from another version. Our own tracer's rows were re-measured in 0.4.1 (see above). One known residual: at the data's 31 branch nodes the walk takes the lowest-numbered
> neighbour, so renumbering nodes moved a score by up to 2.8% on the most-branched cube
> (`s5_03997_01497_03997_256`) and by under 0.02% on an unbranched one.

> **v0.3.1 — floors now ship with every score, in all three families.** `score`, `score-columns`
> and `score-fibers` return the target's trivial predictors in a `floors` block, so a number
> travels with its comparison. Ink and column floors are computed at scoring time. Fiber
> floors default to the shipped, version-checked rows; `--recompute-floors` recomputes them
> from the target's own mask. The fiber family already reported floors before this release.
>
> | family | floors reported |
> |---|---|
> | ink (`score`) | all-positive, constant 0.5, uniform random |
> | columns (`score-columns`) | constant 0.5, papyrus mask, uniform random |
> | fibers (`score-fibers`) | single instance, one-per-voxel, connected components, 50 random |
>
> Writing this caught an error in our own README, corrected below: 0.518 was described as the
> all-positive floor. The computed floor is **0.5000**, exactly, because an all-positive
> prediction is constant and a constant predictor's ROC-AUC is 0.5 by definition.

**Jump to what you came for.** Three independent target families; you probably want one of them:

| you want to score | command | jump to | needs |
|---|---|---|---|
| a **fiber tracer**'s instance labelling | `scrollgt score-fibers` | [Fiber connectivity targets](#fiber-connectivity-targets-v03-can-your-tracer-hold-one-fibers-identity) | nothing but this repo |
| an **ink** probability map | `scrollgt score` | [Quickstart](#quickstart) | a prediction over the target region |
| **column-level** reading on PHerc 1667 | `scrollgt score-columns` | [Column-level targets](#column-level-targets-v02-preview-pherc-1667-merged-geometry) | a prediction at grid resolution |

Cold clone to a scored fiber cube is **30 to 40 seconds**, measured end to end over three runs
(clone plus install is ~22s of it; the spread is network).
No inputs of your own required, only Python 3.11 or newer:

```bash
git clone https://github.com/jonmarrs/scrollgt && cd scrollgt
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/scrollgt score-fibers --floor connected_components data/fibers_s1_00497_01497_03997_256
```

That scores a built-in floor synthesised from the target's own mask, so it runs with nothing
but the repo and prints a full scorecard. To score **your** tracer, pass its labelling instead
of `--floor`: a `.npy` of integer instance ids, 0 = background, shaped exactly like the cube in
the target's `meta.json`.

```bash
.venv/bin/scrollgt score-fibers labels.npy data/fibers_s1_00497_01497_03997_256
```

> Corrected 2026-08-29. The quickstart previously showed only the second command, which fails
> with a `FileNotFoundError` on a cold clone because `labels.npy` is a file *you* supply and the
> text never said so. The claim "cold clone to a scored fiber cube is about a minute" was
> therefore untestable as written: clone and install worked, the scoring command could not. Found
> by running the quickstart literally in a clean directory, which had never been done.

No GPU, no model download, no network: every target ships its own ground truth. The retraction
notice below concerns the **ink** family only and does not touch the fiber or column targets.

> ## ⚠ 2026-08-07 — the held-out target was misregistered. It is fixed, and the headline result REVERSES.
>
> **What was wrong.** The held-out label was built with a hardcoded `LEVEL0_SHAPE` belonging
> to a *different segment*, so its region crop was scaled wrongly — emitting a label that was
> displaced and stretched. Agreement with the canon prediction peaked ~1766 level-0 voxels
> away from zero shift instead of at it.
>
> **What that means for what this benchmark claimed.** The old headline — *"everything
> published reads at chance on the held-out segment"* — was an artifact of our own broken
> registration. It is **retracted**. On the corrected label, on the same segment, with the
> same models:
>
> | model (clean held-out) | roc_auc, old (invalid) | roc_auc, corrected |
> |---|---|---|
> | canon teacher | 0.563 | **0.753** |
> | arm B (2-scroll student) | 0.553 | **0.731** |
> | arm C (3-scroll student) | 0.558 | **0.746** |
> | legacy detector (near-constant model) | 0.501 | 0.518 |
>
> AP-prevalence-lift moves from ~1.15 (chance) to **2.15–2.44**. These models were reading
> held-out ink the whole time; the benchmark was measuring its own misalignment.
>
> **The gate caught this and we overrode it.** The 2026-07 run failed the teacher-enrichment
> gate (1.68), and we attributed that to a weak teacher and built a teacher-free gate to get
> past it. On the fixed pipeline the same convention scores enrichment **6.01**. The gate was
> right; we explained away a true positive.
>
> **Also retracted:** the GT-fine-tune negative, which was fine-tuning on displaced labels.
>
> **Resolution limit (a spec, not an open bug).** A ~32 level-2 px / **0.31 mm** placement
> uncertainty remains and is irreducible for this method: `original.obj` carries the
> 2023 label mapping in the *old* 7.91 µm scan frame, and the 2023 and 2026 segmentations of
> this sheet are materially different surfaces (unpaired 3D similarity between the two
> meshes leaves p50 64 / p90 249 old-scan voxels). Two candidate fixes were tested and
> falsified. **Features closer together than ~0.31 mm cannot be scored reliably here, and
> all absolute scores are mild lower bounds.** A placement gate enforces this at 48 px —
> 9× below the 435 px bug above. Per-target, and the **global figure is optimistic** —
> placement varies across the region, so per-768px-tile scatter is quoted too:
>
> | target | global | per-tile sd (dy/dx) | worst tile | verdict |
> |---|---|---|---|---|
> | held-out `20231210121321` | 32.0 px / 0.31 mm | 8.2 / 9.5 | ~50 px | usable |
> | train-exposed `20230702185753` | 46.6 px / 0.45 mm | **26.8 / 33.0** | **~100 px / 0.96 mm** | **indicative only** |
>
> The field is **non-rigid** — a fitted plane leaves scatter equal to the raw scatter, so it
> is neither a constant offset nor a scale error, and there is no convention bug left to
> find. The threshold was not raised to accommodate the train-exposed target.
>
> **Unaffected:** the PHerc 1667 column targets and every fiber target — different ground
> truth, no registration bridge. (Fiber targets numbered six at the time of this note;
> the family has since grown to eleven — see the Fiber connectivity section below.)
>
> Detail + reproduction:
> [registration_offset_2026-08-07.md](https://github.com/jonmarrs/vesuvius-autoresearch/blob/main/reports/detector/registration_offset_2026-08-07.md)
> · check any registration with `scripts/probe_registration_offset.py`.
> Found because `erdpx` closed villa PR
> [#1280](https://github.com/ScrollPrize/villa/pull/1280) saying the alignment example
> didn't show alignment working. It didn't, and this is why.

The Vesuvius Challenge open-data bucket ships surface volumes and *model predictions* —
but no human ground truth aligned to the new re-flattened geometry. That makes an
uncomfortable question hard to answer: **does your ink model actually read, or does it
reproduce another model?**

ScrollGT closes that gap. It registers the 2023 Grand-Prize-era human ink annotations
onto the SOTA re-flattened geometry (exact `original.obj` UV bridge, ~8-voxel median
residual, gated alignment validation) and ships them as scoreable targets with a
one-command harness.

## Why trust this eval?

Not because it produced a dramatic negative result — it did, and the negative result was
**our own bug**. Trust it because that is documented rather than buried:

- the 2026-07 release claimed every published model reads the held-out segment at chance;
- the actual cause was a hardcoded constant in our registration code, found only after an
  external reviewer said our alignment example didn't show alignment working;
- the retraction, the root cause, the corrected numbers, and the resolution limit we
  *cannot* engineer away are all in this README, `baselines/BASELINES.md`, and the report.

The eval had teeth. It bit its authors — for the wrong reason first, and now for the right
one. What it actually establishes today:

- the **released canon prediction** reads the held-out segment at ROC-AUC **0.753**;
- our **distilled students**, never trained on it, read it at **0.731–0.746** (AP-lift
  2.3–2.4) — genuine held-out generalization, not the chance result we published;
- the **legacy detector**, which behaves near-constantly, sits at 0.518, so those numbers are
  above a real baseline. (Corrected 2026-08-29: this line previously called 0.518 "the
  all-positive floor". A genuinely all-positive prediction is *constant*, and a constant
  predictor's ROC-AUC is exactly 0.5 by definition. `scrollgt score` now computes and
  reports that floor with every score, and it is **0.5000**. The 0.518 belongs to a real
  near-constant model, not to the trivial floor.);
- **a tight registration residual is not a placement check** — the ~8-voxel residual we
  cited as evidence of correct alignment coexisted with a ~1766-voxel displacement. Every
  target is now gated on agreement peaking at zero shift, not on residual alone;
- **the targets resolve to ~0.31 mm**, stated as a spec rather than discovered later.

The full record — the withdrawn rows, the corrected rows, and what is still broken — is in
[`baselines/BASELINES.md`](baselines/BASELINES.md).

## Run it in Docker

The image contains the scoring code, shipped targets and built-in floors. Scoring is CPU-only
and needs no network or GPU at run time. Reproducing a published model row also requires that
model's prediction map or a fresh model run; the image does not bundle all entrant predictions.

```bash
docker build -t scrollgt .
docker run --rm scrollgt                                  # CLI help
docker run --rm --network none scrollgt pytest -q         # the suite, offline, ~12 min
```

Score your own prediction by mounting it in:

```bash
docker run --rm -v "$PWD:/work" scrollgt \
    scrollgt score /work/my_prediction.png data/scroll1_20231210121321 --json-out /work/card.json
```

Image is **~660 MB**. Verified 2026-09-13: **all 206 tests pass inside the container with
`--network none`** in 8m02s, so the offline claim is exercised rather than asserted.

*Both figures here were wrong until 2026-09-13.* The size read ~153 MB, which is what
`docker image inspect .Size` reports; `docker images` and `docker history` both say ~660 MB, and
660 MB is what someone following the build command above actually sees. And the offline check cited
20 core tests from an earlier spot-check while sitting directly beneath a command that runs the whole
suite — understating what is verifiable. Measured, not inferred, both times.

## Quickstart

```bash
git clone https://github.com/jonmarrs/scrollgt && cd scrollgt
pip install -e .            # installs the `scrollgt` CLI (source install; not on PyPI; Python 3.11+)
# predict a probability map over the target region (see data/<target>/meta.json
# for the exact SOTA S3 zarr, pyramid level, and y0/x0/size), then:
scrollgt score my_prediction.png data/scroll1_20231210121321 --json-out card.json
```

Output: a markdown scorecard row + JSON with threshold-swept **F1** (primary),
**AP-prevalence-lift** (the imbalance-robust real-signal gate: a constant prediction
scores ~1.0 no matter how it games F1), and **ROC-AUC** (secondary diagnostic).

Prize-compliance pre-check: train/predict overlap fails; a window larger than the old 0.5 mm guidance gets a
note. Villa #1751 (2026-09-10) dropped that guidance: "Large windows are fine, but you must demonstrate that the
text is not hallucinated", for example by finding plausible text on held-out regions.

```bash
scrollgt check --window-px 64 --scan-um 8.0 --regions-json regions.json
```

## Targets (v0.1)

**One scoreable pixel target, plus a documented contrast.** As of 2026-08-14 both
`20230702185753` regions are marked **non-scoring**: local placement error there reaches
~1.9x the 512 um analysis window (64 px at 8 um), so within a single window a model
can be scored against ground truth from a different part of the sheet. `20231210121321`
stays scoreable, with worst-case local error at 0.94 windows. Their published rows remain in
[`baselines/BASELINES.md`](baselines/BASELINES.md) as the train-region contrast that shows
why held-out evaluation matters -- a record, not a bar to beat.

`scrollgt score` refuses a non-scoring target (`--allow-non-scoring` reproduces the
historical rows) and separately refuses one that fails its placement check
(`--allow-failing-placement`). The two are independent, because "should you evaluate against
this" and "is the label in the right place" are different questions. Every scorecard reports
placement, not just the residual.

| target | role | scoreable? | placement (gate 48 px) | registration validation |
|---|---|---|---|---|
| `data/scroll1_20230702185753` | train-region contrast (record only) | **no** | 46.6 px / 0.45 mm — passes by 1.4 px; worst tile ~0.96 mm = 1.9 windows | enrichment-gated (5.05), residual 7.92vx |
| `data/scroll1_20230702185753_y7000_x4000` | second region, same segment (record only) | **no** | **53.3 px / 0.51 mm — FAILS the gate** | direct 4-candidate orientation probe (3.13 vs ≤1.50), residual 8.07vx |
| `data/scroll1_20231210121321` | **held-out flagship** — no public model we know of trained here | **yes** | **32.0 px / 0.31 mm — passes; worst tile 0.94 windows** | re-registered 2026-08-07; enrichment 6.01 (decisive), residual 7.95vx, periodicity 0.867 |

**The problem is segment-wide, not region-wide.** Both regions of `20230702185753` are
poorly placed (46.6 px and 53.3 px, local error to ~1 mm) while `20231210121321` is 3–4×
tighter. This is cross-scan disagreement between the 2023 and 2026 segmentations of that
sheet, not a correctable offset — so `20231210121321` is the only pixel target we would
stand behind.

**And the pool is exhausted, not merely unprocessed.** Six Scroll-1 segments carry a 2023
hand ink label. Three of them (`20230820203112`, `20230826170124`, `20230903193206`) are
absent from the open data entirely — neither `ink-detection/` nor `surface-volumes/`
resolves — so there is no geometry to register a label onto. Of the three that remain,
`20230702185753` is poorly placed in both of its regions and `20231005123336` sits at 57.5
level-2 px against the 48 px gate (the withheld region discussed below), which leaves
`20231210121321`. Measured 2026-08-15; the open data changes, so this is a
[re-runnable probe][probe] rather than a claim.

**What this costs you as a user.** A single-target pixel family cannot separate model
quality from segment idiosyncrasy: a score here is a score on one sheet. Read the pixel
leaderboard accordingly, and prefer the fiber family when you need more than one point of
comparison — it is the only family here with more than one target; the column family has
exactly one and carries the same caveat, disclosed under it below. Expanding it needs new
upstream data — either a re-flattening of
one of the three absent labelled segments, or a hand label on one of the eight 2023-era
segments that are re-flattened but unlabelled. Neither is sufficient on its own: a fresh
segment still has to place well enough to score, and clearing the gate is necessary rather
than sufficient. Of the three labelled segments present in the open data, two clear the
48 px placement gate in at least one region — the table above scores regions, and
`20230702185753` clears it in one region while failing in the other — and only one of those
two is usable as a target.

[probe]: https://github.com/jonmarrs/vesuvius-autoresearch/blob/main/reports/detector/gt_training_data_exhaustion_2026-08-15.md

A fourth region (`20231005123336_y4000_x2500`) is **withheld**, but not for the reason this
README used to give. We said its orientation was unverifiable because the canon teacher was
chance-quality there; that collapse was our own second hardcoded level-0 shape, and
re-registered with the fix, teacher-enrichment is 4.88 and the orientation is decisively
determined. It stays withheld on a properly measured criterion instead: placement 57.5
level-2 px, over the 48 px gate — see `baselines/BASELINES.md`, which also records why that
figure is quoted to ±1 px rather than more finely. Targets only ship when
validation is real, and so do the reasons we give for holding them back.

## Leaderboard (held-out flagship `scroll1_20231210121321`)

**Corrected 2026-08-07** — these replace the withdrawn 2026-07 rows, which were scored
against a misregistered label (see the banner at the top). Scored against human ground
truth on a segment no listed model trained on. Full tables + the train-region contrast in
[`baselines/BASELINES.md`](baselines/BASELINES.md); submit a row via
[`CONTRIBUTING.md`](CONTRIBUTING.md).

| model | exposure | ROC-AUC | AP-lift | val_f1 | *(withdrawn 2026-07 ROC)* |
|---|---|---|---|---|---|
| canon teacher (released prediction) | — | 0.753 | 2.154 | 0.572 | *0.563* |
| arm A (1-scroll student) | selection-set only | 0.772 | 2.672 | 0.501 | *0.563* |
| arm B (2-scroll student) | **clean held-out** | 0.731 | 2.338 | 0.440 | *0.553* |
| arm C (3-scroll student) | **clean held-out** | 0.746 | 2.440 | 0.466 | *0.558* |
| legacy detector (near-constant model) | — | 0.518 | 1.009 | 0.311 | *0.501* |
| all-positive floor (constant 1.0) | — | 0.500 | 1.000 | 0.311 | — |

The old table claimed every row sat at chance and that "an honest ROC-AUC > 0.60 would be
news." The models were already there; our registration was hiding it. The legacy detector
is a measured model baseline. The separate all-positive floor has ROC-AUC **0.500** and
AP-lift **1.000**. Its F1 of about 0.311 comes from this target's ink prevalence, rather
than from distinguishing ink from background. The [CPU audit](docs/evidence/guidance_audit_2026-10-27.json)
records the constant predictors recomputed from the shipped ground truth.

`arm C + GT fine-tune` is **not listed**: it was fine-tuned on the displaced label, so its
published 0.531 measured nothing. It needs retraining before it can be scored.

Scores are **mild lower bounds**: the target resolves to ~0.31 mm (32 level-2 px placement
uncertainty), which is a floor of the method, not an open defect.

Each target directory contains `gt_ink.png` (registered binary label) and `meta.json`
(exact predict-region spec + full registration provenance and caveats).

**Alignment evidence.** `data/scroll1_20231210121321/alignment_evidence.png` shows, at
letterform scale: the canon prediction alone · the registered GT drawn as an *outline* over
it · and a per-pixel agreement map (green = both, red = GT only, blue = prediction only).

This replaces the old `overlay_vs_canon.png`, which painted the GT opaquely *on top of* the
prediction — hiding the agreement it was supposed to demonstrate, and showing nothing at all
on a segment where the prediction is weak. That visual is why a misregistration survived to
release. Regenerate with
[`scripts/make_alignment_evidence.py`](https://github.com/jonmarrs/vesuvius-autoresearch/blob/main/scripts/make_alignment_evidence.py).

Read the agreement map for *systematic* colour fringing: red consistently on one edge of a
stroke and blue on the opposite edge means a residual shift, which is exactly what this
target still shows (~130 voxels). Symmetric fringing is just stroke-edge scatter.

**Do not use the residual to judge placement.** The ~8-voxel median residual measures
correspondence *scatter*; it was ~8 voxels while the label sat ~1766 voxels out of place.
Use `scripts/probe_registration_offset.py`, which checks that agreement peaks at zero shift.
Scores here remain **lower bounds on true agreement**.

## Honest-metrics contract

`scrollgt.metrics.segmentation_metrics` is the exact contract used for all published
baselines (kept in sync with
[vesuvius-autoresearch](https://github.com/jonmarrs/vesuvius-autoresearch)
`detector/metrics.py`):

- **`val_f1`** — threshold-swept F1, the headline number;
- **`ap_prevalence_lift`** — average precision ÷ ink prevalence; the anti-gaming gate
  (all-positive predictors get F1 = 2p/(1+p) for free, but lift ≈ 1.0);
- **`roc_auc`** — secondary diagnostic only;
- mask-restricted, pooled over the full region; degenerate regions return NaN, never a
  fake score.

## Column-level targets (v0.2 preview): PHerc 1667 merged geometry

`data/pherc1667_merged_columns` is the first **non-training-scroll** target — the merged
full-reading geometry of PHerc 1667 (read in full June 2026), with the published reading's
**22 columns registered onto the canonical grid** (all three preprint figure strips
independently recover the same transform; tiling closure 3 px over 30,097). There is **no
pixel GT** here: the ground truth is eight papyrologists' column-level consensus
(Coll. 1–4 traces, 5–22 text), CC BY-NC 4.0. Scoring measures *consistency with the
reading*, never letter accuracy:

```bash
# predict at grid resolution (full grid or a sub-extent + --origin), then:
scrollgt score-columns my_pred.npy data/pherc1667_merged_columns --json-out card.json
```

Metrics: `col_gutter_auc` (region-level — does signal concentrate in text columns vs
inter-column gutters?), `col_gutter_pixel_auc`, `line_period_peak_mean` (text-line
periodicity inside columns). Anti-gaming floor, measured: constant and papyrus-mask
predictions score exactly 0.5 (gutters are papyrus too); random noise shows the
region-AUC granularity (~0.58 at n=18 vs 17); the disclosed geometry-oracle ceiling is
1.0. Surface volumes for this segment don't exist in the bucket — render them with the
[gate-validated renderer](https://github.com/jonmarrs/vesuvius-autoresearch/blob/main/docs/SURFACE_RENDERER.md)
(clean-triple NCC 0.78 on this very scroll).

> ### ⚠ 2026-08-27 — per-column boundaries in cols 17-22 are suspect (the global transform is not)
>
> Registered column width is flat inside each figure strip and steps at the boundaries:
> **51.3 ± 0.4 mm** (cols 2-8), **52.9 ± 0.1 mm** (10-15), **58.6 ± 1.4 mm** (17-22). Strip 3 is
> **1.14×** strip 1, permutation p < 0.0001, and a per-strip-constant model fits three times better
> than a single linear trend. A scribe's column width can drift along a roll, but it cannot step at
> exactly the two points where a modern figure was cropped into rows, so the step is ours.
>
> Likely cause: the three strips are not at one magnification. Strips 1 and 2 carry 8 columns each
> and strip 3 carries 6, so equal page widths would imply 8/6 = 1.33×; the observed 1.14× sits
> between that and unity.
>
> **The tiling closure this target cites (3 px over 30,097) cannot rule this out.** Closure
> constrains total length, so per-strip scale errors in opposite directions cancel and leave it
> intact. It is blind to exactly this.
>
> **What still holds.** The global scale and placement are corroborated by a figure the fit never
> saw: the valid mask inside the 22 boxes totals **867 cm²** against the **~860 cm²** of preserved
> writing surface in the published reading — a 1.01× match, on a constraint that is quadratic in
> scale. The 22-column count matches exactly. `col_gutter_auc` is also unaffected as a *metric*: a
> separate calibration shows it detects a column-concentrated signal at 0.25× the background noise.
>
> **What to do with it.** Region-level scores over the whole target remain usable. Do not rely on
> individual column boundaries in cols 17-22, and treat per-column comparisons there as carrying a
> ~14% width uncertainty. Unresolved; it needs either the preprint figure re-measured per strip or
> a per-strip refit.

**What this costs you as a user.** The column family has exactly one target,
`pherc1667_merged_columns`. Like the single target the pixel family is down to above, a
single target cannot separate model quality from target idiosyncrasy — this scroll's
preservation, column count, and gutter geometry are baked into every score, and there is no
second target to check whether a high or low score generalizes. Expanding it needs another
scroll with a published column-level reading whose geometry can be registered onto the open
data the way PHerc 1667's was; no second candidate is in view today. This is a limitation of
the benchmark, not a complaint about the upstream reading, which is exactly what makes this
target scoreable at all.

## Fiber connectivity targets (v0.3): can your tracer hold one fiber's identity?

Papyrus fibers physically define the U and V axes of a sheet, so tracing them helps both
flattening and surface segmentation. villa's 2026 open-problems post asks for exactly this, and
states the preference plainly: *"a tracer that confidently follows fewer fibers correctly is more
useful than one that follows more fibers with a higher error rate."*

**The headline finding: coverage and precision cannot rank a fiber tracer.** Four completely
different instance labellings of the same cube — connected components, one instance for
everything, one instance per voxel, and 50 random labels — all score **identical** coverage
(0.9177) and precision (0.2194), because those metrics are properties of the fiber *mask*, not of
the *labelling*. Only expected run length and the merge count separate them, and even raw ERL
alone is gameable: labelling the whole cube once scores 184.02 against an oracle's 247.84 while
its merge-penalized ERL is exactly **0.00**.

So `score-fibers` never prints one ERL without the other, and never prints either without the
tolerance. That claim is pinned by `tests/test_fiber_gaming.py` — break it and CI fails.

```bash
# labels.npy: cube-shaped int array, 0 = background, one distinct id per predicted fiber
scrollgt score-fibers labels.npy data/fibers_s1_00497_01497_03997_256 --json-out card.json
```

**No GPU, no model download, no network.** Each target ships the hand-traced ground truth and the
reference fiber mask: 0.21–0.40 MB per 256³ target, 2.18–3.73 MB per 512³ target, and
38.79 MB across all 21 targets' committed files ([byte audit](docs/GUIDANCE_AUDIT_2026-10-27.md)).
The published floors reproduce from the repo alone. Pass
`--recompute-floors` to verify all four from the shipped mask instead of reading the published
values. That costs more than scoring one labelling. With 0.9.1, the connected-components
CLI reproduces all 21 published rows under a 7 GiB address-space limit, with 0.57 GiB peak RSS
for 256³ cubes and 2.55–2.57 GiB for 512³ cubes in the checked environment. These measurements
cover connected components, not all four floors; [commands and scope](docs/FIBER_SCORER_MEMORY.md).

**The scan around each cube (0.9.0).** Scoring needs only the repo, but a tracer may also read past the cube's faces.
`tools/context_ct.py` fetches a cube's CT padded by up to 128 voxels of the public scan it was cut from. Scroll 1 and
Scroll 3 come by byte range from their raw slices; Scroll 5 comes from its raw zarr, which needs `numcodecs`. The CT is
converted as the cube's own was. With `--check CUBE_CT.tif` it confirms that the core is the cube's own CT, voxel for
voxel. Each cube's own CT is public beside its ground truth, as `imagesTr/<cube>_0000.tif` in villa's `fiber-skeletons`
Dataset004. At 128 voxels a 256³ cube takes about 0.3–0.5 GB of download and a 512³ one 0.9–1.5 GB. A row that uses it
says so: `villa_neural_tracer_scan_context` did, with 128 voxels. Every other row, and the reference mask, use the cube
alone.

```bash
# 512³ uint8, the cube at [128, 384) on each axis
.venv/bin/python tools/context_ct.py s1_00497_01497_03997_256 --out context.npy
# a Scroll-5 cube also needs
.venv/bin/pip install numcodecs
# with the check against the cube's own CT (the second run reads the first one's cache, .context_ct_cache)
curl -O https://dl.ash2txt.org/datasets/fiber-skeletons/Dataset004_sk-fibers-binary-20250728/imagesTr/s1_00497_01497_03997_256_0000.tif
.venv/bin/python tools/context_ct.py s1_00497_01497_03997_256 --out context.npy --check s1_00497_01497_03997_256_0000.tif
```

Measured 2026-10-24 from a fresh clone of v0.9.0 on Python 3.14.7 (numpy 2.5.4, numcodecs 0.17.1), on a machine
running other jobs, each with `--check` against the cube's public CT, which every core equalled:
`s1_00497_01497_03997_256` took 1,148 s, 0.33 GB of download and 0.7 GB of memory; `s5_16997_03997_04497_256` 133 s,
0.51 GB and 0.9 GB; `s3_00994_00494_01994_512` 2,226 s, 1.03 GB and 1.9 GB. The raw slices of Scrolls 1 and 3 came at
0.35–0.45 slices a second; Scroll 5's zarr is far quicker. All three arrays equal, voxel for voxel, the ones
`villa_neural_tracer_scan_context` was traced on.

> Corrected 2026-10-24. The first command read `python tools/context_ct.py ...`. Run literally from a fresh clone it
> exited 127, `python: command not found`: stock Ubuntu has no `python`, and the quickstart installs into `.venv`. Nor
> did the text say where the cube's own CT for `--check` comes from. Found by running the commands from a clean
> directory.

Twenty-one cubes, in two size classes (**ten at 256³**, **eleven at 512³**) and three splits.
* **In sample: 11 cubes, all trained on by the reference mask.**
  * `primary`: the five `s1_*` cubes.
  * `cross_scroll`: the six `s5_*` cubes, three at each size, up from the single
    `s5_03997_01497_03997_256` cube this family shipped with.
* **`held_out` (0.6.0): 10 cubes the mask never trained on.** Eight `s3_*` cubes at 512³ and two `s5_*` at 256³.

The ground truth is a public villa dataset and cannot be hidden, so no split is a claim of
secrecy. `cross_scroll` is a labelled convention for reporting transfer. `held_out` means held
out from the reference mask, nothing more. ERL is a length statistic and is never averaged across
the two size classes, nor across held-out and in-sample cubes; `aggregate_fiber_scores` raises
rather than doing either. That has a cost worth stating up front: the in-sample 512³ class is 3
cross-scroll and **0 primary**, so it carries no same-scroll counterpart to transfer from, and
the usable same-vs-cross comparison is n=3 against n=5 inside the 256³ class alone. Full
per-class tables, including oracle ceilings for every cube, are in
[`baselines/BASELINES.md`](baselines/BASELINES.md).

Ground truth: villa's `fiber-skeletons` dataset (`dl.ash2txt.org/datasets/fiber-skeletons/`),
every fiber in each cube hand-traced in WEBKNOSSOS at 7.91 µm, as of its latest release, Dataset004.
Each target's `meta.json` names the NML file and its SHA-256 under `ground_truth.nml`. Only the
`nml/` files carry fiber identity; the shipped `labelsTr/*.tif` are semantic and cannot support
connectivity metrics.
An [October 27 provenance check](docs/GUIDANCE_AUDIT_2026-10-27.md#fresh-upstream-annotation-check)
freshly downloads all 21 recorded NML files: all hashes match, and both the existing verifier
and an independent XML decode reproduce all nine packed skeleton arrays on every target.
That checks annotation identity and packaging, not the annotations' physical accuracy in CT.

Reference mask: `scrollprize/fiber_hz_vt` (Apache-2.0) at P ≥ 0.5, identical for every entrant built on it (the
floors, our tracer and Loomline), so their scorecard differences come from the labelling rather than the segmentation.
villa's neural tracer (0.8.0) labels its own centrelines, with the mask's model as its presence input. **The mask's model
was trained on the eleven in-sample cubes** and on none of the ten held-out ones. Its training fingerprint matches
villa's Dataset002, which holds all 11 in-sample targets in earlier annotation versions. On those, a
score built on the mask measures the instance step on an in-sample segmentation, not
generalization. Against the current annotations the whole mask (the connected-components floor)
covers 0.76–0.92 of ground-truth length in sample. Held out, it covers 0.77–0.87 on Scroll 3 and
0.53–0.64 on the two new Scroll-5 cubes.

To see that gap yourself, score the whole mask (the connected-components floor) on one held-out cube of each:

```bash
.venv/bin/scrollgt score-fibers --floor connected_components data/fibers_s5_16997_03997_04497_256  # coverage 0.5291
.venv/bin/scrollgt score-fibers --floor connected_components data/fibers_s3_00994_00494_01994_512  # coverage 0.8096
```

On the same two cubes villa's neural tracer, which draws its own centrelines, covers 0.0964 and 0.5414. Measured
2026-10-23 on four cores shared with other jobs, from a fresh clone of v0.8.2 on Python 3.14.7 (numpy 2.5.4, scipy
1.18.1): the 256³ cube took 26 s and 1.1 GB, the 512³ cube 300 s and 8.0 GB. Both rows, and the other held-out
Scroll-5 cube's, matched the published `floor_connected_components` rows field for field.

**Our own tracer on all 11 in-sample cubes, scoring version 3:**
* **Raw ERL:** connected components is far ahead on every cube (5.0–8.9×).
* **Merge-penalized ERL:** the tracer is ahead on 4 of 11: one 256³ cube, now a near-tie (19.94
  against 19.88), and all three 512³ cubes, where connected components merges so heavily that its
  penalized ERL falls to 8.6–14.0.

The tracer covers only 56–68% of ground-truth length; leading on the penalized metric means it merges
less, not that it follows fibers well. **On the ten held-out cubes** connected components again leads on raw
ERL everywhere, and the tracer leads on merge-penalized ERL on nine; on `s3_03494_01494_00494` connected
components leads, 25.93 against 20.70 (0.6.0 said all ten, under version 2). On the two new Scroll-5 cubes the
tracer's lead comes from connected components' collapse (merge-penalized ERL 3.8 and 4.7), not from the tracer
improving. Up to 0.3.2 this README said the tracer lost on both metrics on every cube. That came from the
order-dependent version-1 scorer and does not hold under versions 2 or 3.

**villa's neural fiber tracer (0.8.0)** is the third entrant, run at its defaults. Its labelling is its own thin
centrelines, not a relabelling of the shipped mask, though its presence input is the mask model's probability. On
the eight Scroll-3 cubes it ranks first on merge-penalized ERL, ahead of our tracer and connected components on all
8, with less coverage. On the other 13 cubes it trails our tracer on merge-penalized ERL, and connected components
leads it on raw ERL on every cube. Its Scroll-3 lead depends on running at the cubes' own 7.91 µm (0.8.1). Resampled to
its 9.6 µm training pitch, it scores lower on all 21 cubes (merge-penalized ERL a median 0.63 of the published rows)
and leads our tracer on none of the 8 Scroll-3 cubes. Its in-sample deficit is a tolerance-2 result on the 512³ cubes
(0.8.2, finding 94): at tolerance 4 it leads our tracer on all three in-sample 512³ cubes (median 49.50 against
43.69), and still trails on all eight in-sample 256³ cubes and both held-out Scroll-5 cubes. Its Scroll-3 lead holds
at tolerance 4 and widens (a median 2.22 times our tracer, against 1.26). On the 256³ cubes this benchmark's protocol
keeps it from seeding near the faces (0.8.3, finding 96): it drops any seed whose 77-voxel CT window crosses the edge
of the CT it is given, and it is given the cube alone. Given the scan around each 256³ cube, its coverage there rises
1.76–2.78× (finding 97). With 128 voxels of the scan around every cube (0.9.0, findings 97 and 98), as the row
`villa_neural_tracer_scan_context`, it ranks first on merge-penalized ERL on 10 of the 21 cubes, against the cube-only
row's 8. It still trails our tracer on all 11 in-sample cubes.

**Loomline** is the first leaderboard submission from outside this project
([issue #19](https://github.com/jonmarrs/scrollgt/issues/19)): a labelling of the shipped mask, with no training. Its
21 scorecards reproduce exactly here. It is above every tracer row on both ERLs on all 21 cubes, partly because it
labels the whole mask while the tracers cover less. Its parameters were developed on the five Scroll 1 cubes.
Connected components still leads it on raw ERL on every cube.
Full tables in [`baselines/BASELINES.md`](baselines/BASELINES.md).

## Roadmap

- **v0.2:** the PHerc 1667 column-level target above **shipped 2026-07-18** (the open
  bucket ships only model predictions for 1667 — never GT-eligible here — so the target
  registers the published scholar-validated reading instead). Remaining v0.2 work:
  model baseline rows for `score-columns`, and per-line structure as the transcription
  artifacts propagate to the bucket. (Scrolls 2–3 are not extendable today: a 2026-07-17
  bucket survey found Scroll 2 ships no segments and Scroll 3 no labels — both scrolls
  are unread, which is exactly why the First Letters prizes are open.)
- **The v0.1 pixel family will not grow, and this item is closed rather than pending.** An
  earlier version of this roadmap promised to convert three withheld regions into targets
  "as independent orientation validation becomes available". That was wrong twice over.
  There is one withheld region (`20231005123336_y4000_x2500`), plus its sibling
  `20231005123336_y7000_x4000` dropped earlier at prep for near-zero registered ink — and
  orientation is not what holds either of them back. The withheld region is placed at 57.5
  level-2 px against a 48 px gate, a figure determined to about ±1 px. We have not isolated
  a cause for it — no per-tile field was measured there — but it is consistent with the cross-scan disagreement
  measured on `20230702185753`, where re-registration demonstrably does not close the gap.
  What we can say without a cause is that nothing in our processing queue is known to clear
  it. The labelled-segment pool behind the family is exhausted — see the disclosure under
  **Targets** above.
- Leaderboard: submit a scorecard via PR/issue (see `baselines/BASELINES.md`).

## Provenance & method

Registration method, gates, and the full audit trail (including one target whose
teacher-dependent gate correctly *false-negatived* and was validated teacher-free) live
in the meta.json files and in the source repo's reports
(`registered_gt_validation.md`, `registered_gt_heldout_validation.md`). Ground truth
origin: 2023 Grand-Prize-era human annotations (villa `ink-detection` train scrolls);
surface volumes: `s3://vesuvius-challenge-open-data/` (anonymous).

## License

**Code: MIT** (see `LICENSE`).

**Data: mixed, per target.** Check each target's `meta.json` before reuse.

- The three pixel-level Scroll-1 targets (`scroll1_*`) register 2023 Grand-Prize-era human ink
  annotations from the Vesuvius Challenge open data release; see the challenge's data terms.
- The twenty-one fiber targets (`fibers_*`) carry hand-traced skeletons from villa's `fiber-skeletons`
  dataset (`dl.ash2txt.org/datasets/fiber-skeletons/`), also a Vesuvius Challenge release — see
  the challenge's data terms. Each target's `mask.npz` is derived from `scrollprize/fiber_hz_vt`
  (Apache-2.0). Provenance for both is recorded in the target's `meta.json`.
- `data/pherc1667_merged_columns/` is **CC BY-NC 4.0**: its column coordinates and
  transcription facts derive from Angelotti et al., *Complete virtual unwrapping and reading of
  a rolled Herculaneum papyrus* (<https://scrollprize.org/pdf/main.pdf>). Attribution required,
  **non-commercial use only**. This directory does not inherit the MIT grant.
