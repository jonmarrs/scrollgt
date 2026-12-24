"""Loomline (issue #19), the first leaderboard submission from outside this project.

Its rows were scored here by tools/import_tracer_rows.py from labels its unmodified command produced from the shipped
masks alone. Every claim about them in the README and BASELINES is computed from the shipped rows, except that the
submitted scorecards reproduce, which was checked when the rows were imported.
"""

import json
import pathlib
import statistics
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import fiber_tables  # noqa: E402

LOOM, SCAN, ROW = fiber_tables.LOOMLINE, fiber_tables.SCAN_CONTEXT, fiber_tables.NEURAL
TRACER, CC = "tracer_strict_relink", "floor_connected_components"
PEN, ERL, COV = "erl_merge_penalized", "erl", "coverage"
META = {t.name.removeprefix("fibers_"): json.loads((t / "meta.json").read_text()) for t in sorted((ROOT / "data").glob("fibers_*"))}
README = " ".join((ROOT / "README.md").read_text().split())
BASELINES = " ".join((ROOT / "baselines" / "BASELINES.md").read_text().split())
SECTION = BASELINES.split("### Loomline (issue #19")[1].split("### What the floors establish")[0]
SCROLL3 = [c for c in META if c.startswith("s3_")]
HELD_S5 = sorted(c for c in META if META[c]["split"] == "held_out" and c.startswith("s5_"))


def f(c, who):
    return META[c]["floors"][who]


def med(who, key, cubes):
    return statistics.median(f(c, who)[key] for c in cubes)


@pytest.mark.parametrize("cube", sorted(META))
def test_every_target_carries_the_row_and_its_provenance(cube):
    meta = META[cube]
    assert LOOM in meta["floors_external"]
    row, cc = meta["floors"][LOOM], meta["floors"][CC]
    assert row["scoring_version"] == meta["floors_scoring_version"] == 3
    # it relabels the shipped mask and nothing else, so these are the floors' values
    for k in ("coverage", "precision", "pred_length", "gt_length", "n_gt_fibers", "tolerance"):
        assert row[k] == cc[k], k
    source = meta["floors_external_source"][LOOM]
    for fact in ("issue #19", "9a518a54b516c4d4e68ae9576ea5728948606b39", "717b4ca96f2bff34186f5e733cbc295e67e4a543",
                 "OpenAI Codex", "no network", "five s1 cubes", "the order of the runs was not checked"):  # fmt: skip
        assert fact in source, fact


@pytest.mark.parametrize("size", [256, 512])
@pytest.mark.parametrize("held_out", [False, True])
def test_baselines_carries_the_generated_table(size, held_out):
    table = fiber_tables.entrant_table(size, held_out=held_out, row=LOOM, label="Loomline")
    assert table.count("\n") >= 3, "an empty table would pass vacuously"
    assert " ".join(table.split()) in SECTION


def test_it_is_above_every_tracer_row_on_both_erls():
    assert len(META) == 21
    others = {r for m in META.values() for r in m["floors_external"]} - {LOOM}
    assert others == {TRACER, ROW, SCAN}
    assert all(f(c, LOOM)[k] > f(c, o)[k] for c in META for o in others for k in (ERL, PEN))
    assert "above every tracer row on this page on both ERLs, on all 21 cubes" in SECTION
    assert "above every tracer row on both ERLs on all 21 cubes" in README
    assert (
        f"median merge-penalized ERL is {med(LOOM, PEN, SCROLL3):.2f}, against {med(SCAN, PEN, SCROLL3):.2f} for villa's "
        f"neural tracer with the scan around the cube and {med(TRACER, PEN, SCROLL3):.2f} for our tracer" in SECTION
    )
    a, b = HELD_S5
    assert (
        f"{f(a, LOOM)[PEN]:.2f} against {f(a, SCAN)[PEN]:.2f}, and {f(b, LOOM)[PEN]:.2f} against {f(b, SCAN)[PEN]:.2f}" in SECTION
    )
    assert (
        f"Scroll-3 median {med(LOOM, COV, SCROLL3):.3f}, against {med(SCAN, COV, SCROLL3):.3f} and {med(TRACER, COV, SCROLL3):.3f}"
        in SECTION
    )


def test_it_does_not_beat_connected_components_on_both():
    pen = [f(c, LOOM)[PEN] / f(c, CC)[PEN] for c in META]
    raw = [f(c, LOOM)[ERL] / f(c, CC)[ERL] for c in META]
    assert min(pen) > 1 > max(raw)
    assert f"merge-penalized ERL on every cube ({min(pen):.1f}–{max(pen):.1f}×)" in SECTION
    assert f"raw ERL on every cube ({min(raw):.2f}–{max(raw):.2f}×)" in SECTION
    assert all(f(c, LOOM)["splits"] > f(c, CC)["splits"] for c in META)
    assert sum(f(c, LOOM)["merges"] > f(c, CC)["merges"] for c in META) == 12
    assert "splits fibers more on all 21 cubes and merges more on 12" in SECTION
    assert "neither does Loomline" in (ROOT / "CONTRIBUTING.md").read_text()
