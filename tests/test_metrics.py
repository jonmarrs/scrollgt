import numpy as np
import pytest

from scrollgt.metrics import segmentation_metrics


def test_perfect_prediction():
    label = np.zeros((32, 32), dtype=np.uint8)
    label[:16, :] = 1
    prob = label.astype(np.float64) * 0.98 + 0.01
    m = segmentation_metrics(prob, label, np.ones_like(label, dtype=bool))
    assert m["val_f1"] > 0.99
    assert m["roc_auc"] > 0.99
    assert m["ap_prevalence_lift"] > 1.5


def test_constant_prediction_has_no_lift():
    # The honest-metrics signature: an all-positive predictor gets the trivial F1
    # (2p/(1+p)) but NO prevalence lift and chance ROC.
    rng = np.random.default_rng(0)
    label = (rng.random((64, 64)) < 0.2).astype(np.uint8)
    prob = np.full((64, 64), 0.9)
    m = segmentation_metrics(prob, label, np.ones_like(label, dtype=bool))
    p = m["positive_rate"]
    assert abs(m["val_f1"] - (2 * p / (1 + p))) < 1e-6
    assert m["ap_prevalence_lift"] < 1.05
    assert abs(m["roc_auc"] - 0.5) < 1e-6


def test_degenerate_all_negative_is_nan():
    label = np.zeros((16, 16), dtype=np.uint8)
    prob = np.full((16, 16), 0.3)
    m = segmentation_metrics(prob, label, np.ones_like(label, dtype=bool))
    assert np.isnan(m["val_f1"])
    assert "degenerate" in m["note"]


def test_mask_restriction():
    # Signal only inside the mask; garbage outside must not affect the score.
    label = np.zeros((32, 32), dtype=np.uint8)
    label[:8, :16] = 1
    prob = label.astype(np.float64) * 0.9 + 0.05
    prob[:, 16:] = 0.99  # garbage outside mask
    label[:, 16:] = 0
    mask = np.zeros((32, 32), dtype=bool)
    mask[:, :16] = True
    m = segmentation_metrics(prob, label, mask)
    assert m["val_f1"] > 0.99
    assert m["n_pixels"] == 32 * 16


def test_empty_or_invalid_thresholds_are_refused():
    # An empty sweep used to report val_f1 = -1; a nan threshold could be reported as best_threshold.
    label = np.zeros((16, 16), dtype=np.uint8)
    label[:8] = 1
    mask = np.ones_like(label, dtype=bool)
    for thresholds in ([], [float("nan")], [float("inf")], [-0.1], [1.1], [[0.5]], [True], ["0.5"]):
        with pytest.raises(ValueError, match="thresholds must be"):
            segmentation_metrics(label.astype(float), label, mask, thresholds=thresholds)


def test_mismatched_shapes_are_refused():
    label = np.zeros((16, 16), dtype=np.uint8)
    label[:8] = 1
    mask = np.ones_like(label, dtype=bool)
    for prob, lab, sel in (
        (np.zeros((16, 17)), label, mask),
        (np.zeros((16, 16)), label[:15], mask),
        (np.zeros((16, 16)), label, mask[0]),
    ):
        with pytest.raises(ValueError, match="shapes must match"):
            segmentation_metrics(prob, lab, sel)


def test_invalid_selected_values_are_refused():
    # A nan label used to count as a blank pixel, a nan or negative mask value selected its pixel, and
    # probabilities outside [0, 1] could still score a perfect F1.
    lab = np.array([[0.0, 1.0], [1.0, 0.0]])
    mask = np.ones((2, 2), dtype=bool)
    for prob, label, sel in (
        (np.array([[0.0, 2.0], [1.0, 0.0]]), lab, mask),
        (np.array([[0.0, 1.0], [1.0, -5.0]]), lab, mask),
        (np.array([[0.0, np.nan], [1.0, 0.0]]), lab, mask),
        (lab, np.array([[0.0, np.nan], [1.0, 0.0]]), mask),
        (lab, np.array([[0.0, 2.0], [1.0, 0.0]]), mask),
        (lab, lab, np.array([[1.0, np.nan], [1.0, 1.0]])),
        (lab, lab, np.array([[1, -1], [1, 1]])),
        (np.array([["0", "1"], ["1", "0"]]), lab, mask),
    ):
        with pytest.raises(ValueError):
            segmentation_metrics(prob, label, sel)


def test_invalid_values_outside_the_mask_are_ignored():
    lab = np.array([[0.0, 1.0], [1.0, 0.0]])
    prob = np.array([[0.0, 1.0], [1.0, np.nan]])
    m = segmentation_metrics(prob, lab, np.array([[True, True], [True, False]]))
    assert m["n_pixels"] == 3
    assert m["val_f1"] == 1.0
