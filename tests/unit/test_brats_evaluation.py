import numpy as np
import pytest

from scripts.evaluate_brats import evaluate_arrays


def test_perfect_mapping_between_msd_and_prediction_labels():
    reference = np.array([[[0, 1, 2, 3]]], dtype=np.uint8)
    prediction = np.array([[[0, 2, 1, 4]]], dtype=np.uint8)

    result = evaluate_arrays(prediction, reference)

    for region in ("TC", "WT", "ET"):
        assert result["metrics"][region]["dice"] == pytest.approx(1.0)
        assert result["metrics"][region]["precision"] == pytest.approx(1.0)
        assert result["metrics"][region]["recall"] == pytest.approx(1.0)

    assert result["integration_gate"]["passed"] is True


def test_shape_mismatch_is_rejected():
    prediction = np.zeros((2, 2, 2), dtype=np.uint8)
    reference = np.zeros((3, 3, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="shape mismatch"):
        evaluate_arrays(prediction, reference)


def test_volume_gate_rejects_large_whole_tumor_error():
    reference = np.array([[[0, 1]]], dtype=np.uint8)
    prediction = np.array([[[2, 2]]], dtype=np.uint8)

    result = evaluate_arrays(prediction, reference)

    assert result["metrics"]["WT"]["relative_volume_error"] == pytest.approx(1.0)
    assert result["integration_gate"]["passed"] is False
