import pytest

from lora_intent.metrics import score


def test_perfect_predictions():
    s = score([0, 1, 2], [0, 1, 2], n_labels=3)
    assert s["accuracy"] == 1.0 and s["macro_f1"] == 1.0 and s["invalid_rate"] == 0.0


def test_invalid_outputs_count_as_wrong():
    s = score([0, 1, 2, 2], [0, None, 2, None], n_labels=3)
    assert s["accuracy"] == 0.5
    assert s["invalid_rate"] == 0.5
    assert s["n"] == 4


def test_length_mismatch_and_empty_input_raise():
    with pytest.raises(ValueError):
        score([0, 1], [0], n_labels=2)
    with pytest.raises(ValueError):
        score([], [], n_labels=2)
