import pytest

from src.evaluation.caption_metrics import (
    calculate_bleu,
    calculate_rouge_l,
    evaluate_captions,
)


def test_perfect_caption_metrics():
    candidates = ["a small red bird"]
    references = [["a small red bird", "a red bird"]]

    metrics = evaluate_captions(candidates, references)

    assert metrics["BLEU"] == pytest.approx(1.0)
    assert metrics["BLEU-1"] == pytest.approx(1.0)
    assert metrics["BLEU-2"] == pytest.approx(1.0)
    assert metrics["BLEU-3"] == pytest.approx(1.0)
    assert metrics["BLEU-4"] == pytest.approx(1.0)
    assert metrics["ROUGE-L"] == pytest.approx(1.0)
    assert metrics["ROUGE-L (rouge-score)"] == pytest.approx(1.0)


def test_bleu_scores_are_between_zero_and_one():
    candidates = ["a bird with long wings"]
    references = [["a bird has long wings"]]

    metrics = evaluate_captions(candidates, references)

    for key in ["BLEU", "BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4"]:
        assert 0.0 <= metrics[key] <= 1.0


def test_rouge_implementations_agree():
    candidates = ["a small bird with red wings"]
    references = [["a small bird has red wings"]]

    metrics = evaluate_captions(candidates, references)

    assert metrics["ROUGE-L"] == pytest.approx(
        metrics["ROUGE-L (rouge-score)"],
        abs=1e-6,
    )


def test_empty_inputs():
    metrics = evaluate_captions([], [])

    assert all(value == 0.0 for value in metrics.values())


def test_mismatched_lengths_raise_error():
    with pytest.raises(ValueError):
        evaluate_captions(
            ["a bird"],
            [],
        )


def test_individual_metrics_handle_empty_candidate():
    assert calculate_bleu("", ["a bird"]) == 0.0
    assert calculate_rouge_l("", ["a bird"]) == 0.0