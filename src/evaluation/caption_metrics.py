
"""BLEU and ROUGE-L metrics for image caption evaluation."""

import math
from collections import Counter

from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer


def _get_ngrams(tokens, n):
    """Return counts of all n-grams in a token sequence."""
    return Counter(
        tuple(tokens[i:i + n])
        for i in range(len(tokens) - n + 1)
    )


def _closest_reference_length(candidate_length, reference_lengths):
    """Find the reference length closest to the candidate length."""
    return min(
        reference_lengths,
        key=lambda length: (
            abs(length - candidate_length),
            length,
        ),
    )


def calculate_bleu(candidate, references, max_n=4):
    """
    Calculate smoothed sentence-level BLEU.

    candidate: generated caption as a string or list of tokens.
    references: list of reference captions (strings or token lists).

    Returns a BLEU score between 0 and 1.
    """

    if isinstance(candidate, str):
        candidate = candidate.split()

    references = [
        ref.split() if isinstance(ref, str) else list(ref)
        for ref in references
    ]

    if not candidate or not references:
        return 0.0

    reference_lengths = [len(ref) for ref in references]

    closest_length = _closest_reference_length(
        len(candidate),
        reference_lengths,
    )

    # Brevity penalty discourages captions that are too short.
    if len(candidate) > closest_length:
        brevity_penalty = 1.0
    else:
        brevity_penalty = math.exp(
            1.0 - closest_length / len(candidate)
        )

    precisions = []

    for n in range(1, max_n + 1):
        candidate_ngrams = _get_ngrams(candidate, n)

        # Find the maximum reference count for each n-gram.
        max_reference_counts = Counter()

        for reference in references:
            reference_ngrams = _get_ngrams(reference, n)

            for ngram, count in reference_ngrams.items():
                max_reference_counts[ngram] = max(
                    max_reference_counts[ngram],
                    count,
                )

        clipped_count = sum(
            min(count, max_reference_counts[ngram])
            for ngram, count in candidate_ngrams.items()
        )

        total_count = sum(candidate_ngrams.values())

        if total_count == 0:
            precisions.append(0.0)
        else:
            # Add-one smoothing prevents zero precision
            # when a higher-order n-gram is missing.
            precisions.append(
                (clipped_count + 1) / (total_count + 1)
            )

    if any(precision == 0 for precision in precisions):
        return 0.0

    geometric_mean = math.exp(
        sum(math.log(p) for p in precisions) / max_n
    )

    return brevity_penalty * geometric_mean


def _lcs_length(sequence1, sequence2):
    """Calculate the longest common subsequence length."""
    previous = [0] * (len(sequence2) + 1)

    for token1 in sequence1:
        current = [0]

        for j, token2 in enumerate(sequence2, start=1):
            if token1 == token2:
                current.append(previous[j - 1] + 1)
            else:
                current.append(
                    max(previous[j], current[j - 1])
                )

        previous = current

    return previous[-1]


def calculate_rouge_l(candidate, references):
    """
    Calculate ROUGE-L using the best matching reference.

    Returns an F1 score between 0 and 1.
    """

    if isinstance(candidate, str):
        candidate = candidate.split()

    references = [
        ref.split() if isinstance(ref, str) else list(ref)
        for ref in references
    ]

    if not candidate or not references:
        return 0.0

    best_score = 0.0

    for reference in references:
        if not reference:
            continue

        lcs = _lcs_length(candidate, reference)

        precision = lcs / len(candidate)
        recall = lcs / len(reference)

        if precision + recall == 0:
            score = 0.0
        else:
            score = (
                2 * precision * recall
                / (precision + recall)
            )

        best_score = max(best_score, score)

    return best_score


def evaluate_captions(candidates, references):
    """
    Calculate sentence-level BLEU, corpus-level BLEU-1 to BLEU-4,
    and ROUGE-L using both the custom and rouge-score implementations.
    """

    if len(candidates) != len(references):
        raise ValueError(
            "Candidates and references must have equal lengths."
        )

    if not candidates:
        return {
            "BLEU": 0.0,
            "BLEU-1": 0.0,
            "BLEU-2": 0.0,
            "BLEU-3": 0.0,
            "BLEU-4": 0.0,
            "ROUGE-L": 0.0,
            "ROUGE-L (rouge-score)": 0.0,
        }

    bleu_scores = []
    rouge_scores = []

    tokenized_candidates = []
    tokenized_references = []

    rouge_evaluator = rouge_scorer.RougeScorer(
        ["rougeL"],
        use_stemmer=False,
    )

    independent_rouge_scores = []

    for candidate, image_references in zip(
        candidates,
        references,
    ):
        candidate_tokens = (
            candidate.split()
            if isinstance(candidate, str)
            else list(candidate)
        )

        reference_tokens = [
            ref.split() if isinstance(ref, str) else list(ref)
            for ref in image_references
        ]

        bleu_scores.append(
            calculate_bleu(candidate_tokens, reference_tokens)
        )

        rouge_scores.append(
            calculate_rouge_l(candidate_tokens, reference_tokens)
        )

        tokenized_candidates.append(candidate_tokens)

        # NLTK expects at least one reference per candidate.
        tokenized_references.append(
            reference_tokens if reference_tokens else [[]]
        )

        if reference_tokens and candidate_tokens:
            scores = [
                rouge_evaluator.score(
                    " ".join(ref),
                    " ".join(candidate_tokens),
                )["rougeL"].fmeasure
                for ref in reference_tokens
                if ref
            ]

            independent_rouge_scores.append(
                max(scores) if scores else 0.0
            )
        else:
            independent_rouge_scores.append(0.0)

    smoothing = SmoothingFunction().method1

    bleu_weights = {
        "BLEU-1": (1.0, 0.0, 0.0, 0.0),
        "BLEU-2": (0.5, 0.5, 0.0, 0.0),
        "BLEU-3": (1 / 3, 1 / 3, 1 / 3, 0.0),
        "BLEU-4": (0.25, 0.25, 0.25, 0.25),
    }

    metrics = {
        "BLEU": sum(bleu_scores) / len(bleu_scores),
        "ROUGE-L": sum(rouge_scores) / len(rouge_scores),
        "ROUGE-L (rouge-score)": (
            sum(independent_rouge_scores)
            / len(independent_rouge_scores)
        ),
    }

    for metric_name, weights in bleu_weights.items():
        metrics[metric_name] = corpus_bleu(
            tokenized_references,
            tokenized_candidates,
            weights=weights,
            smoothing_function=smoothing,
        )

    return metrics