"""Banking77 loading, prompt formatting and answer parsing.

Banking77 (PolyAI) is 13,083 customer messages to a bank, each labelled with one
of 77 intents such as `card_arrival` or `exchange_rate`. The official split is
10,003 train and 3,080 test messages.

The model is asked to write the intent name. Training masks the prompt tokens so
the loss is only on the answer, and evaluation parses the generated text back to
one of the 77 names (anything else counts as wrong).
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass

DATASET = "PolyAI/banking77"
IGNORE_INDEX = -100  # label value that cross-entropy skips

PROMPT = "Classify the bank customer's message into one intent.\nMessage: {text}\nIntent:"


@dataclass(frozen=True)
class Example:
    text: str
    label: int


def load_banking77() -> tuple[list[Example], list[Example], list[str]]:
    """Return (train, test, label_names) for the official Banking77 split."""
    from datasets import load_dataset  # imported lazily so tests need no download

    try:
        ds = load_dataset(DATASET)
    except Exception:  # older script-based repos only load from the parquet branch
        ds = load_dataset(DATASET, revision="refs/convert/parquet")
    names = list(ds["train"].features["label"].names)
    to_examples = lambda split: [Example(r["text"].strip(), int(r["label"])) for r in ds[split]]
    return to_examples("train"), to_examples("test"), names


def stratified_sample(examples: list[Example], per_class: int, seed: int = 0) -> list[Example]:
    """Up to `per_class` examples of every label, chosen with a fixed seed, in shuffled order."""
    by_label: dict[int, list[Example]] = defaultdict(list)
    for ex in examples:
        by_label[ex.label].append(ex)
    rng = random.Random(seed)
    picked = []
    for label in sorted(by_label):
        group = by_label[label][:]
        rng.shuffle(group)
        picked.extend(group[:per_class])
    rng.shuffle(picked)
    return picked


def prompt_for(text: str) -> str:
    return PROMPT.format(text=text)


def build_training_ids(tokenizer, text: str, answer: str, max_len: int = 96) -> tuple[list[int], list[int]]:
    """Token ids for prompt + answer + EOS, and labels with the prompt masked out.

    Only the answer tokens (and EOS, so the model learns to stop) carry a loss.
    """
    prompt_ids = tokenizer(prompt_for(text), add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(" " + answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    prompt_ids = prompt_ids[: max(0, max_len - len(answer_ids))]  # never truncate the answer
    input_ids = prompt_ids + answer_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + answer_ids
    return input_ids, labels


def normalize_label(text: str) -> str:
    """'Card arrival.' -> 'card_arrival'. Uses only the first line of the output."""
    first = text.strip().splitlines()[0] if text.strip() else ""
    first = first.strip().strip("`'\"*").lower()
    first = re.sub(r"[\s\-]+", "_", first)
    return re.sub(r"[^a-z0-9_]", "", first).strip("_")


def parse_prediction(generated: str, label_names: list[str]) -> int | None:
    """Map generated text to a label index, or None if it is not one of the names.

    Both sides are normalised: two Banking77 names are not in normal form
    ('Refund_not_showing_up', 'reverted_card_payment?').
    """
    lookup = {normalize_label(name): i for i, name in enumerate(label_names)}
    return lookup.get(normalize_label(generated))
