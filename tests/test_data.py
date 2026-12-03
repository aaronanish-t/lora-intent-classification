from collections import Counter

from lora_intent.data import (IGNORE_INDEX, Example, build_training_ids, normalize_label,
                              parse_prediction, prompt_for, stratified_sample)

NAMES = ["card_arrival", "exchange_rate", "top_up_failed"]


def make_examples(per_label: int = 10) -> list[Example]:
    return [Example(f"message {label}-{i}", label) for label in range(3) for i in range(per_label)]


def test_stratified_sample_takes_the_same_number_per_label():
    picked = stratified_sample(make_examples(), per_class=4, seed=0)
    assert Counter(e.label for e in picked) == {0: 4, 1: 4, 2: 4}


def test_stratified_sample_is_deterministic_and_seed_dependent():
    data = make_examples()
    assert stratified_sample(data, 4, seed=0) == stratified_sample(data, 4, seed=0)
    assert stratified_sample(data, 4, seed=0) != stratified_sample(data, 4, seed=1)


def test_stratified_sample_keeps_small_classes_whole():
    data = make_examples(2)
    assert len(stratified_sample(data, per_class=5)) == 6


def test_training_ids_mask_the_prompt_and_keep_the_answer(tok):
    ids, labels = build_training_ids(tok, "where is my card", "card_arrival")
    n_prompt = len(tok(prompt_for("where is my card"))["input_ids"])
    assert len(ids) == len(labels)
    assert labels[:n_prompt] == [IGNORE_INDEX] * n_prompt
    assert labels[n_prompt:] == ids[n_prompt:]
    assert ids[-1] == tok.eos_token_id  # the model learns to stop


def test_long_prompts_are_cut_but_the_answer_never_is(tok):
    ids, labels = build_training_ids(tok, "word " * 500, "card_arrival", max_len=20)
    assert len(ids) == 20
    answer = [x for x in labels if x != IGNORE_INDEX]
    assert answer == tok(" card_arrival")["input_ids"] + [tok.eos_token_id]


def test_normalize_label_handles_model_formatting():
    assert normalize_label("card_arrival") == "card_arrival"
    assert normalize_label(" Card arrival.\nBecause the card...") == "card_arrival"
    assert normalize_label("`top-up failed`") == "top_up_failed"
    assert normalize_label("") == ""


def test_parse_prediction_rejects_anything_that_is_not_an_intent():
    assert parse_prediction(" exchange_rate", NAMES) == 1
    assert parse_prediction("Exchange rate", NAMES) == 1
    assert parse_prediction("exchange", NAMES) is None
    assert parse_prediction("I think it is exchange_rate", NAMES) is None


def test_parse_prediction_matches_labels_that_are_not_in_normal_form():
    # Banking77 has two such names: 'Refund_not_showing_up' and 'reverted_card_payment?'
    names = ["card_arrival", "Refund_not_showing_up", "reverted_card_payment?"]
    assert parse_prediction(" Refund_not_showing_up", names) == 1
    assert parse_prediction("refund_not_showing_up", names) == 1
    assert parse_prediction("reverted_card_payment?", names) == 2
    assert parse_prediction("reverted_card_payment", names) == 2
