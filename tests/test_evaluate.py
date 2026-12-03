import torch

from lora_intent.data import Example
from lora_intent.evaluate import generate_ids_shared_prefix, label_trie, trie_constraint, zero_shot_prompt
from lora_intent.evaluate import test_messages as pick_test_messages

NAMES = ["card_arrival", "exchange_rate", "top_up_failed"]


def test_label_trie_spells_every_label_then_eos(tok):
    names = ["card arrival", "card fee", "top up"]       # FakeTokenizer splits on spaces
    trie = label_trie(tok, names, prefix="")
    card = tok("card")["input_ids"][0]
    assert set(trie) == {card, tok("top")["input_ids"][0]}
    assert set(trie[card]) == {tok("arrival")["input_ids"][0], tok("fee")["input_ids"][0]}
    assert trie[card][tok("fee")["input_ids"][0]] == {tok.eos_token_id: {}}


def test_shared_prefix_cache_gives_the_same_tokens_as_plain_generation():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=2, num_key_value_heads=2,
                                         max_position_embeddings=64)).eval()
    prefix = [3, 9, 4, 22, 17, 5]
    prompts = [prefix + [40, 41], prefix + [7], prefix + [12, 13, 14]]
    cached = generate_ids_shared_prefix(model, prefix, prompts, max_new_tokens=5, eos=1, pad=0)
    for p, got in zip(prompts, cached):
        ids = torch.tensor([p])
        plain = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=5,
                               do_sample=False, eos_token_id=1, pad_token_id=0)[0, len(p):].tolist()
        assert got == plain


def test_shared_prefix_rejects_prompts_without_the_prefix():
    import pytest

    with pytest.raises(ValueError):
        generate_ids_shared_prefix(None, [1, 2], [[1, 3]], max_new_tokens=1, eos=1, pad=0)


def test_trie_constraint_only_allows_label_continuations(tok):
    names = ["card arrival", "card fee", "top up"]
    trie = label_trie(tok, names, prefix="")
    prompt = torch.tensor([7, 8, 9])
    allowed = trie_constraint(trie, prompt_len=3, eos=tok.eos_token_id)
    card, fee = tok("card")["input_ids"][0], tok("fee")["input_ids"][0]
    assert sorted(allowed(0, prompt)) == sorted(trie)                              # first token
    assert sorted(allowed(0, torch.cat([prompt, torch.tensor([card])]))) == sorted(trie[card])
    assert allowed(0, torch.cat([prompt, torch.tensor([card, fee])])) == [tok.eos_token_id]
    assert allowed(0, torch.cat([prompt, torch.tensor([999])])) == [tok.eos_token_id]  # off the trie


def test_zero_shot_prompt_lists_every_intent_and_the_message(tok):
    prompt = zero_shot_prompt(tok, "my card has not arrived", NAMES)
    assert all(name in prompt for name in NAMES)
    assert "my card has not arrived" in prompt
    assert prompt.endswith("<assistant>")


def test_test_subset_is_stratified_and_full_set_is_untouched():
    data = [Example(f"m{i}", i % 3) for i in range(30)]
    assert pick_test_messages(data, None) is data
    subset = pick_test_messages(data, 2)
    assert len(subset) == 6 and sorted(e.label for e in subset) == [0, 0, 1, 1, 2, 2]
