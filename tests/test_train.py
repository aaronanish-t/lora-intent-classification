"""LoRA wiring, checked on a tiny randomly initialised Llama so no download is needed."""

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from lora_intent.data import IGNORE_INDEX
from lora_intent.train import TrainConfig, add_lora, answer_loss, collate, lr_at


def tiny_model():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64)
    return LlamaForCausalLM(cfg)


def test_collate_pads_on_the_right_and_ignores_padding():
    batch = collate([([5, 6, 7], [IGNORE_INDEX, 6, 7]), ([8], [8])], pad_id=0)
    assert batch["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert batch["labels"].tolist() == [[IGNORE_INDEX, 6, 7], [8, IGNORE_INDEX, IGNORE_INDEX]]


def test_only_the_lora_matrices_are_trainable():
    model = add_lora(tiny_model(), TrainConfig(rank=4, alpha=8))
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    n_trainable, n_total = model.get_nb_trainable_parameters()
    assert 0 < n_trainable < 0.2 * n_total


def test_lora_starts_as_the_base_model_and_training_changes_only_the_adapter():
    torch.manual_seed(0)
    base = tiny_model()
    x = torch.randint(2, 64, (4, 12))
    with torch.no_grad():
        before = base(input_ids=x).logits.clone()
    frozen = {n: p.detach().clone() for n, p in base.named_parameters()}

    model = add_lora(base, TrainConfig(rank=4, alpha=8, dropout=0.0))
    with torch.no_grad():  # B is zero-initialised, so the adapter adds nothing yet
        assert torch.allclose(model(input_ids=x).logits, before, atol=1e-5)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    batch = {"input_ids": x, "attention_mask": torch.ones_like(x), "labels": x}
    first = model(**batch).loss.item()
    for _ in range(30):
        loss = model(**batch).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first  # it learns
    for n, p in model.base_model.model.named_parameters():
        if "lora_" not in n:
            key = n.replace("base_layer.", "")
            assert torch.equal(p, frozen[key]), f"{n} changed"


def test_answer_loss_equals_the_standard_loss():
    model = add_lora(tiny_model(), TrainConfig(rank=4, alpha=8, dropout=0.0)).eval()
    rows = [([5, 6, 7, 8, 9], [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 8, 9]),
            ([10, 11, 12], [IGNORE_INDEX, 11, 12])]
    batch = collate(rows, pad_id=0)
    with torch.no_grad():
        assert torch.allclose(answer_loss(model, batch), model(**batch).loss, atol=1e-5)


def test_learning_rate_warms_up_then_decays_to_zero():
    cfg = TrainConfig(lr=1e-3, warmup_frac=0.1)
    assert lr_at(0, 100, cfg) < lr_at(9, 100, cfg) <= cfg.lr
    assert lr_at(50, 100, cfg) < cfg.lr
    assert lr_at(100, 100, cfg) < 1e-9
