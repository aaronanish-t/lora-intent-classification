"""LoRA fine-tuning with PEFT: the base model stays frozen and only small
low-rank matrices added to the attention projections are trained.

    python -m lora_intent.train --per-class 20 --epochs 2

Writes runs/<name>/: the adapter (adapter_model.safetensors, a few MB),
train.json (config, trainable-parameter count, time) and log.jsonl (loss).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass

import torch

from .data import IGNORE_INDEX, build_training_ids, load_banking77, stratified_sample
from .evaluate import DEFAULT_MODEL
from .paths import RUNS_DIR


@dataclass
class TrainConfig:
    name: str = "lora"
    model: str = DEFAULT_MODEL
    per_class: int = 20          # training examples per intent (77 intents)
    epochs: int = 2
    batch_size: int = 16
    lr: float = 2e-4
    warmup_frac: float = 0.05
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: str = "q_proj,k_proj,v_proj,o_proj"
    max_len: int = 96
    seed: int = 0


def collate(rows: list[tuple[list[int], list[int]]], pad_id: int) -> dict[str, torch.Tensor]:
    """Right-pad a batch. Padding gets attention 0 and label IGNORE_INDEX."""
    width = max(len(ids) for ids, _ in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    labels = torch.full((len(rows), width), IGNORE_INDEX, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, (x, y) in enumerate(rows):
        ids[i, :len(x)] = torch.tensor(x)
        labels[i, :len(y)] = torch.tensor(y)
        mask[i, :len(x)] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def answer_loss(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Cross-entropy on the answer tokens only, same value as `model(**batch).loss`.

    The standard forward pass projects every position onto the whole vocabulary
    (151,936 tokens for Qwen2.5): for a batch of 16 x 96 tokens that is ~1 GB of
    logits plus their gradient, although only ~8 positions per message have a
    label. Here the transformer runs as usual, but the output layer is applied
    only where there is a label, which cuts the memory and time of that layer
    by roughly 10x on this task.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
    targets = batch["labels"][:, 1:]          # position t predicts token t+1
    keep = targets != IGNORE_INDEX
    logits = base.lm_head(hidden[:, :-1][keep])
    return torch.nn.functional.cross_entropy(logits.float(), targets[keep])


def add_lora(model, cfg: TrainConfig):
    from peft import LoraConfig, get_peft_model

    lora = LoraConfig(r=cfg.rank, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout,
                      target_modules=cfg.target_modules.split(","), task_type="CAUSAL_LM")
    return get_peft_model(model, lora)


def lr_at(step: int, total: int, cfg: TrainConfig) -> float:
    warmup = max(1, int(cfg.warmup_frac * total))
    if step < warmup:
        return cfg.lr * (step + 1) / warmup
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def train(cfg: TrainConfig) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    run_dir = RUNS_DIR / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)

    train_set, _, names = load_banking77()
    subset = stratified_sample(train_set, cfg.per_class, cfg.seed)
    tok = AutoTokenizer.from_pretrained(cfg.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    rows = [build_training_ids(tok, e.text, names[e.label], cfg.max_len) for e in subset]

    model = add_lora(AutoModelForCausalLM.from_pretrained(cfg.model, dtype=torch.float32), cfg)
    model.print_trainable_parameters()
    trainable, total_params = model.get_nb_trainable_parameters()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(rows) / cfg.batch_size)
    total_steps = steps_per_epoch * cfg.epochs
    log = (run_dir / "log.jsonl").open("w", encoding="utf-8")
    model.train()
    t0, step = time.time(), 0
    for epoch in range(cfg.epochs):
        random.shuffle(rows)
        for i in range(0, len(rows), cfg.batch_size):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, cfg)
            loss = answer_loss(model, collate(rows[i:i + cfg.batch_size], pad_id))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 10 == 0 or step == total_steps:
                rec = {"step": step, "epoch": epoch + 1, "loss": round(loss.item(), 4),
                       "lr": opt.param_groups[0]["lr"], "elapsed": round(time.time() - t0, 1)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(f"step {step}/{total_steps} | loss {rec['loss']:.4f} | {rec['elapsed']:.0f}s", flush=True)
    log.close()

    model.save_pretrained(run_dir)
    summary = {**asdict(cfg), "train_examples": len(rows), "steps": total_steps,
               "trainable_params": trainable, "total_params": total_params,
               "trainable_pct": round(100 * trainable / total_params, 3),
               "train_seconds": round(time.time() - t0, 1), "final_loss": rec["loss"]}
    (run_dir / "train.json").write_text(json.dumps(summary, indent=2))
    return summary


def parse_args(argv=None) -> TrainConfig:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for field, default in asdict(TrainConfig()).items():
        ap.add_argument("--" + field.replace("_", "-"), type=type(default), default=default)
    return TrainConfig(**vars(ap.parse_args(argv)))


if __name__ == "__main__":
    print(json.dumps(train(parse_args()), indent=2))
