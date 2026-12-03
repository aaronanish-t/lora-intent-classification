"""Score a model on the Banking77 test set by generating the intent name.

    python -m lora_intent.evaluate --mode zero_shot             # base model, intents listed in the prompt
    python -m lora_intent.evaluate --mode lora --adapter runs/lora   # base model + trained adapter

Zero-shot gets the full list of 77 intent names in its prompt (it could not
know them otherwise). The LoRA model gets only the short training prompt: the
names are in its weights. Output is greedy, and anything that is not exactly an
intent name after normalisation counts as wrong.
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from .data import load_banking77, parse_prediction, prompt_for, stratified_sample
from .metrics import score
from .paths import RESULTS_DIR

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def test_messages(test, per_class: int | None, seed: int = 0):
    """The full test set, or a fixed stratified subset of it (same seed for every method)."""
    return stratified_sample(test, per_class, seed) if per_class else test


def zero_shot_prompt(tokenizer, text: str, names: list[str]) -> str:
    messages = [
        {"role": "system", "content": "You label bank customer messages. Reply with exactly one intent name "
                                      "from this list and nothing else:\n" + "\n".join(names)},
        {"role": "user", "content": text},
    ]
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def load(model_id: str, adapter: str | None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # generation continues from the right edge
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return tok, model.eval()


def label_trie(tok, names: list[str], prefix: str) -> dict:
    """Prefix tree of the token ids of every `prefix + name + EOS`."""
    trie: dict = {}
    for name in names:
        node = trie
        for t in tok(prefix + name, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]:
            node = node.setdefault(t, {})
    return trie


def trie_constraint(trie: dict, prompt_len: int, eos: int):
    """For generate(prefix_allowed_tokens_fn=...): only tokens that continue some label name.

    With left padding every prompt in the batch ends at `prompt_len`, so the
    generated part of a row is input_ids[prompt_len:].
    """
    def allowed(batch_id: int, input_ids: torch.Tensor) -> list[int]:
        node = trie
        for t in input_ids[prompt_len:].tolist():
            node = node.get(t)
            if node is None:          # finished (EOS then padding): nothing left to choose
                return [eos]
        return list(node) or [eos]
    return allowed


@torch.inference_mode()
def generate_ids_shared_prefix(model, prefix: list[int], prompts: list[list[int]], max_new_tokens: int,
                               eos: int, pad: int, trie: dict | None = None) -> list[list[int]]:
    """Generate for prompts that all start with `prefix`, computing the prefix only once.

    The zero-shot prompt is ~700 tokens of instructions and intent names, the
    same for every message, followed by the message itself. The keys and values
    of that shared part are cached once and copied for each message, so each
    generation only processes the message tokens. The output is the same as
    generating from the full prompt (tested).
    """
    import copy

    from transformers import DynamicCache

    for p in prompts:
        if p[:len(prefix)] != prefix:
            raise ValueError("every prompt must start with the shared prefix tokens")
    cache = DynamicCache()
    model(input_ids=torch.tensor([prefix]), past_key_values=cache, use_cache=True)
    outs = []
    for i, p in enumerate(prompts):
        ids = torch.tensor([p])
        constraint = trie_constraint(trie, len(p), eos) if trie else None
        gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                             cache=copy.deepcopy(cache), max_new_tokens=max_new_tokens,
                             do_sample=False, eos_token_id=eos, pad_token_id=pad,
                             prefix_allowed_tokens_fn=constraint)
        outs.append(gen[0, len(p):].tolist())
        if i % 200 == 0:
            print(f"  {i + 1}/{len(prompts)}", flush=True)
    return outs


def shared_prefix_text(prompts: list[str]) -> str:
    """The longest common prefix of the prompts, cut after the last chat marker so tokens line up."""
    import os

    common = os.path.commonprefix(prompts)
    cut = common.rfind("<|im_start|>")
    return common[:cut + len("<|im_start|>")] if cut >= 0 else ""


@torch.inference_mode()
def generate(tok, model, prompts: list[str], batch_size: int, max_new_tokens: int,
             trie: dict | None = None) -> list[str]:
    outs = []
    for i in range(0, len(prompts), batch_size):
        batch = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False)
        constraint = trie_constraint(trie, batch["input_ids"].shape[1], tok.eos_token_id) if trie else None
        gen = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                             prefix_allowed_tokens_fn=constraint)
        outs.extend(tok.batch_decode(gen[:, batch["input_ids"].shape[1]:], skip_special_tokens=True))
        if (i // batch_size) % 20 == 0:
            print(f"  {min(i + batch_size, len(prompts))}/{len(prompts)}", flush=True)
    return outs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["zero_shot", "lora"], required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", help="trained LoRA adapter directory (lora mode)")
    ap.add_argument("--test-per-class", type=int, help="score a fixed subset: N test messages per intent")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=20)
    ap.add_argument("--constrained", action="store_true",
                    help="decode only valid intent names (prefix-tree constraint), so no output is invalid")
    ap.add_argument("--name", help="results file name (default: the mode)")
    args = ap.parse_args()
    if args.mode == "lora" and not args.adapter:
        ap.error("--mode lora needs --adapter")

    _, test, names = load_banking77()
    test = test_messages(test, args.test_per_class)
    tok, model = load(args.model, args.adapter if args.mode == "lora" else None)
    if args.mode == "zero_shot":
        prompts = [zero_shot_prompt(tok, e.text, names) for e in test]
    else:
        prompts = [prompt_for(e.text) for e in test]
    # the LoRA model was trained to answer " <name><eos>"; the chat model answers "<name><eos>"
    trie = label_trie(tok, names, prefix=" " if args.mode == "lora" else "") if args.constrained else None

    t0 = time.time()
    prefix = shared_prefix_text(prompts) if args.mode == "zero_shot" else ""
    if prefix:   # one message at a time on top of the cached instructions (much faster for long prompts)
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
        ids = generate_ids_shared_prefix(model, enc(prefix), [enc(p) for p in prompts], args.max_new_tokens,
                                         tok.eos_token_id, tok.pad_token_id, trie)
        outputs = tok.batch_decode(ids, skip_special_tokens=True)
    else:
        outputs = generate(tok, model, prompts, args.batch_size, args.max_new_tokens, trie)
    seconds = time.time() - t0
    preds = [parse_prediction(o, names) for o in outputs]
    res = {"method": args.name or args.mode, "model": args.model, "adapter": args.adapter,
           "test_set": f"{args.test_per_class}_per_intent" if args.test_per_class else "full",
           "constrained": args.constrained,
           **score([e.label for e in test], preds, len(names)),
           "seconds": round(seconds, 1), "ms_per_message": round(1000 * seconds / len(test), 1),
           "examples": [{"text": e.text, "gold": names[e.label], "output": o.strip()}
                        for e, o in list(zip(test, outputs))[:15]],
           "outputs": [o.strip() for o in outputs]}     # every output, so scoring can be re-checked
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{res['method']}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k not in ("examples", "outputs")}))


if __name__ == "__main__":
    main()
