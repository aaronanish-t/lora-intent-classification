"""Write the results section of README.md from results/*.json and runs/lora/train.json.

Everything between <!-- RESULTS:START --> and <!-- RESULTS:END --> is replaced,
so the numbers in the README are always the ones the scripts produced.

    python -m lora_intent.report
"""

from __future__ import annotations

import json
from pathlib import Path

from .paths import RESULTS_DIR, ROOT, RUNS_DIR

README = ROOT / "README.md"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"

# results file name -> (method, decoding)
ROWS = {
    "zero_shot": ("Qwen2.5-0.5B-Instruct, zero-shot (77 intents listed in the prompt)", "free"),
    "zero_shot_constrained": ("Qwen2.5-0.5B-Instruct, zero-shot (77 intents listed in the prompt)", "constrained"),
    "lora": ("Qwen2.5-0.5B-Instruct + LoRA", "free"),
    "lora_constrained": ("Qwen2.5-0.5B-Instruct + LoRA", "constrained"),
    "tfidf_20_per_intent": ("TF-IDF + logistic regression", "-"),
    "tfidf_full_train": ("TF-IDF + logistic regression, full training set", "-"),
}


def load_results(folder: Path = RESULTS_DIR) -> dict[str, dict]:
    out = {}
    for path in sorted(folder.glob("*.json")):
        res = json.loads(path.read_text(encoding="utf-8"))
        if res.get("test_set") == "full" and res["method"] in ROWS:
            out[res["method"]] = res
    return out


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def table(results: dict[str, dict], lora_train_examples: int) -> str:
    n_train = {"zero_shot": 0, "zero_shot_constrained": 0, "lora": lora_train_examples,
               "lora_constrained": lora_train_examples}
    lines = ["| method | decoding | training messages | accuracy | macro-F1 | invalid outputs |",
             "|---|---|---|---|---|---|"]
    for key, (label, decoding) in ROWS.items():
        if key not in results:
            continue
        r = results[key]
        n = r.get("train_examples", n_train.get(key, 0))
        lines.append(f"| {label} | {decoding} | {n:,} | **{pct(r['accuracy'])}** | {pct(r['macro_f1'])} "
                     f"| {pct(r['invalid_rate'])} |")
    return "\n".join(lines)


def build(results: dict[str, dict], train: dict) -> str:
    full_n = next((r["n"] for r in results.values()), 0)
    lora = results.get("lora", {})
    zs = results.get("zero_shot", {})
    return f"""{START}
All rows are scored on the full Banking77 test set ({full_n:,} messages, 77 intents).
*Free* decoding generates text and anything that is not an intent name counts as wrong;
*constrained* decoding can only produce one of the 77 names (see below).

{table(results, train['train_examples'])}

### The LoRA run

| | |
|---|---|
| base model | `{train['model']}` ({train['total_params'] / 1e6:.0f}M parameters, frozen) |
| trained parameters | {train['trainable_params']:,} (**{train['trainable_pct']}%** of the model), as printed by PEFT |
| LoRA | rank {train['rank']}, alpha {train['alpha']}, dropout {train['dropout']}, on `{train['target_modules']}` |
| data | {train['train_examples']:,} messages ({train['per_class']} per intent), {train['epochs']} epochs, batch {train['batch_size']}, lr {train['lr']} |
| training time | {train['train_seconds'] / 60:.0f} min on a laptop CPU (Intel i5-1235U, no GPU) |
| final training loss | {train['final_loss']} |
| inference, LoRA | {lora.get('ms_per_message', '?')} ms per message (batch 16, short prompt) |
| inference, zero-shot | {zs.get('ms_per_message', '?')} ms per message (one at a time, 77-name prefix cached) |
{END}"""


def main() -> None:
    train = json.loads((RUNS_DIR / "lora" / "train.json").read_text(encoding="utf-8"))
    text = README.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit("README.md is missing the RESULTS markers")
    pre, _, rest = text.partition(START)
    _, _, post = rest.partition(END)
    README.write_text(pre + build(load_results(), train) + post, encoding="utf-8")
    print(f"updated {README}")


if __name__ == "__main__":
    main()
