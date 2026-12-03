# LoRA fine-tuning for intent classification, on a laptop CPU

[![tests](https://github.com/aaronanish-t/lora-intent-classification/actions/workflows/tests.yml/badge.svg)](https://github.com/aaronanish-t/lora-intent-classification/actions/workflows/tests.yml)

Fine-tune **Qwen2.5-0.5B-Instruct** with **LoRA** (via Hugging Face PEFT) to route bank customer
messages to one of **77 intents** ([Banking77](https://huggingface.co/datasets/PolyAI/banking77)),
using only 20 labelled messages per intent. Then measure it honestly: the same model before
fine-tuning, and a classic TF-IDF + logistic regression baseline trained on the same messages,
all scored on the same test messages with the same metric.

Everything here ran on a laptop CPU (Intel i5-1235U, no GPU). The numbers below are produced by
the scripts and written into this README by `python -m lora_intent.report`.

## Results

<!-- RESULTS:START -->
All rows are scored on the full Banking77 test set (3,080 messages, 77 intents).
*Free* decoding generates text and anything that is not an intent name counts as wrong;
*constrained* decoding can only produce one of the 77 names (see below).

| method | decoding | training messages | accuracy | macro-F1 | invalid outputs |
|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct, zero-shot (77 intents listed in the prompt) | free | 0 | **19.6%** | 19.6% | 41.5% |
| Qwen2.5-0.5B-Instruct, zero-shot (77 intents listed in the prompt) | constrained | 0 | **26.6%** | 24.1% | 0.0% |
| Qwen2.5-0.5B-Instruct + LoRA | free | 1,540 | **56.8%** | 60.2% | 15.4% |
| Qwen2.5-0.5B-Instruct + LoRA | constrained | 1,540 | **59.8%** | 59.3% | 0.0% |
| TF-IDF + logistic regression | - | 1,540 | **82.5%** | 82.5% | 0.0% |
| TF-IDF + logistic regression, full training set | - | 10,003 | **91.3%** | 91.4% | 0.0% |

### The LoRA run

| | |
|---|---|
| base model | `Qwen/Qwen2.5-0.5B-Instruct` (496M parameters, frozen) |
| trained parameters | 2,162,688 (**0.436%** of the model), as printed by PEFT |
| LoRA | rank 16, alpha 32, dropout 0.05, on `q_proj,k_proj,v_proj,o_proj` |
| data | 1,540 messages (20 per intent), 2 epochs, batch 16, lr 0.0002 |
| training time | 44 min on a laptop CPU (Intel i5-1235U, no GPU) |
| final training loss | 0.4914 |
| inference, LoRA | 434.4 ms per message (batch 16, short prompt) |
| inference, zero-shot | 1110.6 ms per message (one at a time, 77-name prefix cached) |
<!-- RESULTS:END -->

### What the numbers say

- **LoRA works, and cheaply.** Training 0.436% of the weights for 44 minutes on a CPU takes the
  same model from 26.6% to 59.8% (constrained decoding), and cuts invalid answers from 41.5% to
  15.4% (free decoding).
- **Constrained decoding helps both models**: +7.0 points zero-shot and +3.0 points after LoRA.
  Many free-decoding errors are near-miss names that are not labels at all (`card_not_arrival`);
  the prefix tree forces a real name, which is sometimes the right one.
- **It still loses to a linear model.** TF-IDF + logistic regression on the same 1,540 messages
  reaches 82.5%. With 20 examples per intent and two epochs, a 0.5B generative model is not the
  right tool for a 77-way, keyword-heavy task; this repo reports that rather than hiding it. The
  likely levers are more data per intent, more epochs, or a classification head instead of
  generation; none of these were run here.

## What LoRA does here

A full fine-tune would update all ~500M weights of the model. LoRA freezes them and adds, next to
each attention projection (`q_proj`, `k_proj`, `v_proj`, `o_proj`), a pair of small matrices
`B·A` of rank 16. Only those are trained, so the model's output becomes
`W·x + (alpha/r)·B·A·x`. `B` starts at zero, so training begins from exactly the base model
(`tests/test_train.py` checks this, and that the frozen weights never change).

The task is framed as text generation: the model reads

```
Classify the bank customer's message into one intent.
Message: I am still waiting on my card?
Intent:
```

and must write ` card_arrival` followed by end-of-sequence. The loss is computed only on the
answer tokens: the prompt is masked with `-100`, so the model is not trained to reproduce the
question. At test time the output is greedy, normalised (`"Card arrival."` becomes
`card_arrival`) and must match one of the 77 names; anything else counts as wrong and is
reported as an invalid output.

## Two decoding modes

A generative classifier can answer with something that is not a label at all (`link_my_card`
instead of `card_linking`). Each model is therefore scored twice:

- **free**: plain greedy generation; an invalid name counts as wrong.
- **constrained**: at every step only tokens that continue one of the 77 names (then
  end-of-sequence) are allowed. The names' token ids are stored in a prefix tree, and Hugging
  Face's `prefix_allowed_tokens_fn` masks everything else. The model still chooses; it just cannot
  leave the label set, so the invalid rate is 0 by construction.

The gap between the two rows shows how much of the error is "didn't learn the label names" versus
"picked the wrong intent".

## How it is measured

- **Same test messages for every row.** The full Banking77 test split (3,080 messages). The
  zero-shot prompt lists all 77 intent names (about 400 tokens) before the message. That part is
  identical for every message, so its keys and values are computed once and reused, and each
  message only processes its own tokens (`generate_ids_shared_prefix`; a test checks that the
  output equals plain generation). This makes zero-shot on the full test set affordable on a CPU.
- **Same training messages.** The LoRA model and the main TF-IDF baseline both see the same
  1,540 messages (20 per intent, stratified, seed 0). A TF-IDF model trained on all 10,003 messages
  is shown as a reference point.
- **Metrics.** Accuracy, macro-F1 (each intent weighted equally) and the share of outputs that
  were not a valid intent name.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install -r requirements.txt

python -m lora_intent.baseline                                  # TF-IDF baselines, about 1 min
python -m lora_intent.evaluate --mode zero_shot --name zero_shot
python -m lora_intent.evaluate --mode zero_shot --constrained --name zero_shot_constrained
python -m lora_intent.train                                     # LoRA, 20 messages per intent, 2 epochs
python -m lora_intent.evaluate --mode lora --adapter runs/lora --name lora
python -m lora_intent.evaluate --mode lora --adapter runs/lora --constrained --name lora_constrained
python -m lora_intent.report                                    # writes the tables above
```

Every option has a flag (`python -m lora_intent.train --help`): `--model`, `--per-class`,
`--epochs`, `--rank`, `--alpha`, `--target-modules`, and so on. On a GPU the same commands run
unchanged, much faster.

Tests (no downloads: they use a tiny randomly initialised Llama and a fake tokenizer):

```bash
pytest
```

## Layout

```
lora_intent/
  data.py       Banking77 loading, stratified sampling, prompt, loss masking, output parsing
  baseline.py   TF-IDF + logistic regression baselines
  train.py      LoRA fine-tuning loop (PEFT), writes runs/lora/
  evaluate.py   greedy generation (free or constrained), prefix caching, scoring
  metrics.py    accuracy, macro-F1, invalid-output rate
  report.py     fills the results section of this README
results/        one JSON file per evaluation, with every model output so scores can be re-checked
runs/lora/      train.json and log.jsonl (the adapter weights are not committed)
tests/
```

## Limits

- One run per setting with one seed; differences of a point or two are within noise.
- Inference times were measured on a busy laptop and are only comparable within this table.
- 20 messages per intent and 2 epochs were chosen to fit a CPU budget, not tuned.
- Banking77 is English and single-label; real routing traffic is messier.

## License

[MIT](LICENSE)
