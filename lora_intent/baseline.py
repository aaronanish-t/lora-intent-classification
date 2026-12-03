"""Classic baseline: TF-IDF word and character n-grams + logistic regression.

Trained twice, on the full training set and on the same subset the LoRA model
sees, so the comparison with fine-tuning is fair on data as well as on method.
Both are scored on the full test set.

    python -m lora_intent.baseline --per-class 20
"""

from __future__ import annotations

import argparse
import json
import time

from .data import load_banking77, stratified_sample
from .metrics import score
from .paths import RESULTS_DIR


def fit(train):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, make_pipeline

    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
    ])
    clf = make_pipeline(features, LogisticRegression(C=10, max_iter=2000))
    clf.fit([e.text for e in train], [e.label for e in train])
    return clf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-class", type=int, default=20, help="training subset size used by the LoRA run")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train, test, names = load_banking77()
    RESULTS_DIR.mkdir(exist_ok=True)
    for tag, data in (("tfidf_full_train", train),
                      (f"tfidf_{args.per_class}_per_intent", stratified_sample(train, args.per_class, args.seed))):
        t0 = time.time()
        clf = fit(data)
        fit_seconds = round(time.time() - t0, 1)
        preds = clf.predict([e.text for e in test]).tolist()
        res = {"method": tag, "test_set": "full", "train_examples": len(data), "fit_seconds": fit_seconds,
               **score([e.label for e in test], preds, len(names))}
        (RESULTS_DIR / f"{tag}.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res))


if __name__ == "__main__":
    main()
