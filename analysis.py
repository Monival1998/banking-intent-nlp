"""Intent classification for retail-banking customer messages (BANKING77).

Models are compared with 5-fold cross-validation on the training set.
The test set is used once, for the selected model only.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SEED = 42


def features():
    """Word uni/bi-grams plus character n-grams (robust to typos)."""
    return make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True),
    )


MODELS = {
    "Naive Bayes": MultinomialNB(alpha=0.1),
    "Logistic regression": LogisticRegression(C=10, max_iter=2000),
    "Linear SVM": LinearSVC(C=0.5),
    "Random forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
}


def top_terms(train, n=6):
    """Most characteristic words per intent (mean TF-IDF within the class)."""
    vec = TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True)
    x = vec.fit_transform(train.text)
    vocab = vec.get_feature_names_out()
    rows = []
    for label in sorted(train.category.unique()):
        mean = np.asarray(x[(train.category == label).to_numpy()].mean(axis=0)).ravel()
        rows.append({"intent": label, "top_terms": ", ".join(vocab[mean.argsort()[::-1][:n]])})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    rows = []
    for name, clf in MODELS.items():
        scores = cross_validate(
            make_pipeline(features(), clf), train.text, train.category,
            cv=cv, scoring=["accuracy", "f1_macro"],
        )
        rows.append({
            "model": name,
            "cv_accuracy": scores["test_accuracy"].mean(),
            "cv_macro_f1": scores["test_f1_macro"].mean(),
            "cv_macro_f1_std": scores["test_f1_macro"].std(),
        })
        print(rows[-1], flush=True)
    comparison = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False)
    comparison.to_csv(OUT / "model_comparison.csv", index=False)

    # Logistic regression gives probabilities, needed for the triage rule below.
    final = make_pipeline(features(), MODELS["Logistic regression"])

    # Choose the confidence threshold on out-of-fold training predictions.
    oof = cross_val_predict(final, train.text, train.category, cv=cv, method="predict_proba")
    classes = np.unique(train.category)
    oof_conf = oof.max(axis=1)
    oof_ok = classes[oof.argmax(axis=1)] == train.category.to_numpy()
    threshold = next(
        t for t in np.linspace(0, 0.99, 100) if oof_ok[oof_conf >= t].mean() >= 0.97
    )

    final.fit(train.text, train.category)
    proba = final.predict_proba(test.text)
    pred = final.classes_[proba.argmax(axis=1)]
    auto = proba.max(axis=1) >= threshold
    correct = pred == test.category.to_numpy()
    summary = {
        "test_accuracy": accuracy_score(test.category, pred),
        "test_macro_f1": f1_score(test.category, pred, average="macro"),
        "confidence_threshold": threshold,
        "share_auto_routed": auto.mean(),
        "accuracy_auto_routed": correct[auto].mean(),
        "accuracy_sent_to_agent": correct[~auto].mean(),
    }
    pd.Series(summary).to_csv(OUT / "test_summary.csv", header=["value"])
    print(summary)

    cm = confusion_matrix(test.category, pred, labels=final.classes_)
    np.fill_diagonal(cm, 0)
    pairs = [
        {"true": final.classes_[i], "predicted": final.classes_[j], "errors": int(cm[i, j])}
        for i, j in zip(*np.unravel_index(np.argsort(cm, axis=None)[::-1][:10], cm.shape))
    ]
    pd.DataFrame(pairs).to_csv(OUT / "top_confusions.csv", index=False)
    top_terms(train).to_csv(OUT / "top_terms_by_intent.csv", index=False)

    grid = np.linspace(0, 0.95, 96)
    conf = proba.max(axis=1)
    plt.figure(figsize=(7, 4))
    plt.plot(grid, [(conf >= t).mean() for t in grid], label="Share routed automatically")
    plt.plot(grid, [correct[conf >= t].mean() for t in grid], label="Accuracy on routed messages")
    plt.axvline(threshold, color="grey", ls="--", label="Threshold chosen on training data")
    plt.xlabel("Confidence threshold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "triage_tradeoff.png", dpi=150)


if __name__ == "__main__":
    main()
