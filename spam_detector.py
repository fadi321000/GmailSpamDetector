from collections import Counter
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

TOKEN_PATTERN = r"[a-z0-9]+|[£$!]"  # Keeps words, numbers, currency signs, and "!"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")


def tokenize(text: str) -> list[str]:
    """Lowercase and extract clean tokens suitable for spam detection."""
    return re.findall(TOKEN_PATTERN, str(text).lower())


def load_dataset() -> pd.DataFrame:
    """Load either UCI SMSSpamCollection (TSV) or Kaggle spam.csv."""
    tsv_path = os.path.join(DATA_DIR, "SMSSpamCollection")
    csv_path = os.path.join(DATA_DIR, "spam.csv")

    if os.path.exists(tsv_path):
        df = pd.read_csv(
            tsv_path,
            sep="\t",
            header=None,
            names=["label", "message"],
            encoding="utf-8",
        )
    elif os.path.exists(csv_path):
        raw = pd.read_csv(csv_path, encoding="latin-1")
        df = raw[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})
    else:
        raise FileNotFoundError(
            f"Dataset not found in {DATA_DIR}. "
            "Place 'SMSSpamCollection' or 'spam.csv' inside the data folder."
        )

    df = df.dropna(subset=["label", "message"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(["ham", "spam"])]
    df["target"] = df["label"].map({"ham": 0, "spam": 1}).astype(int)
    return df.reset_index(drop=True)


class NaiveBayesSpamFilter:
    """Multinomial Naive Bayes implemented from scratch with NumPy."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.word_to_idx: dict[str, int] = {}
        self.log_prior: dict[int, float] = {}
        self.log_likelihood: dict[int, np.ndarray] = {}

    def fit(self, texts, labels) -> None:
        tokenized_docs = [tokenize(t) for t in texts]
        labels = np.asarray(labels, dtype=int)
        n_docs = len(labels)

        # Build vocabulary from training data ONLY (prevents test leakage)
        vocab = sorted({tok for doc in tokenized_docs for tok in doc})
        self.word_to_idx = {word: i for i, word in enumerate(vocab)}
        vocab_size = len(vocab)

        counts = {
            0: np.zeros(vocab_size, dtype=np.float64),
            1: np.zeros(vocab_size, dtype=np.float64),
        }

        for doc, y in zip(tokenized_docs, labels):
            for tok in doc:
                counts[int(y)][self.word_to_idx[tok]] += 1.0

        for cls in (0, 1):
            cls_docs = int(np.sum(labels == cls))
            self.log_prior[cls] = float(np.log(cls_docs / n_docs))

            total_words = counts[cls].sum()
            # Laplace smoothing prevents log(0) for words absent from one class
            probs = (counts[cls] + self.alpha) / (
                total_words + self.alpha * vocab_size
            )
            self.log_likelihood[cls] = np.log(probs)

    def score_one(self, text: str) -> tuple[float, float]:
        """Return (ham_log_score, spam_log_score) for one message."""
        ham_score = self.log_prior[0]
        spam_score = self.log_prior[1]

        for tok in tokenize(text):
            idx = self.word_to_idx.get(tok)
            if idx is not None:
                ham_score += float(self.log_likelihood[0][idx])
                spam_score += float(self.log_likelihood[1][idx])

        return ham_score, spam_score

    def predict(self, texts) -> np.ndarray:
        preds = []
        for text in texts:
            ham_s, spam_s = self.score_one(text)
            preds.append(1 if spam_s >= ham_s else 0)
        return np.array(preds, dtype=int)

    def explain(self, text: str, top_k: int = 5) -> tuple[str, float, float, list]:
        """Predict one message and return top words pushing toward Spam or Ham."""
        ham_score, spam_score = self.score_one(text)
        verdict = "SPAM" if spam_score >= ham_score else "HAM (Safe)"

        tok_counts = Counter(tokenize(text))
        contributions = []
        for tok, freq in tok_counts.items():
            idx = self.word_to_idx.get(tok)
            if idx is not None:
                push = float(
                    (self.log_likelihood[1][idx] - self.log_likelihood[0][idx]) * freq
                )
                contributions.append((tok, freq, push))

        contributions.sort(key=lambda item: abs(item[2]), reverse=True)
        return verdict, ham_score, spam_score, contributions[:top_k]


def compute_metrics(y_true, y_pred) -> dict:
    """Compute confusion counts and core metrics from scratch."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        (2 * precision * recall) / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def save_confusion_matrix(m: dict, filename: str = "confusion_matrix.png") -> None:
    matrix = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    out_path = os.path.join(BASE_DIR, filename)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Pred Ham", "Pred Spam"])
    ax.set_yticks([0, 1], labels=["Actual Ham", "Actual Spam"])
    ax.set_title("Naive Bayes Confusion Matrix (From Scratch)")

    cell_labels = [["TN", "FP"], ["FN", "TP"]]
    threshold = matrix.max() / 2.0
    for r in range(2):
        for c in range(2):
            color = "white" if matrix[r, c] > threshold else "black"
            ax.text(
                c,
                r,
                f"{cell_labels[r][c]}\n{matrix[r, c]}",
                ha="center",
                va="center",
                color=color,
                fontsize=12,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved confusion matrix chart to: {out_path}")
    plt.show()

def test_alpha_sensitivity(X_train, y_train, X_test, y_test) -> None:
    alphas = [0.1, 0.5, 1.0, 2.0]
    precisions, recalls, f1s = [], [], []

    print("\n--- Alpha Smoothing Sensitivity ---")
    for a in alphas:
        model = NaiveBayesSpamFilter(alpha=a)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        m = compute_metrics(y_test, preds)
        precisions.append(m["precision"])
        recalls.append(m["recall"])
        f1s.append(m["f1"])
        print(
            f"alpha={a:<3} | Prec: {m['precision']:.4f} | "
            f"Rec: {m['recall']:.4f} | F1: {m['f1']:.4f}"
        )

    out_path = os.path.join(BASE_DIR, "alpha_sensitivity.png")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(alphas, precisions, marker="o", label="Precision")
    ax.plot(alphas, recalls, marker="o", label="Recall")
    ax.plot(alphas, f1s, marker="o", label="F1-Score")
    ax.set_xticks(alphas)
    ax.set_xlabel("Laplace Smoothing (alpha)")
    ax.set_ylabel("Score")
    ax.set_title("Effect of Alpha on Naive Bayes Performance")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved alpha chart to: {out_path}")

def main():
    df = load_dataset()
    print(f"Loaded {len(df)} messages")
    print(
        f"Class split -> Ham: {(df['target'] == 0).sum()}, "
        f"Spam: {(df['target'] == 1).sum()}"
    )

    # Stratified split keeps the same Ham/Spam ratio in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"].tolist(),
        df["target"].to_numpy(),
        test_size=0.2,
        random_state=42,
        stratify=df["target"],
    )

    # 1) Train and evaluate our scratch NumPy model
    scratch_model = NaiveBayesSpamFilter(alpha=1.0)
    scratch_model.fit(X_train, y_train)
    scratch_preds = scratch_model.predict(X_test)
    scratch_metrics = compute_metrics(y_test, scratch_preds)

    # 2) Benchmark against scikit-learn using identical tokenization and alpha
    vec = CountVectorizer(token_pattern=TOKEN_PATTERN, lowercase=True)
    X_train_vec = vec.fit_transform(X_train)
    X_test_vec = vec.transform(X_test)
    sk_model = MultinomialNB(alpha=1.0)
    sk_model.fit(X_train_vec, y_train)
    sk_preds = sk_model.predict(X_test_vec)
    sk_metrics = compute_metrics(y_test, sk_preds)

    print("\n--- Test Set Results (Scratch NumPy vs. scikit-learn) ---")
    for name, m in (("From Scratch", scratch_metrics), ("scikit-learn", sk_metrics)):
        print(
            f"{name:14s} | Acc: {m['accuracy']:.4f} | "
            f"Prec: {m['precision']:.4f} | Rec: {m['recall']:.4f} | F1: {m['f1']:.4f}"
        )
    print(
        f"Confusion (Scratch) -> TN={scratch_metrics['tn']}, FP={scratch_metrics['fp']}, "
        f"FN={scratch_metrics['fn']}, TP={scratch_metrics['tp']}"
    )

    # Close the matplotlib window to continue to the interactive prompt
    save_confusion_matrix(scratch_metrics)

    test_alpha_sensitivity(X_train, y_train, X_test, y_test)

    # 3) Interactive tester with word-level explanations
    print("\n--- Interactive Spam Checker (type 'q' to quit) ---")
    while True:
        user_msg = input("\nEnter a message: ").strip()
        if user_msg.lower() == "q":
            break
        if not user_msg:
            continue

        verdict, ham_s, spam_s, top_words = scratch_model.explain(user_msg)
        print(f"Verdict     : {verdict}")
        print(f"Log scores  : Spam = {spam_s:.2f} | Ham = {ham_s:.2f}")
        print("Top word weights (positive pushes SPAM, negative pushes HAM):")
        for word, freq, push in top_words:
            side = "SPAM" if push >= 0 else "HAM "
            print(f"  '{word}' (x{freq}): {push:+.2f}  -> {side}")


if __name__ == "__main__":
    main()