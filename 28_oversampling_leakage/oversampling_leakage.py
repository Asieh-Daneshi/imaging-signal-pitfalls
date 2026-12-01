"""Oversampling before the split: duplicated cases end up in train and test.

The classes are imbalanced and the features carry no information about the
label. The minority class is oversampled by copying cases, either before the
train/test split (wrong) or only inside the training part (right). A
flexible model memorises the copies. Synthetic data only.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

N, N_POS, N_FEATURES, N_RUNS = 400, 40, 20, 100


def oversample(X, y, rng):
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    extra = rng.choice(pos, size=len(neg) - len(pos), replace=True)
    idx = np.concatenate([neg, pos, extra])
    return X[idx], y[idx]


def one_run(seed, oversample_first):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N, N_FEATURES))
    y = np.zeros(N, dtype=int)
    y[:N_POS] = 1
    if oversample_first:
        X, y = oversample(X, y, rng)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    else:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
        Xtr, ytr = oversample(Xtr, ytr, rng)
    model = RandomForestClassifier(n_estimators=100, random_state=seed).fit(Xtr, ytr)
    return roc_auc_score(yte, model.predict_proba(Xte)[:, 1])


print(f"No signal: {N} cases, {N_POS} positive, {N_FEATURES} random features, true AUC 0.5.")
print(f"Test AUC of a random forest, mean over {N_RUNS} runs (2.5 to 97.5 % range in brackets)")
for name, first in [("oversample before split", True), ("oversample training part only", False)]:
    auc = np.array([one_run(s, first) for s in range(N_RUNS)])
    lo, hi = np.percentile(auc, [2.5, 97.5])
    print(f"{name:>30}: {auc.mean():.3f} ({lo:.3f} to {hi:.3f})")

# share of test cases that have an exact copy in the training data
for name, first in [("oversample before split", True), ("oversample training part only", False)]:
    shares = []
    for s in range(N_RUNS):
        rng = np.random.default_rng(s)
        X = rng.normal(size=(N, N_FEATURES))
        y = np.zeros(N, dtype=int)
        y[:N_POS] = 1
        if first:
            X, y = oversample(X, y, rng)
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=s, stratify=y)
        else:
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=s, stratify=y)
            Xtr, ytr = oversample(Xtr, ytr, rng)
        train_rows = {r.tobytes() for r in Xtr}
        pos_te = Xte[yte == 1]
        shares.append(np.mean([r.tobytes() in train_rows for r in pos_te]))
    print(f"{name:>30}: positive test cases with an exact copy in training {100 * np.mean(shares):.1f} %")
