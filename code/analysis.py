"""
Handwritten Digit Recognition - full reproducible pipeline.
Run:  python analysis.py   (needs numpy, pandas, scikit-learn, matplotlib, seaborn)
Writes raw/cleaned data to ../data, figures to ../images, metrics to ../data/metrics.json
"""
import json, time, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

SEED = 42
np.random.seed(SEED)
HERE = os.path.dirname(os.path.abspath(__file__))
DATA, IMG = os.path.join(HERE, "..", "data"), os.path.join(HERE, "..", "images")
os.makedirs(DATA, exist_ok=True); os.makedirs(IMG, exist_ok=True)
sns.set_theme(style="whitegrid")

# ---------------- 1. DATA GATHERING ----------------
d = load_digits()   # UCI "Optical Recognition of Handwritten Digits" (test portion), 8x8 images
cols = [f"p{i}" for i in range(64)]
raw = pd.DataFrame(d.data, columns=cols); raw["label"] = d.target
raw.to_csv(os.path.join(DATA, "digits_raw.csv"), index=False)

report = {}
report["n_samples"], report["n_features"] = int(raw.shape[0]), 64
report["missing_values"] = int(raw.isna().sum().sum())
report["duplicate_rows"] = int(raw.duplicated().sum())
report["pixel_min"], report["pixel_max"] = float(raw[cols].min().min()), float(raw[cols].max().max())
report["constant_pixels"] = [c for c in cols if raw[c].nunique() == 1]
report["class_counts"] = {int(k): int(v) for k, v in raw.label.value_counts().sort_index().items()}

# ---------------- 2. CLEANING / PREPARATION ----------------
clean = raw.drop_duplicates().reset_index(drop=True)          # remove exact duplicates (if any)
clean[cols] = clean[cols] / 16.0                              # scale 0-16 intensities to 0-1
report["rows_after_cleaning"] = int(clean.shape[0])
clean.to_csv(os.path.join(DATA, "digits_cleaned.csv"), index=False)

X = clean[cols].values; y = clean.label.values
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
report["train_size"], report["test_size"] = int(len(X_tr)), int(len(X_te))

def onehot(y, k=10):
    o = np.zeros((len(y), k)); o[np.arange(len(y)), y] = 1; return o
Y_tr = onehot(y_tr)

# ---- figures: data ----
fig, ax = plt.subplots(2, 10, figsize=(14, 3.4))
for i in range(20):
    ax[i // 10, i % 10].imshow(X[i].reshape(8, 8), cmap="gray_r"); ax[i // 10, i % 10].set_title(str(y[i])); ax[i // 10, i % 10].axis("off")
plt.suptitle("Sample images (8x8 pixels) with their labels"); plt.tight_layout(); plt.savefig(f"{IMG}/samples.png", dpi=130); plt.close()

plt.figure(figsize=(6, 3.5)); sns.countplot(x=raw.label, color="#4c78a8"); plt.title("Images per digit (classes are balanced)")
plt.xlabel("Digit"); plt.ylabel("Count"); plt.tight_layout(); plt.savefig(f"{IMG}/class_balance.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].hist(raw[cols].values.ravel(), bins=17, color="#4c78a8"); ax[0].set_title("Raw pixel values (0-16)")
ax[1].hist(clean[cols].values.ravel(), bins=17, color="#f58518"); ax[1].set_title("Cleaned pixel values (0-1)")
plt.tight_layout(); plt.savefig(f"{IMG}/scaling.png", dpi=130); plt.close()

plt.figure(figsize=(4.5, 4.5)); plt.imshow(clean[cols].mean().values.reshape(8, 8), cmap="viridis"); plt.colorbar(shrink=.8)
plt.title("Average pixel intensity: where ink usually is"); plt.axis("off"); plt.tight_layout(); plt.savefig(f"{IMG}/mean_pixels.png", dpi=130); plt.close()

# ---------------- 3. MODELS ----------------
# 3a. Baseline: logistic regression (no hidden layers)
lr = LogisticRegression(max_iter=2000).fit(X_tr, y_tr); lr_acc = accuracy_score(y_te, lr.predict(X_te))
report["baseline_logreg_acc"] = round(lr_acc, 4)

# 3b. Neural network coded BY HAND in NumPy: 64 -> 64 (ReLU) -> 32 (ReLU) -> 10 (softmax)
class NumpyNN:
    def __init__(s, sizes=(64, 64, 32, 10), lr=0.1, seed=SEED):
        r = np.random.default_rng(seed); s.lr = lr
        s.W = [r.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]  # He init
        s.b = [np.zeros(b) for b in sizes[1:]]
    def forward(s, X):
        s.A = [X]
        for i, (W, b) in enumerate(zip(s.W, s.b)):
            z = s.A[-1] @ W + b
            if i < len(s.W) - 1: s.A.append(np.maximum(0, z))
            else:
                e = np.exp(z - z.max(1, keepdims=True)); s.A.append(e / e.sum(1, keepdims=True))
        return s.A[-1]
    def backward(s, Y):
        n = len(Y); d = (s.A[-1] - Y) / n
        for i in reversed(range(len(s.W))):
            gW, gb = s.A[i].T @ d, d.sum(0)
            if i > 0: d = (d @ s.W[i].T) * (s.A[i] > 0)
            s.W[i] -= s.lr * gW; s.b[i] -= s.lr * gb
    def fit(s, X, Y, Xv, yv, epochs=200, bs=32):
        hist = {"loss": [], "train_acc": [], "val_acc": []}; r = np.random.default_rng(SEED)
        for ep in range(epochs):
            idx = r.permutation(len(X))
            for k in range(0, len(X), bs):
                j = idx[k:k + bs]; s.forward(X[j]); s.backward(Y[j])
            p = s.forward(X)
            hist["loss"].append(float(-np.mean(np.sum(Y * np.log(p + 1e-12), 1))))
            hist["train_acc"].append(float((p.argmax(1) == Y.argmax(1)).mean()))
            hist["val_acc"].append(float((s.forward(Xv).argmax(1) == yv).mean()))
        return hist
    def predict(s, X): return s.forward(X).argmax(1)

t = time.time(); nn = NumpyNN(); h = nn.fit(X_tr, Y_tr, X_te, y_te)
np_pred = nn.predict(X_te); np_acc = accuracy_score(y_te, np_pred)
report["numpy_nn_acc"] = round(np_acc, 4); report["numpy_nn_seconds"] = round(time.time() - t, 1)
report["numpy_nn_params"] = int(sum(W.size + b.size for W, b in zip(nn.W, nn.b)))

# 3c. scikit-learn MLP (library neural network, Adam optimizer)
t = time.time(); mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=SEED).fit(X_tr, y_tr)
sk_pred = mlp.predict(X_te); sk_acc = accuracy_score(y_te, sk_pred)
report["sklearn_mlp_acc"] = round(sk_acc, 4); report["sklearn_mlp_seconds"] = round(time.time() - t, 1)

# ---------------- 4. RESULTS FIGURES ----------------
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(h["loss"], color="#e45756"); ax[0].set_title("From-scratch NN: training loss"); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Cross-entropy")
ax[1].plot(h["train_acc"], label="Train"); ax[1].plot(h["val_acc"], label="Test"); ax[1].set_title("From-scratch NN: accuracy"); ax[1].set_xlabel("Epoch"); ax[1].legend()
plt.tight_layout(); plt.savefig(f"{IMG}/training_curves.png", dpi=130); plt.close()

for name, pred, fn, cmap in [("From-scratch NumPy NN", np_pred, "cm_numpy.png", "Blues"), ("scikit-learn MLP", sk_pred, "cm_sklearn.png", "Oranges")]:
    cm = confusion_matrix(y_te, pred); plt.figure(figsize=(5.8, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, cbar=False); plt.title(f"Confusion matrix - {name}")
    plt.xlabel("Predicted digit"); plt.ylabel("True digit"); plt.tight_layout(); plt.savefig(f"{IMG}/{fn}", dpi=130); plt.close()

plt.figure(figsize=(6.2, 3.6)); names = ["Logistic regression\n(baseline)", "NumPy NN\n(from scratch)", "scikit-learn\nMLP"]; accs = [lr_acc, np_acc, sk_acc]
b = plt.bar(names, [a * 100 for a in accs], color=["#9d9d9d", "#4c78a8", "#f58518"])
for r_, a in zip(b, accs): plt.text(r_.get_x() + r_.get_width() / 2, a * 100 + .2, f"{a*100:.1f}%", ha="center")
plt.ylim(90, 100.5); plt.ylabel("Test accuracy (%)"); plt.title("Model comparison"); plt.tight_layout(); plt.savefig(f"{IMG}/model_comparison.png", dpi=130); plt.close()

wrong = np.where(np_pred != y_te)[0][:10]
if len(wrong):
    fig, ax = plt.subplots(1, len(wrong), figsize=(1.5 * len(wrong), 2.2)); ax = np.atleast_1d(ax)
    for a_, i in zip(ax, wrong):
        a_.imshow(X_te[i].reshape(8, 8), cmap="gray_r"); a_.set_title(f"true {y_te[i]}\npred {np_pred[i]}", fontsize=9); a_.axis("off")
    plt.tight_layout(); plt.savefig(f"{IMG}/mistakes.png", dpi=130); plt.close()
report["numpy_nn_errors"] = int((np_pred != y_te).sum())

report["numpy_classification_report"] = classification_report(y_te, np_pred, output_dict=True)
cm = confusion_matrix(y_te, np_pred); np.fill_diagonal(cm, 0)
pairs = sorted([(int(cm[i, j]), i, j) for i in range(10) for j in range(10) if cm[i, j]], reverse=True)[:5]
report["top_confusions_true_pred_count"] = [(i, j, c) for c, i, j in pairs]
json.dump(report, open(os.path.join(DATA, "metrics.json"), "w"), indent=2)
print(json.dumps({k: v for k, v in report.items() if k != "numpy_classification_report"}, indent=2))
