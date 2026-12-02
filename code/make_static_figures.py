"""Static, data-independent figures: the forecasting idea (illustration) and the three network architectures."""
import os, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
IMG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
os.makedirs(IMG, exist_ok=True)

# 1) Illustration of the forecasting question (synthetic curve, labelled as illustration)
rng = np.random.default_rng(7); x = np.arange(60); y = 100 + np.cumsum(rng.normal(0.1, 1.2, 60))
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.plot(x[:45], y[:45], color="#2f5fd0", lw=2, label="Past prices (known)")
ax.plot(x[44:], y[44:], color="#bbbbbb", lw=2, ls="--", label="Future prices (unknown)")
ax.axvspan(15, 45, color="#e8eefc", alpha=.7); ax.text(30, y.min(), "30-day window the forecaster looks at", ha="center", va="bottom", fontsize=10)
ax.scatter([45], [y[45]], s=90, color="#e45756", zorder=5); ax.annotate("Tomorrow: up or down? by how much?", (45, y[45]), (46, y.min() + 4), fontsize=10, arrowprops=dict(arrowstyle="->"))
ax.set_xticks([]); ax.set_yticks([]); ax.legend(loc="upper left"); ax.set_title("The forecasting question (illustrative curve, not real data)")
plt.tight_layout(); plt.savefig(f"{IMG}/forecast_idea.png", dpi=130); plt.close()

# 2) Architectures
specs = {
 "ANN": [("Input\n30 x 10", "#cfe0f7"), ("Flatten\n300", "#9ecae1"), ("Dense 64\nReLU", "#6baed6"), ("Dropout\n0.2", "#d9d9d9"), ("Dense 32\nReLU", "#4292c6"), ("Output\n1", "#08519c")],
 "CNN": [("Input\n30 x 10", "#cfe0f7"), ("Conv1D 32\nk=3", "#a1d99b"), ("MaxPool\n2", "#d9d9d9"), ("Conv1D 32\nk=3", "#74c476"), ("Global\navg pool", "#d9d9d9"), ("Dense 32", "#4292c6"), ("Output\n1", "#08519c")],
 "LSTM": [("Input\n30 x 10", "#cfe0f7"), ("LSTM 32", "#fdae6b"), ("Dropout\n0.2", "#d9d9d9"), ("Dense 16", "#4292c6"), ("Output\n1", "#08519c")],
}
fig, axes = plt.subplots(len(specs), 1, figsize=(11, 1.55 * len(specs)))
for ax, (name, blocks) in zip(axes, specs.items()):
    ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 1.4); ax.text(0.0, 0.7, name, fontsize=13, weight="bold", va="center")
    for i, (lab, col) in enumerate(blocks):
        x0 = 1.6 + i * 1.35
        ax.add_patch(FancyBboxPatch((x0, 0.25), 1.1, 0.9, boxstyle="round,pad=0.03", fc=col, ec="k", lw=.8)); ax.text(x0 + .55, .7, lab, ha="center", va="center", fontsize=8, color=("white" if col == "#08519c" else "black"))
        if i < len(blocks) - 1: ax.annotate("", xy=(x0 + 1.33, .7), xytext=(x0 + 1.12, .7), arrowprops=dict(arrowstyle="->", lw=1.2))
plt.tight_layout(); plt.savefig(f"{IMG}/architectures.png", dpi=130); plt.close(); print("ok")
