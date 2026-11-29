"""Extra illustrative figures (intro image + network architecture diagram)."""
import os, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.datasets import load_digits
IMG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
d = load_digits()

# Intro: how a computer "sees" a digit
i = 3; img = d.images[i]
fig, ax = plt.subplots(1, 3, figsize=(11, 3.8))
ax[0].imshow(img, cmap="gray_r", interpolation="bicubic"); ax[0].set_title(f"What a person sees: a '{d.target[i]}'"); ax[0].axis("off")
ax[1].imshow(img, cmap="gray_r"); ax[1].set_title("What the scanner stores: 8x8 grid"); ax[1].axis("off")
ax[2].imshow(img, cmap="gray_r")
for r in range(8):
    for c in range(8): ax[2].text(c, r, int(img[r, c]), ha="center", va="center", fontsize=8, color="white" if img[r, c] > 8 else "black")
ax[2].set_title("What the computer reads: 64 numbers (0-16)"); ax[2].axis("off")
plt.tight_layout(); plt.savefig(f"{IMG}/how_computers_see.png", dpi=130); plt.close()

# Intro: same digit written differently
fig, ax = plt.subplots(2, 8, figsize=(11, 3.2)); idx = [np.where(d.target == k)[0] for k in (4, 7)]
for r in range(2):
    for c in range(8): ax[r, c].imshow(d.images[idx[r][c]], cmap="gray_r"); ax[r, c].axis("off")
fig.suptitle("Everyone writes the same digit differently - that is what makes this hard"); plt.tight_layout()
plt.savefig(f"{IMG}/handwriting_variety.png", dpi=130); plt.close()

# Architecture diagram
layers = [("Input\n64 pixels", 64, "#9ecae1"), ("Hidden 1\n64 neurons\nReLU", 64, "#6baed6"),
          ("Hidden 2\n32 neurons\nReLU", 32, "#3182bd"), ("Output\n10 digits\nSoftmax", 10, "#08519c")]
fig, ax = plt.subplots(figsize=(11, 4.8)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 4.8)
xs = [1, 3.7, 6.4, 9.1]
for x, (lab, n, col) in zip(xs, layers):
    h = 0.6 + 2.2 * n / 64
    ax.add_patch(FancyBboxPatch((x - .55, 2.8 - h / 2), 1.1, h, boxstyle="round,pad=0.05", fc=col, ec="k"))
    ax.text(x, 0.55, lab, ha="center", va="center", fontsize=10)
for a, b in zip(xs[:-1], xs[1:]): ax.annotate("", xy=(b - .65, 2.8), xytext=(a + .65, 2.8), arrowprops=dict(arrowstyle="->", lw=2))
ax.text(5.5, 4.55, "Fully-connected neural network (6,570 trainable parameters)", ha="center", fontsize=12, weight="bold")
plt.savefig(f"{IMG}/architecture.png", dpi=130, bbox_inches="tight"); plt.close()

# Pipeline overview
steps = ["Scan\ndigit", "8x8 pixel\ngrid", "Clean &\nscale", "Neural\nnetwork", "Predicted\ndigit 0-9"]
fig, ax = plt.subplots(figsize=(11, 2.1)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 2)
for k, s in enumerate(steps):
    x = 1 + k * 2.3; ax.add_patch(FancyBboxPatch((x - .9, .5), 1.8, 1, boxstyle="round,pad=0.05", fc="#fdd0a2", ec="k")); ax.text(x, 1, s, ha="center", va="center", fontsize=10)
    if k < 4: ax.annotate("", xy=(x + 1.4, 1), xytext=(x + .95, 1), arrowprops=dict(arrowstyle="->", lw=2))
plt.savefig(f"{IMG}/pipeline.png", dpi=130, bbox_inches="tight"); plt.close()
print("ok")
