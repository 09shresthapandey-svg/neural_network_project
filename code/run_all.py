"""
Run the ENTIRE project: download data -> clean -> features -> train 3 neural networks (ANN, CNN, LSTM)
-> evaluate on unseen years -> back-test -> write figures to ../results and numbers to ../results/metrics.json
Usage:   python run_all.py            (needs: tensorflow, yfinance, pandas, numpy, scikit-learn, matplotlib, seaborn)
Testing: python run_all.py --dry-run  (uses sklearn stand-ins; for checking the pipeline only)
"""
import os, sys, json, datetime as dt
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import confusion_matrix
import pipeline as P
import models as M

DRY = "--dry-run" in sys.argv
SEED = 42
np.random.seed(SEED)
RES = os.path.join(P.ROOT, "results"); os.makedirs(RES, exist_ok=True)
sns.set_theme(style="whitegrid")
ModelClass = M.SkModel if DRY else M.KerasModel


def score(y, yhat):
    return {"rmse": float(np.sqrt(np.mean((y - yhat) ** 2))), "mae": float(np.mean(np.abs(y - yhat))),
            "dir_acc": float(np.mean((yhat > 0) == (y > 0)))}


def agg(per_ticker):
    keys = ["rmse", "mae", "dir_acc"]; out = dict(per_ticker)
    out["mean"] = {k: (float(np.mean([v[k] for v in per_ticker.values() if v.get(k) is not None]))
                       if any(v.get(k) is not None for v in per_ticker.values()) else None) for k in keys}
    return out


def backtest(y, yhat):
    s = (yhat > 0).astype(float) * y                     # long when predicting up, cash otherwise
    return {"ann_return": float(np.expm1(s.mean() * 252)), "sharpe": float(s.mean() / (s.std() + 1e-12) * np.sqrt(252)),
            "total_return": float(np.expm1(s.sum()))}


def agg_bt(per_ticker):
    out = dict(per_ticker)
    out["mean"] = {k: float(np.mean([v[k] for v in per_ticker.values()])) for k in ["ann_return", "sharpe", "total_return"]}
    return out


# ---------------------------------------------------------------- 1. data
D = {t: P.prepare(t) for t in P.TICKERS}
nf = len(P.FEATURES)
print("data ready:", {t: D[t]["report"]["rows_clean"] for t in D})

# ---------------------------------------------------------------- 2. models
preds = {"val": {}, "test": {}}          # preds[split][model][ticker] -> unscaled predictions
hist_store, params, summaries = {}, {}, []
for name in M.NAMES:
    for sp in preds: preds[sp][name] = {}
for t, d in D.items():
    Xtr, Xva, Xte = d["X"][d["tr"]], d["X"][d["va"]], d["X"][d["te"]]
    ytr, yva = d["y"][d["tr"]] / d["ysd"], d["y"][d["va"]] / d["ysd"]
    for name in M.NAMES:
        mdl = ModelClass(name, nf, SEED)
        h = mdl.fit(Xtr, ytr, Xva, yva)
        preds["val"][name][t] = mdl.predict(Xva) * d["ysd"]; preds["test"][name][t] = mdl.predict(Xte) * d["ysd"]
        params[name] = mdl.n_params; hist_store[(t, name)] = h
        if t == P.TICKERS[0]: summaries.append(f"=== {name} ===\n{mdl.summary_text()}\n")
        print(f"trained {t:5s} {name:9s} epochs={len(h['loss'])}")
open(os.path.join(RES, "model_summaries.txt"), "w").write("\n".join(summaries))

# ---------------------------------------------------------------- 3. evaluation
truth = {"val": {t: D[t]["y"][D[t]["va"]] for t in D}, "test": {t: D[t]["y"][D[t]["te"]] for t in D}}
results = {"val": {}, "test": {}}
for sp in results:
    for name in M.NAMES:
        results[sp][name] = agg({t: score(truth[sp][t], preds[sp][name][t]) for t in D})
    results[sp]["zero"] = agg({t: {"rmse": float(np.sqrt(np.mean(truth[sp][t] ** 2))), "mae": float(np.mean(np.abs(truth[sp][t]))), "dir_acc": None} for t in D})
    maj = {t: (1.0 if D[t]["report"]["up_share_train"] >= 0.5 else -1.0) for t in D}   # majority class of TRAINING period
    results[sp]["majority"] = agg({t: {"rmse": None, "mae": None, "dir_acc": float(np.mean((maj[t] > 0) == (truth[sp][t] > 0)))} for t in D})
best = min(M.NAMES, key=lambda n: results["val"][n]["mean"]["rmse"])   # chosen on VALIDATION only
bt = {"buy_hold": agg_bt({t: {"ann_return": float(np.expm1(truth["test"][t].mean() * 252)), "sharpe": float(truth["test"][t].mean() / truth["test"][t].std() * np.sqrt(252)), "total_return": float(np.expm1(truth["test"][t].sum()))} for t in D})}
for n in M.NAMES:
    bt[n] = agg_bt({t: backtest(truth["test"][t], preds["test"][n][t]) for t in D})
conf = {}
for n in M.NAMES:
    cm = sum(confusion_matrix(truth["test"][t] > 0, preds["test"][n][t] > 0, labels=[False, True]) for t in D)
    conf[n] = cm.tolist()

out = {"meta": {"tickers": P.TICKERS, "start": P.START, "train_end": P.TRAIN_END, "val_end": P.VAL_END, "window": P.WINDOW,
                "features": P.FEATURES, "seed": SEED, "dry_run": DRY, "generated": dt.date.today().isoformat(),
                "first_date": min(D[t]["report"]["first_date"] for t in D), "last_date": max(D[t]["report"]["last_date"] for t in D)},
       "data_report": {t: D[t]["report"] for t in D},
       "models": {n: {"params": params[n], "desc": M.DESC[n]} for n in M.NAMES},
       "results": results, "backtest": bt, "best_by_val": best, "confusion_test": conf}
json.dump(out, open(os.path.join(RES, "metrics.json"), "w"), indent=1)
rows = []
for t in D:
    df = pd.DataFrame({"ticker": t, "date": D[t]["dates"][D[t]["te"]], "actual": truth["test"][t]})
    for n in M.NAMES: df[n] = preds["test"][n][t]
    rows.append(df)
pd.concat(rows).to_csv(os.path.join(RES, "test_predictions.csv"), index=False)

# ---------------------------------------------------------------- 4. figures
def save(name): plt.tight_layout(); plt.savefig(os.path.join(RES, name), dpi=120); plt.close()

plt.figure(figsize=(10, 4))
for t in D:
    c = D[t]["feats"]["close"]; plt.plot(c.index, c / c.iloc[0], label=t)
plt.yscale("log"); plt.title("Price history, each company scaled to 1.0 at the start (log scale)"); plt.legend(ncol=5); plt.ylabel("Relative price"); save("prices.png")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for t in D: sns.kdeplot(D[t]["feats"]["ret"], ax=ax[0], label=t, clip=(-0.1, 0.1))
ax[0].set_title("Daily log returns are small and centered near zero"); ax[0].set_xlabel("Daily log return"); ax[0].legend()
allv = pd.concat([D[t]["feats"]["vol20"] for t in D]).groupby(level=0).mean(); ax[1].plot(allv.index, allv, color="#e45756")
ax[1].set_title("Average 20-day volatility: calm and wild periods"); save("returns_vol.png")

p0 = P.TICKERS[0]; corr = D[p0]["feats"][P.FEATURES + ["target_ret"]].corr()
plt.figure(figsize=(7.5, 6)); sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 7}); plt.title(f"Feature correlations ({p0}); last row/column = next-day return"); save("feature_corr.png")

plt.figure(figsize=(10, 1.8)); sp = {"Train": (P.START, P.TRAIN_END, "#4c78a8"), "Validation": (P.TRAIN_END, P.VAL_END, "#f58518"), "Test": (P.VAL_END, out["meta"]["last_date"], "#e45756")}
for k, (a, b, c) in sp.items(): plt.barh(0, (pd.Timestamp(b) - pd.Timestamp(a)).days, left=pd.Timestamp(a).toordinal(), color=c, label=k)
plt.yticks([]); xt = [pd.Timestamp(f"{y}-01-01") for y in range(2012, 2028, 2)]; plt.xticks([x.toordinal() for x in xt], [x.year for x in xt])
plt.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.5)); plt.title("Time-ordered split: models never see the future", y=1.45); save("split_timeline.png")

fig, ax = plt.subplots(1, len(M.NAMES), figsize=(3.2 * len(M.NAMES), 3.2), sharey=True)
for a, n in zip(ax, M.NAMES):
    h = hist_store[(p0, n)]; a.plot(h["loss"], label="train"); a.plot(h["val_loss"], label="validation"); a.set_title(f"{n} ({p0})"); a.set_xlabel("Epoch")
ax[0].set_ylabel("MSE loss (scaled)"); ax[0].legend(); save("training_curves.png")

names = M.NAMES; zr = results["test"]["zero"]["mean"]["rmse"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
vals = [(results["test"][n]["mean"]["rmse"] / zr - 1) * 100 for n in names]
ax[0].bar(names, vals, color="#4c78a8"); ax[0].axhline(0, color="k", lw=1)
ax[0].set_title("Test error vs 'predict zero' baseline (lower is better)"); ax[0].set_ylabel("% change in RMSE"); ax[0].tick_params(axis="x", rotation=30)
da = [results["test"][n]["mean"]["dir_acc"] * 100 for n in names]; mj = results["test"]["majority"]["mean"]["dir_acc"] * 100
ax[1].bar(names, da, color="#f58518"); ax[1].axhline(mj, color="k", ls="--", label=f"always-majority ({mj:.1f}%)")
ax[1].set_ylim(40, max(da + [mj]) + 5); ax[1].set_title("Direction accuracy on test years"); ax[1].set_ylabel("%"); ax[1].legend(); ax[1].tick_params(axis="x", rotation=30); save("model_comparison.png")

fig, ax = plt.subplots(1, len(M.NAMES), figsize=(3.4 * len(M.NAMES), 3.4))
for a, n in zip(ax, M.NAMES):
    sns.heatmap(np.array(conf[n]), annot=True, fmt="d", cmap="Blues", cbar=False, ax=a, xticklabels=["Down", "Up"], yticklabels=["Down", "Up"]); a.set_title(n); a.set_xlabel("Predicted")
ax[0].set_ylabel("Actual"); save("confusion_all.png")
plt.figure(figsize=(4.6, 4)); sns.heatmap(np.array(conf[best]), annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=["Down", "Up"], yticklabels=["Down", "Up"])
plt.title(f"Confusion matrix: {best} (best on validation)\npooled over 5 companies, test years"); plt.xlabel("Predicted direction"); plt.ylabel("Actual direction"); save("confusion_best.png")

y0, p_0 = truth["test"][p0], preds["test"][best][p0]; dd = D[p0]["dates"][D[p0]["te"]]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(dd[-120:], y0[-120:], label="Actual", lw=1); ax[0].plot(dd[-120:], p_0[-120:], label=f"{best} prediction", lw=1); ax[0].set_title(f"{p0}: last 120 test days"); ax[0].legend(); ax[0].tick_params(axis="x", rotation=20)
ax[1].scatter(p_0, y0, s=6, alpha=.5); ax[1].axhline(0, color="k", lw=.5); ax[1].axvline(0, color="k", lw=.5); ax[1].set_xlabel("Predicted next-day return"); ax[1].set_ylabel("Actual"); ax[1].set_title("Predicted vs actual (test years)"); save("pred_vs_actual.png")

fig, ax = plt.subplots(1, len(D), figsize=(3.6 * len(D), 3.2), sharey=False)
for a, t in zip(np.atleast_1d(ax), D):
    dts = D[t]["dates"][D[t]["te"]]; yt = truth["test"][t]
    a.plot(dts, np.exp(np.cumsum(yt)), label="Buy & hold", color="k"); a.plot(dts, np.exp(np.cumsum((preds["test"][best][t] > 0) * yt)), label=f"{best} long/flat", color="#e45756")
    a.set_title(t); a.tick_params(axis="x", rotation=30)
np.atleast_1d(ax)[0].legend(fontsize=7); np.atleast_1d(ax)[0].set_ylabel("Growth of $1"); save("backtest.png")
print("BEST (by validation):", best); print("done. Outputs in", RES)
