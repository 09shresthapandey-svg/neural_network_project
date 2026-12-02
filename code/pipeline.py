"""Data gathering, cleaning, feature engineering and windowing for the stock forecasting project."""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = os.environ.get("PROJECT_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RAW, CLEAN = os.path.join(ROOT, "data", "raw"), os.path.join(ROOT, "data", "clean")
TICKERS = ["AAPL", "MSFT", "JPM", "XOM", "JNJ"]          # technology, technology, finance, energy, healthcare
START = "2012-01-01"
TRAIN_END, VAL_END = "2020-12-31", "2022-12-31"          # test = everything after VAL_END
WINDOW = 30                                              # days of history given to each model
FEATURES = ["ret", "hl_range", "oc_return", "volume_chg", "sma5_20", "rsi14", "macd_hist", "vol10", "vol20", "mom5"]


def download(ticker):
    """Download daily OHLCV from Yahoo Finance (cached in data/raw so reruns are identical)."""
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, f"{ticker}.csv")
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import yfinance as yf
    df = yf.download(ticker, start=START, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.index.name = "Date"
    df.to_csv(path)
    return df


def clean(df):
    """Validate and clean raw prices. Returns (clean_df, report)."""
    df = df.copy(); df.index = pd.to_datetime(df.index)
    rep = {"rows_raw": int(len(df)), "missing_values": int(df.isna().sum().sum()),
           "duplicate_dates": int(df.index.duplicated().sum())}
    df = df[~df.index.duplicated(keep="first")].sort_index()
    bad = (df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
    rep["nonpositive_prices"] = int(bad.sum()); df = df[~bad]
    rep["zero_volume_days"] = int((df["Volume"] <= 0).sum())
    df["Volume"] = df["Volume"].replace(0, np.nan)
    df = df.ffill().dropna()                              # fill isolated gaps with the previous day
    r = np.log(df["Close"]).diff()
    rep["extreme_moves_over_20pct"] = int((r.abs() > 0.20).sum())   # kept: real market events
    rep["rows_clean"] = int(len(df)); rep["first_date"] = str(df.index[0].date()); rep["last_date"] = str(df.index[-1].date())
    return df, rep


def make_features(df):
    """Technical features from past data only; target = NEXT day's log return."""
    c = df["Close"]; r = np.log(c).diff()
    f = pd.DataFrame(index=df.index)
    f["ret"] = r
    f["hl_range"] = (df["High"] - df["Low"]) / c
    f["oc_return"] = (c - df["Open"]) / df["Open"]
    f["volume_chg"] = np.log(df["Volume"]).diff()
    f["sma5_20"] = c.rolling(5).mean() / c.rolling(20).mean() - 1
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi14"] = (100 - 100 / (1 + up / (dn + 1e-12))) / 100
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    f["vol10"], f["vol20"] = r.rolling(10).std(), r.rolling(20).std()
    f["mom5"] = c / c.shift(5) - 1
    f["target_ret"] = r.shift(-1)
    return f.replace([np.inf, -np.inf], np.nan).dropna()


def make_windows(f, window=WINDOW):
    X, y, idx = f[FEATURES].values, f["target_ret"].values, f.index
    xs = np.stack([X[t - window + 1:t + 1] for t in range(window - 1, len(f))])
    return xs, y[window - 1:], pd.DatetimeIndex(idx[window - 1:])


def prepare(ticker):
    raw = download(ticker)
    dfc, rep = clean(raw)
    f = make_features(dfc)
    X, y, d = make_windows(f)
    tr = d <= pd.Timestamp(TRAIN_END)
    va = (d > pd.Timestamp(TRAIN_END)) & (d <= pd.Timestamp(VAL_END))
    te = d > pd.Timestamp(VAL_END)
    nf = X.shape[2]
    sc = StandardScaler().fit(X[tr].reshape(-1, nf))     # scaler sees TRAINING rows only (no leakage)
    Xs = np.clip(sc.transform(X.reshape(-1, nf)).reshape(X.shape), -8, 8)
    out = f.copy(); out["close"] = dfc["Close"].reindex(f.index)
    os.makedirs(CLEAN, exist_ok=True); out.to_csv(os.path.join(CLEAN, f"{ticker}_features.csv"))
    rep.update(n_train=int(tr.sum()), n_val=int(va.sum()), n_test=int(te.sum()), up_share_test=float((y[te] > 0).mean()),
               up_share_train=float((y[tr] > 0).mean()))
    return dict(X=Xs, y=y, dates=d, tr=tr, va=va, te=te, ysd=float(y[tr].std()), ret_today=X[:, -1, 0], report=rep, feats=out)
