"""Shared logic for the dashboard: feature engineering, models, training, inference.

Mirrors 5g-prediction-IEEE.ipynb (same 18 selected features, SEQ_LEN=20, 70/15/15
chronological split, LSTM + TCN + RF + logistic-regression stacker).
Run `python core.py` once to train; the app also trains automatically if artifacts are missing.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
CSV = ROOT / "5g_campus_dataset.csv"
ART = ROOT / "artifacts"
SEQ_LEN, SEED = 20, 42
FEATURES = [  # the 18 consensus features from the notebook
    "bandwidth_usage", "end_to_end_latency", "end_to_end_latency_lag1", "end_to_end_latency_lag2",
    "end_to_end_latency_roll_mean_long", "end_to_end_latency_roll_mean_short", "hour_of_day",
    "latency_bandwidth_product", "network_congestion", "network_congestion_roll_mean_long",
    "network_congestion_roll_mean_short", "router_congestion_lag1", "router_congestion_lag2",
    "throughput_roll_mean_long", "end_to_end_latency_lag5", "network_congestion_lag1",
    "network_congestion_lag2", "network_congestion_lag5"]
MODELS = ["LSTM", "TCN", "Random Forest", "Ensemble"]
NODES = ["WiFi_Router", "Phone_A", "Phone_B", "Camera_5G", "Laptop"]


# ---------------------------------------------------------------- features
def node_features(lat, cong, thr, bw, rcong, hour):
    """18 features for ONE node's time-ordered series (array-likes of equal length)."""
    lat, cong, thr, bw, rc, hr = (pd.Series(np.asarray(a, float)) for a in (lat, cong, thr, bw, rcong, hour))
    roll = lambda x, w: x.rolling(w, min_periods=1).mean().shift(1).fillna(x)
    out = pd.DataFrame({
        "bandwidth_usage": bw, "end_to_end_latency": lat,
        "end_to_end_latency_lag1": lat.shift(1), "end_to_end_latency_lag2": lat.shift(2),
        "end_to_end_latency_lag5": lat.shift(5),
        "end_to_end_latency_roll_mean_long": roll(lat, 20), "end_to_end_latency_roll_mean_short": roll(lat, 5),
        "hour_of_day": hr, "latency_bandwidth_product": lat * bw, "network_congestion": cong,
        "network_congestion_lag1": cong.shift(1), "network_congestion_lag2": cong.shift(2),
        "network_congestion_lag5": cong.shift(5),
        "network_congestion_roll_mean_long": roll(cong, 20), "network_congestion_roll_mean_short": roll(cong, 5),
        "router_congestion_lag1": rc.shift(1), "router_congestion_lag2": rc.shift(2),
        "throughput_roll_mean_long": roll(thr, 20)})
    return out.fillna(0.0)[FEATURES]


def build_all(df):
    """Feature table for every row, sorted chronologically (ties by node)."""
    router = df[df.node_type == "WiFi_Router"].set_index("timestamp")["network_congestion"]
    parts = []
    for _, g in df.sort_values(["node_id", "timestamp"]).groupby("node_id"):
        rc = g["timestamp"].map(router).to_numpy()
        f = node_features(g.end_to_end_latency, g.network_congestion, g.throughput,
                          g.bandwidth_usage, rc, g.hour_of_day)
        f.index = g.index
        parts.append(pd.concat([g[["timestamp", "node_id", "node_type", "latency_violation"]], f], axis=1))
    return pd.concat(parts).sort_values(["timestamp", "node_id"]).reset_index(drop=True)


def load_data():
    df = pd.read_csv(CSV, parse_dates=["timestamp"])
    return df, build_all(df)


def split_of(fe):
    """Chronological 70/15/15 -> 'train' / 'val' / 'test' label per row."""
    n = len(fe)
    s = np.array(["train"] * n, dtype=object)
    s[int(.70 * n):] = "val"
    s[int(.85 * n):] = "test"
    return pd.Series(s, index=fe.index)


def make_sequences(fe, scaler, mask):
    """Per-node 20-step windows over rows where mask is True. Returns X(N,20,18), y, flat raw(N,18), row idx."""
    Xs, ys, fl, ix = [], [], [], []
    for _, g in fe[mask].groupby("node_id", sort=False):
        raw = g[FEATURES].to_numpy(np.float32)
        if len(raw) < SEQ_LEN:
            continue
        w = sliding_window_view(scaler.transform(g[FEATURES]).astype(np.float32), SEQ_LEN, axis=0).transpose(0, 2, 1)
        Xs.append(np.ascontiguousarray(w))
        ys.append(g["latency_violation"].to_numpy()[SEQ_LEN - 1:])
        fl.append(raw[SEQ_LEN - 1:])
        ix.append(g.index.to_numpy()[SEQ_LEN - 1:])
    return np.concatenate(Xs), np.concatenate(ys).astype(np.float32), np.concatenate(fl), np.concatenate(ix)


# ------------------------------------------------------------------ models
class LSTMNet(nn.Module):
    def __init__(s, d=18, h=64):
        super().__init__()
        s.lstm = nn.LSTM(d, h, 2, batch_first=True, dropout=.25)
        s.bn, s.drop, s.fc = nn.BatchNorm1d(h), nn.Dropout(.25), nn.Linear(h, 1)

    def forward(s, x):
        return s.fc(s.drop(s.bn(s.lstm(x)[0][:, -1]))).squeeze(-1)


class Block(nn.Module):
    def __init__(s, i, o, dil):
        super().__init__()
        s.pad = 2 * dil
        s.c1, s.c2 = nn.Conv1d(i, o, 3, dilation=dil), nn.Conv1d(o, o, 3, dilation=dil)
        s.drop = nn.Dropout(.25)
        s.res = nn.Conv1d(i, o, 1) if i != o else nn.Identity()

    def forward(s, x):  # causal: pad left only
        y = s.drop(F.relu(s.c1(F.pad(x, (s.pad, 0)))))
        y = s.drop(F.relu(s.c2(F.pad(y, (s.pad, 0)))))
        return F.relu(y + s.res(x))


class TCNNet(nn.Module):
    def __init__(s, d=18, ch=32):
        super().__init__()
        s.net = nn.Sequential(Block(d, ch, 1), Block(ch, ch, 2), Block(ch, ch, 4))
        s.fc = nn.Linear(ch, 1)

    def forward(s, x):
        return s.fc(s.net(x.transpose(1, 2))[:, :, -1]).squeeze(-1)


def _proba(model, X, bs=4096):
    model.eval()
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(model(torch.from_numpy(X[i:i + bs]))).numpy()
                               for i in range(0, len(X), bs)])


def _fit(model, Xtr, ytr, Xva, yva, log, name, epochs=12, patience=3, bs=512):
    pw = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), dtype=torch.float32)
    lossf, opt = nn.BCEWithLogitsLoss(pos_weight=pw), torch.optim.Adam(model.parameters(), lr=2e-3)
    Xt, yt, Xv, yv = map(torch.from_numpy, (Xtr, ytr, Xva, yva))
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            lossf(model(Xt[b]), yt[b]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([lossf(model(Xv[i:i + 4096]), yv[i:i + 4096]).item() for i in range(0, len(Xv), 4096)]))
        log(f"{name} epoch {ep + 1}/{epochs}  val-loss {vl:.4f}")
        if vl < best - 1e-4:
            best, bad, best_state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


def _metrics(y, p, thr=.5):
    yh = (p >= thr).astype(int)
    return dict(Accuracy=accuracy_score(y, yh), Precision=precision_score(y, yh, zero_division=0),
                Recall=recall_score(y, yh), F1=f1_score(y, yh), **{"ROC-AUC": roc_auc_score(y, p)},
                **{"PR-AUC": average_precision_score(y, p)}, MCC=matthews_corrcoef(y, yh))


def train(log=print):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    ART.mkdir(exist_ok=True)
    _, fe = load_data()
    sp = split_of(fe)
    scaler = StandardScaler().fit(fe.loc[sp == "train", FEATURES])
    S = {k: make_sequences(fe, scaler, sp == k) for k in ("train", "val", "test")}
    log(f"sequences: " + ", ".join(f"{k}={len(v[0]):,}" for k, v in S.items()))
    (Xtr, ytr, Ftr, _), (Xva, yva, Fva, _), (Xte, yte, Fte, _) = S["train"], S["val"], S["test"]

    lstm = _fit(LSTMNet(), Xtr, ytr, Xva, yva, log, "LSTM")
    tcn = _fit(TCNNet(), Xtr, ytr, Xva, yva, log, "TCN")
    log("fitting Random Forest")
    rf = RandomForestClassifier(300, max_depth=14, min_samples_leaf=5, class_weight="balanced",
                                n_jobs=-1, random_state=SEED).fit(Ftr, ytr)

    P = {k: np.c_[_proba(lstm, X), _proba(tcn, X), rf.predict_proba(F_)[:, 1]]
         for k, X, F_ in (("val", Xva, Fva), ("test", Xte, Fte))}
    meta = LogisticRegression(max_iter=1000).fit(P["val"], yva)  # stacker trained on validation preds
    pv, pt = meta.predict_proba(P["val"])[:, 1], meta.predict_proba(P["test"])[:, 1]
    pr, rc, th = precision_recall_curve(yva, pv)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-9)
    thr = float(th[int(np.argmax(f1))])  # F1-optimal threshold chosen on validation only

    scores = {"LSTM": P["test"][:, 0], "TCN": P["test"][:, 1], "Random Forest": P["test"][:, 2], "Ensemble": pt}
    table = {m: _metrics(yte, p) for m, p in scores.items()}
    table["Ensemble (tuned thr)"] = _metrics(yte, pt, thr)
    curves = {}
    for m, p in scores.items():
        fpr, tpr, _ = roc_curve(yte, p)
        i = np.unique(np.linspace(0, len(fpr) - 1, 200).astype(int))
        curves[m] = {"fpr": fpr[i].tolist(), "tpr": tpr[i].tolist()}

    torch.save(lstm.state_dict(), ART / "lstm.pt")
    torch.save(tcn.state_dict(), ART / "tcn.pt")
    joblib.dump({"rf": rf, "meta": meta, "scaler": scaler}, ART / "sk.joblib")
    (ART / "info.json").write_text(json.dumps({
        "threshold": thr, "metrics": table, "roc": curves, "meta_coef": meta.coef_[0].tolist(),
        "rf_importance": dict(zip(FEATURES, rf.feature_importances_.tolist())),
        "n_test": int(len(yte)), "test_violation_rate": float(yte.mean())}))
    log("done")


def artifacts_ready():
    return all((ART / f).exists() for f in ("lstm.pt", "tcn.pt", "sk.joblib", "info.json"))


def load_artifacts():
    sk = joblib.load(ART / "sk.joblib")  # trusted: written by train() on this machine, never user-supplied
    lstm, tcn = LSTMNet(), TCNNet()
    lstm.load_state_dict(torch.load(ART / "lstm.pt", map_location="cpu", weights_only=True))
    tcn.load_state_dict(torch.load(ART / "tcn.pt", map_location="cpu", weights_only=True))
    return dict(lstm=lstm.eval(), tcn=tcn.eval(), info=json.loads((ART / "info.json").read_text()), **sk)


def predict(a, feats):
    """feats: DataFrame of >=20 consecutive rows of one node (FEATURES cols). Uses the LAST 20 rows."""
    win = feats[FEATURES].iloc[-SEQ_LEN:]
    raw = win.to_numpy(np.float32)
    x = a["scaler"].transform(win).astype(np.float32)[None]  # DataFrame keeps feature names; _proba wants numpy
    pl, pt = float(_proba(a["lstm"], x)[0]), float(_proba(a["tcn"], x)[0])
    pf = float(a["rf"].predict_proba(raw[-1:])[:, 1][0])
    pe = float(a["meta"].predict_proba([[pl, pt, pf]])[0, 1])
    return {"LSTM": pl, "TCN": pt, "Random Forest": pf, "Ensemble": pe}


if __name__ == "__main__":
    train()
