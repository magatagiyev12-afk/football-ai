import re
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss

FEATURES = [
    "Liqa", "Ev sahibi", "Qonaq",
    "Ev xal (5)", "Qonaq xal (5)",
    "Ev qol (5)", "Ev buraxilan (5)",
    "Qonaq qol (5)", "Qonaq buraxilan (5)",
    "Ev oyun sayi", "Qonaq oyun sayi",
    "Ev sahibinin ev xali", "Qonaqin sefer xali",
]

def parse_score(value):
    m = re.match(r"^\s*(\d+)\s*[-:]\s*(\d+)\s*$", str(value))
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)

def prepare_history(raw):
    df = raw.copy()
    needed = ["Tarix", "Liqa", "Ev sahibi", "Qonaq", "Hesab"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError("Çatışmayan sütunlar: " + ", ".join(missing))
    df["Tarix"] = pd.to_datetime(df["Tarix"], errors="coerce")
    df = df.dropna(subset=needed).copy()
    scores = df["Hesab"].apply(parse_score)
    df["HG"] = scores.apply(lambda x: x[0])
    df["AG"] = scores.apply(lambda x: x[1])
    df = df.dropna(subset=["HG", "AG"]).sort_values("Tarix").reset_index(drop=True)
    if df.empty:
        raise ValueError("Excel bazasında oxuna bilən hesab tapılmadı. Hesab sütununu 2-1 və ya 2:1 formatında yoxla.")
    df["HG"] = df["HG"].astype(int)
    df["AG"] = df["AG"].astype(int)
    df["Y1X2"] = np.where(df.HG > df.AG, "1", np.where(df.HG < df.AG, "2", "X"))
    df["YGG"] = np.where((df.HG > 0) & (df.AG > 0), "GG", "QG")
    df["Y25"] = np.where(df.HG + df.AG > 2, "Üst", "Alt")
    return df

def _avg(items, idx):
    return float(np.mean([x[idx] for x in items])) if items else 0.0

def build_features(df):
    overall = defaultdict(lambda: deque(maxlen=5))
    home_only = defaultdict(lambda: deque(maxlen=10))
    away_only = defaultdict(lambda: deque(maxlen=10))
    team_n = defaultdict(int)
    rows = []
    for _, r in df.iterrows():
        h, a, league = str(r["Ev sahibi"]), str(r["Qonaq"]), str(r["Liqa"])
        hk, ak = (league, h), (league, a)
        hh, ah = list(overall[hk]), list(overall[ak])
        rows.append({
            "Liqa": league, "Ev sahibi": h, "Qonaq": a,
            "Ev xal (5)": _avg(hh, 0), "Qonaq xal (5)": _avg(ah, 0),
            "Ev qol (5)": _avg(hh, 1), "Ev buraxilan (5)": _avg(hh, 2),
            "Qonaq qol (5)": _avg(ah, 1), "Qonaq buraxilan (5)": _avg(ah, 2),
            "Ev oyun sayi": min(team_n[hk], 10), "Qonaq oyun sayi": min(team_n[ak], 10),
            "Ev sahibinin ev xali": _avg(list(home_only[hk]), 0),
            "Qonaqin sefer xali": _avg(list(away_only[ak]), 0),
        })
        hg, ag = int(r["HG"]), int(r["AG"])
        hp, ap = (3, 0) if hg > ag else ((0, 3) if hg < ag else (1, 1))
        overall[hk].append((hp, hg, ag))
        overall[ak].append((ap, ag, hg))
        home_only[hk].append((hp,))
        away_only[ak].append((ap,))
        team_n[hk] += 1
        team_n[ak] += 1
    return pd.DataFrame(rows, columns=FEATURES)

def make_pipeline():
    cat = ["Liqa", "Ev sahibi", "Qonaq"]
    num = [c for c in FEATURES if c not in cat]
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
    ])
    return Pipeline([("prep", prep), ("model", RandomForestClassifier(
        n_estimators=180, min_samples_leaf=5, max_features="sqrt",
        class_weight="balanced_subsample", random_state=42, n_jobs=-1
    ))])

def train_models(raw):
    df = prepare_history(raw)
    X = build_features(df)
    cut = max(1, int(len(df) * .8))
    models, metrics = {}, {}
    for name, col in {"1X2": "Y1X2", "Qol-qol": "YGG", "2.5 Üst/Alt": "Y25"}.items():
        y = df[col]
        model = make_pipeline()
        model.fit(X.iloc[:cut], y.iloc[:cut])
        pred = model.predict(X.iloc[cut:])
        probs = model.predict_proba(X.iloc[cut:])
        metrics[name] = {
            "accuracy": float(accuracy_score(y.iloc[cut:], pred)),
            "n": int(len(X) - cut),
            "log_loss": float(log_loss(y.iloc[cut:], probs, labels=model.named_steps["model"].classes_)),
        }
        model.fit(X, y)
        models[name] = model
    return df, X, models, metrics

def team_summary(history, team):
    rows = history[(history["Ev sahibi"] == team) | (history["Qonaq"] == team)].tail(5)
    points, scored, conceded = [], [], []
    for _, r in rows.iterrows():
        gf, ga = (int(r.HG), int(r.AG)) if r["Ev sahibi"] == team else (int(r.AG), int(r.HG))
        points.append(3 if gf > ga else (1 if gf == ga else 0))
        scored.append(gf)
        conceded.append(ga)
    home_rows = history[history["Ev sahibi"] == team].tail(10)
    away_rows = history[history["Qonaq"] == team].tail(10)
    hp = [3 if r.HG > r.AG else (1 if r.HG == r.AG else 0) for _, r in home_rows.iterrows()]
    ap = [3 if r.AG > r.HG else (1 if r.AG == r.HG else 0) for _, r in away_rows.iterrows()]
    return {
        "points": float(np.mean(points)) if points else 0,
        "scored": float(np.mean(scored)) if scored else 0,
        "conceded": float(np.mean(conceded)) if conceded else 0,
        "home_points": float(np.mean(hp)) if hp else 0,
        "away_points": float(np.mean(ap)) if ap else 0,
    }

def fixture_features(history, league, home, away):
    def stats(team):
        rows = history[(history["Ev sahibi"] == team) | (history["Qonaq"] == team)].tail(5)
        pts, gf, ga = [], [], []
        for _, r in rows.iterrows():
            x, y = (int(r.HG), int(r.AG)) if r["Ev sahibi"] == team else (int(r.AG), int(r.HG))
            pts.append(3 if x > y else (1 if x == y else 0))
            gf.append(x)
            ga.append(y)
        return (float(np.mean(pts)) if pts else 0, float(np.mean(gf)) if gf else 0,
                float(np.mean(ga)) if ga else 0, len(rows))
    h, a = stats(home), stats(away)
    home_rows = history[history["Ev sahibi"] == home].tail(10)
    away_rows = history[history["Qonaq"] == away].tail(10)
    hp = [3 if r.HG > r.AG else (1 if r.HG == r.AG else 0) for _, r in home_rows.iterrows()]
    ap = [3 if r.AG > r.HG else (1 if r.AG == r.HG else 0) for _, r in away_rows.iterrows()]
    return pd.DataFrame([{
        "Liqa": league, "Ev sahibi": home, "Qonaq": away,
        "Ev xal (5)": h[0], "Qonaq xal (5)": a[0],
        "Ev qol (5)": h[1], "Ev buraxilan (5)": h[2],
        "Qonaq qol (5)": a[1], "Qonaq buraxilan (5)": a[2],
        "Ev oyun sayi": min(h[3], 10), "Qonaq oyun sayi": min(a[3], 10),
        "Ev sahibinin ev xali": float(np.mean(hp)) if hp else 0,
        "Qonaqin sefer xali": float(np.mean(ap)) if ap else 0,
    }], columns=FEATURES)
