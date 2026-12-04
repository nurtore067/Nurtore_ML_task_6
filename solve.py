"""Task 6 — Endterm. Student ID 3242, variant 3242 % 4 = 2.

Run:  python solve.py
Writes churn_scores.csv, segments.csv, unusual.csv, topics.csv to the repo root
and prints the numbers used in REPORT.md.
"""
import re

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import HuberRegressor, LogisticRegression
from sklearn.metrics import f1_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.stats import rankdata

STUDENT_ID = 3242
VARIANT = STUDENT_ID % 4
D = f"data/variant_{VARIANT}/"
SEED = 0


# ---------------------------------------------------------------- Part A
def part_a():
    print("=" * 30, "Part A")
    tr = pd.read_csv(D + "churn_train.csv")
    te = pd.read_csv(D + "churn_test.csv")

    # days_since_last_login is measured up to the EXPORT date: train was exported
    # 15 Sep (after churners had already left -> huge values), test on 1 Sep. Leakage.
    print("days_since_last_login mean by churned:", tr.groupby("churned").days_since_last_login.mean().round(1).to_dict())
    cat = ["city", "plan", "contract"]
    num = ["age", "tenure_months", "monthly_fee_tg", "data_used_gb",
           "support_calls_90d", "late_payments_12m", "outages_90d"]
    feats = cat + num
    y = tr.churned.values

    def make_models():
        ct = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), cat), (StandardScaler(), num))
        return [
            make_pipeline(ct, RandomForestClassifier(500, min_samples_leaf=20, n_jobs=-1, random_state=SEED)),
            make_pipeline(ct, HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=SEED)),
        ]

    def score(models, X):  # average of ranks of the two models
        return np.mean([rankdata(m.predict_proba(X)[:, 1]) / len(X) for m in models], axis=0)

    def p_at_10(y_true, s):
        k = int(round(0.1 * len(y_true)))
        return y_true[np.argsort(-s)[:k]].mean()

    # honest estimate: repeated stratified 5-fold CV, precision at top 10 % of each held-out fold
    res = []
    for rep in range(3):
        for tri, vai in StratifiedKFold(5, shuffle=True, random_state=rep).split(tr, y):
            ms = [m.fit(tr.iloc[tri][feats], y[tri]) for m in make_models()]
            res.append(p_at_10(y[vai], score(ms, tr.iloc[vai][feats])))
    print(f"CV precision@10%: mean {np.mean(res):.3f}, std {np.std(res):.3f}, min {np.min(res):.3f}, max {np.max(res):.3f}"
          f"  (base churn rate {y.mean():.3f})")

    ms = [m.fit(tr[feats], y) for m in make_models()]
    out = pd.DataFrame({"customer_id": te.customer_id, "score": score(ms, te[feats]).round(6)})
    out.to_csv("churn_scores.csv", index=False)
    print("churn_scores.csv", out.shape)


# ---------------------------------------------------------------- Part B
def part_b():
    print("=" * 30, "Part B")
    u = pd.read_csv(D + "usage.csv")
    f = ["monthly_spend_tg", "data_gb", "voice_min", "roaming_days", "topups_per_month"]
    # account_number is an identifier (no meaning as a number) -> dropped. Columns are on very
    # different scales (tenge vs GB vs minutes) -> standardise so no single column dominates distances.
    Z = StandardScaler().fit_transform(u[f])

    for k in range(2, 9):
        km = KMeans(k, n_init=20, random_state=SEED).fit(Z)
        bic = GaussianMixture(k, n_init=3, random_state=SEED).fit(Z).bic(Z)
        print(f"k={k}  silhouette={silhouette_score(Z, km.labels_):.3f}  inertia={km.inertia_:.0f}  GMM BIC={bic:.0f}")
    K = 4
    seg = KMeans(K, n_init=20, random_state=SEED).fit_predict(Z)
    u["segment"] = seg
    print(u.groupby("segment")[f].median().assign(n=u.segment.value_counts()))
    u[["customer_id", "segment"]].to_csv("segments.csv", index=False)

    # Suspicious records: the bill should follow from usage. Inside each segment fit a robust
    # (Huber) regression spend ~ usage and take the residual in robust z-units (MAD).
    g = ["data_gb", "voice_min", "roaming_days", "topups_per_month"]
    rz = pd.Series(0.0, index=u.index)
    for _, d in u.groupby("segment"):
        Xs = StandardScaler().fit_transform(d[g])
        res = d.monthly_spend_tg - HuberRegressor(max_iter=1000).fit(Xs, d.monthly_spend_tg).predict(Xs)
        mad = 1.4826 * np.median(np.abs(res - np.median(res)))
        rz[d.index] = res / mad
    u["abs_rz"] = rz.abs()
    srt = u.abs_rz.sort_values(ascending=False)
    print("largest |robust z| (rank 35..45):", srt.values[34:45].round(1))
    print("records with |z| > 6:", (srt > 6).sum())
    top = u.loc[srt.index[:40]]
    top[["customer_id"]].to_csv("unusual.csv", index=False)
    iso = -IsolationForest(n_estimators=500, random_state=SEED).fit(Z).score_samples(Z)
    print("overlap with IsolationForest top-40:", len(set(np.argsort(-iso)[:40]) & set(top.index)))
    print("unusual.csv", top.shape[0])


# ---------------------------------------------------------------- Part C
def part_c():
    print("=" * 30, "Part C")
    tr = pd.read_csv(D + "messages_train.csv")
    te = pd.read_csv(D + "messages_test.csv")
    desk = lambda s: s.str.extract(r"desk (\S+)\s*$")[0]
    print("train desk vs topic:\n", pd.crosstab(desk(tr.text), tr.topic))
    # The reference line is added by the helpdesk system, not written by the customer.
    # In train it encodes the label (desk = topic), in test the desks are spread evenly -> remove it.
    strip = lambda s: re.sub(r"\s*Ref \S+, desk \S+\s*$", "", s)
    X, y, Xt = tr.text.map(strip), tr.topic.values, te.text.map(strip)

    make = lambda: make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                                 LogisticRegression(C=1, max_iter=3000))
    res = []
    for rep in range(3):
        for tri, vai in StratifiedKFold(5, shuffle=True, random_state=rep).split(X, y):
            p = make().fit(X.iloc[tri], y[tri]).predict(X.iloc[vai])
            res.append(f1_score(y[vai], p, average="macro"))
    print(f"CV macro-F1 (ref line removed): mean {np.mean(res):.3f}, std {np.std(res):.3f}")
    with_ref = []
    for tri, vai in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        p = make().fit(tr.text.iloc[tri], y[tri]).predict(tr.text.iloc[vai])
        with_ref.append(f1_score(y[vai], p, average="macro"))
    print(f"CV macro-F1 if ref line kept: {np.mean(with_ref):.3f}  (inflated, shortcut)")

    m = make().fit(X, y)
    pred = m.predict(Xt)
    print("test: desk vs predicted topic:\n", pd.crosstab(desk(te.text), pred))
    vocab = m[0].get_feature_names_out()
    for i, c in enumerate(m[1].classes_):
        print(c, ":", ", ".join(vocab[np.argsort(-m[1].coef_[i])[:10]]))
    out = pd.DataFrame({"message_id": te.message_id, "topic": pred})
    out.to_csv("topics.csv", index=False)
    print("topics.csv", out.shape, out.topic.value_counts().to_dict())


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
