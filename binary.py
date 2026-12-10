import sys, numpy as np, pandas as pd, warnings, json
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
warnings.filterwarnings("ignore")
df = pd.read_csv(sys.argv[1]); g = df["sample"].values
alb = [c for c in df.columns if c.startswith("Alb_") and not c.endswith("_frac")]
cre = [c for c in df.columns if c.startswith("Cre_") and not c.endswith("_frac")]
tasks = {"damaged (uACR>=30) vs safe": (df.uacr >= 30).astype(int).values, "severe (>300) vs rest": (df.uacr > 300).astype(int).values}
def oof(X, y, seed):
    p = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
        p[te] = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced")).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p
out = {}
for tn, y in tasks.items():
    for sn, cols in {"albumin pad": alb, "both pads": alb + cre}.items():
        X = df[cols].values; aucs = []; P = []
        for s in range(10): p = oof(X, y, s); aucs.append(roc_auc_score(y, p)); P.append(p)
        pm = np.mean(P, 0); fpr, tpr, thr = roc_curve(y, pm)
        i = np.argmax(tpr >= 0.90); 
        rng = np.random.default_rng(1); null = []
        for k in range(40):  # permute labels by sample, keep photo groups intact
            ps = {s: v for s, v in zip(np.unique(g), rng.permutation([y[g == s][0] for s in np.unique(g)]))}
            yp = np.array([ps[s] for s in g]); null.append(roc_auc_score(yp, oof(X, yp, k)))
        out[f"{tn} | {sn}"] = dict(auc=float(np.mean(aucs)), sd=float(np.std(aucs)), sens_at_pt=float(tpr[i]), spec_at_pt=float(1 - fpr[i]), null95=float(np.percentile(null, 95)))
        print(f"{tn:28s} {sn:12s} AUC {np.mean(aucs):.3f}±{np.std(aucs):.3f} | at 90% sens: spec {1-fpr[i]:.2f} | shuffled-label AUC 95th pct {np.percentile(null,95):.3f}")
json.dump(out, open("binary_results.json", "w"), indent=1)
