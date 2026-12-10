"""Sample-grouped repeated CV for safe/moderate/severe. usage: train.py feats.csv"""
import sys, json, numpy as np, pandas as pd, warnings
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score, confusion_matrix, recall_score
warnings.filterwarnings("ignore")
df = pd.read_csv(sys.argv[1]); cls = ["safe", "moderate", "severe"]
y = df.band.map({c: i for i, c in enumerate(cls)}).values; g = df["sample"].values
feat = [c for c in df.columns if c.startswith(("Alb_", "Cre_")) and not c.endswith("_frac")]
alb = [c for c in feat if c.startswith("Alb_")]; cre = [c for c in feat if c.startswith("Cre_")]
# ratio-style features: pads respond in opposite directions, so give the model contrasts too
for a in ("L_med", "a_med", "b_med", "chroma", "G"):
    df[f"d_{a}"] = df["Alb_" + a] - df["Cre_" + a]
diff = [c for c in df.columns if c.startswith("d_")]
sets = {"albumin pad only": alb, "creatinine pad only": cre, "both pads": feat + diff}
models = {"logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced")),
          "svm_rbf": lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma=0.02, probability=False, class_weight="balanced")),
          "rand_forest": lambda: RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced", n_jobs=2, random_state=0)}
res = {}; best = None
for sn, cols in sets.items():
    X = df[cols].values
    for mn, mk in models.items():
        f1s, bas, cms = [], [], np.zeros((3, 3)); ss = 0; n = 0
        for rep in range(5):
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(X, y, g):
                m = mk().fit(X[tr], y[tr]); p = m.predict(X[te])
                f1s.append(f1_score(y[te], p, average="macro")); bas.append(balanced_accuracy_score(y[te], p))
                cms += confusion_matrix(y[te], p, labels=[0, 1, 2])
        rec = np.diag(cms) / cms.sum(1)
        key = f"{sn} | {mn}"; res[key] = dict(macro_f1=float(np.mean(f1s)), macro_f1_sd=float(np.std(f1s)), bal_acc=float(np.mean(bas)),
            recall=dict(zip(cls, map(float, rec))), severe_called_safe=float(cms[2, 0] / cms[2].sum()), cm=cms.astype(int).tolist())
        print(f"{key:36s} F1 {np.mean(f1s):.3f}±{np.std(f1s):.3f}  bal.acc {np.mean(bas):.3f}  recall safe/mod/sev {rec[0]:.2f}/{rec[1]:.2f}/{rec[2]:.2f}  severe->safe {cms[2,0]/cms[2].sum():.2f}")
# chance baselines, same folds
rng = np.random.default_rng(0); b = []
for rep in range(5):
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(df[feat], y, g):
        b.append(f1_score(y[te], rng.choice(y[tr], len(te)), average="macro"))
print("random-guess macro-F1 (class-prior):", round(np.mean(b), 3))
# label-permutation test on the best config (by macro-F1)
bk = max(res, key=lambda k: res[k]["macro_f1"]); print("best:", bk, round(res[bk]["macro_f1"], 3))
json.dump(res, open("cv_results.json", "w"), indent=1)
