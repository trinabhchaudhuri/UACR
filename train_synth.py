"""Train a reader on synthetic strips and test it on a separate synthetic set. Compares with and without colour-card white balance."""
import sys, glob, csv, json, numpy as np, pandas as pd, cv2, joblib, layout
from features import pad_features_arr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import f1_score, confusion_matrix
def build(d, wb):
    lab = {r["file"]: r for r in csv.DictReader(open(f"{d}/labels.csv"))}; X, Y, miss = [], [], 0
    for fn, r in lab.items():
        res = layout.read(cv2.imread(f"{d}/{fn}"), wb=wb)
        A = pad_features_arr(res["pads"]["albumin"], min_px=80) if res else None; C = pad_features_arr(res["pads"]["creatinine"], min_px=80) if res else None
        if A is None or C is None: miss += 1; continue
        X.append({**{"A_" + k: v for k, v in A.items()}, **{"C_" + k: v for k, v in C.items()}}); Y.append((np.log(float(r["albumin_mg_per_L"])), np.log(float(r["creatinine_mmol_per_L"])), float(r["uacr_mg_per_g"])))
    return pd.DataFrame(X), np.array(Y), miss
def band(u): return np.where(u < 30, 0, np.where(u <= 300, 1, 2))
if __name__ == "__main__":
    out = {}
    for wb in (False, True):
        Xt, Yt, m1 = build("/home/claude/synth_train", wb); Xs, Ys, m2 = build("/home/claude/synth_test", wb)
        ma = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=0).fit(Xt, Yt[:, 0])
        mc = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=0).fit(Xt, Yt[:, 1])
        la, lc = ma.predict(Xs), mc.predict(Xs); u = np.exp(la) / (0.1131 * np.exp(lc)); tb, pb = band(Ys[:, 2]), band(u)
        out[wb] = dict(skipped=m1 + m2, albumin_log_rmse=float(np.sqrt(np.mean((la - Ys[:, 0]) ** 2))), creat_log_rmse=float(np.sqrt(np.mean((lc - Ys[:, 1]) ** 2))),
                       band_accuracy=float((tb == pb).mean()), macro_f1=float(f1_score(tb, pb, average="macro")), severe_called_safe=float(((tb == 2) & (pb == 0)).sum() / max((tb == 2).sum(), 1)),
                       within_one_band=float((abs(tb - pb) <= 1).mean()), confusion=confusion_matrix(tb, pb).tolist())
        print("white balance", wb, json.dumps(out[wb]))
        if wb: joblib.dump(dict(alb=ma, cre=mc, cols=list(Xt.columns)), "synth_reader.joblib")
    json.dump({str(k): v for k, v in out.items()}, open("synth_results.json", "w"), indent=1)
