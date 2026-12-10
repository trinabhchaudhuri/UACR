"""Pad colour features from the cropped circular pad photos. usage: features.py IMAGES_DIR LABELS_XLSX OUT_CSV"""
import sys, re, glob, os
import numpy as np, pandas as pd, cv2

def pad_features(path):
    return pad_features_arr(cv2.imread(path))

def pad_features_arr(bgr, min_px=1000):
    h, w = bgr.shape[:2]
    # pad = pixels that are not (near-)white background; keep a central disc to avoid the rim
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255; lab[..., 1] -= 128; lab[..., 2] -= 128
    nonwhite = ~((bgr.min(axis=2) > 245))
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(yy - h / 2, xx - w / 2)
    m = nonwhite & (r < 0.35 * min(h, w))
    px = lab[m]
    if len(px) < min_px: return None
    f = {}
    for i, n in enumerate("Lab"):
        v = px[:, i]
        f[n + "_med"] = np.median(v); f[n + "_mean"] = v.mean(); f[n + "_std"] = v.std()
        f[n + "_p10"], f[n + "_p90"] = np.percentile(v, [10, 90])
    f["chroma"] = np.median(np.hypot(px[:, 1], px[:, 2])); f["hue"] = np.degrees(np.arctan2(np.median(px[:, 2]), np.median(px[:, 1])))
    rgb = bgr[m][:, ::-1].astype(np.float32)
    f["R"], f["G"], f["B"] = np.median(rgb, axis=0)
    f["frac"] = m.sum() / (np.pi * (0.35 * min(h, w)) ** 2)
    return f

if __name__ == "__main__":
    d, xl, out = sys.argv[1:4]
    lab = pd.read_excel(xl)
    rows = {}
    for p in sorted(glob.glob(os.path.join(d, "*.PNG"))):
        m = re.match(r"(\d+)_([\d.]+)_(\d+)_(Albumin|Creatinin)_HighRes", os.path.basename(p))
        if not m: continue
        run, lux, samp, assay = m.groups(); key = (int(run), int(samp))
        f = pad_features(p)
        if f is None: print("skip", p); continue
        e = rows.setdefault(key, {"run": int(run), "sample": int(samp), "lux": float(lux)})
        for k, v in f.items(): e[f"{assay[:3]}_{k}"] = v
    df = pd.DataFrame(rows.values()).dropna()
    df = df.merge(lab.rename(columns={"No Sampel": "sample", "UACR Cobas (mg/g Cr)": "uacr", "eGFR (mL/menit/1,73 m2)": "egfr"})[["sample", "uacr", "egfr"]], on="sample", how="inner")
    df["band"] = pd.cut(df.uacr, [-1, 29.9999, 300, 1e12], labels=["safe", "moderate", "severe"])
    df.to_csv(out, index=False); print(df.shape, df.sample.nunique() if False else df["sample"].nunique(), df.band.value_counts().to_dict())
