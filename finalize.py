import pandas as pd, numpy as np, joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
df = pd.read_csv("feats.csv"); alb = [c for c in df.columns if c.startswith("Alb_") and not c.endswith("_frac")]
cre = [c for c in df.columns if c.startswith("Cre_") and not c.endswith("_frac")]
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced"))
m3 = mk().fit(df[alb], df.band.map({"safe": 0, "moderate": 1, "severe": 2}))
mb = mk().fit(df[alb], (df.uacr >= 30).astype(int))
joblib.dump(dict(m3=m3, mb=mb, alb=alb, cre=cre, creat_ref=df[cre].median().to_dict()), "model.joblib"); print("saved", len(df))
