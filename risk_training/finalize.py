"""Fit the explainable (logistic) final models and bundle everything the app needs."""
import pandas as pd, numpy as np, joblib, json
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
dm = pd.read_csv("nhanes_diabetics.csv"); dm.loc[dm.dia<30,"dia"]=np.nan; dm.loc[dm.sys<60,"sys"]=np.nan
A = ["age","male","bmi","waist","sys","dia","duration","insulin","pills","retinopathy"]; B = A+["hba1c"]
def lr(): return Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler()),("m",LogisticRegression(C=0.3,max_iter=3000))])
kA, kB = lr().fit(dm[A],dm.kidney), lr().fit(dm[B],dm.kidney)
prep = Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler())]).fit(dm[A])
nn = NearestNeighbors(n_neighbors=100).fit(prep.transform(dm[A]))
# diabetes (BRFSS) explainable logistic model
d = pd.read_csv("raw/archive/diabetes_binary_health_indicators_BRFSS2015.csv")
F = json.load(open("diabetes_metrics.json")) and ["HighBP","HighChol","BMI","Smoker","Stroke","HeartDiseaseorAttack","PhysActivity","Fruits","Veggies","HvyAlcoholConsump","GenHlth","MentHlth","PhysHlth","DiffWalk","Sex","Age"]
Xtr,Xte,ytr,yte = train_test_split(d[F],d.Diabetes_binary,test_size=0.2,stratify=d.Diabetes_binary,random_state=1)
dl = Pipeline([("s",StandardScaler()),("m",LogisticRegression(max_iter=1000))]).fit(Xtr,ytr)
p = dl.predict_proba(Xte)[:,1]; fpr,tpr,thr = roc_curve(yte,p); T = float(thr[np.where(tpr>=0.80)[0][0]])
print("diabetes LR holdout AUC %.3f, threshold(80%% sens) %.3f"%(roc_auc_score(yte,p),T))
d["_p"]=dl.predict_proba(d[F])[:,1]
joblib.dump({"kA":kA,"kB":kB,"A":A,"B":B,"prep":prep,"nn":nn,"ref":dm[A+["kidney"]].reset_index(drop=True),
             "k_prev":float(dm.kidney.mean()),"k_cuts":[0.18,0.36],
             "dl":dl,"F":F,"d_thr":T,"d_prev":float(d.Diabetes_binary.mean()),
             "brfss":d[["Age","Sex","BMI","HighBP","Diabetes_binary"]].copy()},"models.joblib")
