import pandas as pd, numpy as np, json, joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
d = pd.read_csv("raw/archive/diabetes_binary_health_indicators_BRFSS2015.csv")
F = ["HighBP","HighChol","BMI","Smoker","Stroke","HeartDiseaseorAttack","PhysActivity","Fruits","Veggies",
     "HvyAlcoholConsump","GenHlth","MentHlth","PhysHlth","DiffWalk","Sex","Age"]   # income/education/healthcare-access columns deliberately left out
X, y = d[F], d.Diabetes_binary
Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,stratify=y,random_state=1)
out = {"n":int(len(d)),"prevalence":float(y.mean())}
base = make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)).fit(Xtr[["Age","BMI"]],ytr)
out["auc_age_bmi_only"] = roc_auc_score(yte,base.predict_proba(Xte[["Age","BMI"]])[:,1])
lr = make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(Xtr,ytr); out["auc_logreg"]=roc_auc_score(yte,lr.predict_proba(Xte)[:,1])
gb = HistGradientBoostingClassifier(max_depth=4,learning_rate=0.06,max_iter=250,random_state=1).fit(Xtr,ytr)
p = gb.predict_proba(Xte)[:,1]; out["auc_gradboost"]=roc_auc_score(yte,p); out["brier"]=brier_score_loss(yte,p)
fpr,tpr,thr=roc_curve(yte,p); i=np.where(tpr>=0.80)[0][0]; T=float(thr[i]); pr=p>=T
out["op80"]={"threshold":T,"sens":float(pr[yte==1].mean()),"spec":float((~pr)[yte==0].mean()),"flagged":float(pr.mean())}
print(json.dumps(out,indent=1))
joblib.dump({"model":gb,"features":F,"threshold":T},"diabetes_model.joblib"); json.dump(out,open("diabetes_metrics.json","w"),indent=1)
