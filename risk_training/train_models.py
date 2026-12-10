import pandas as pd, numpy as np, json, joblib, warnings
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve
warnings.filterwarnings("ignore")
SEED = 7
dm = pd.read_csv("nhanes_diabetics.csv")
dm.loc[dm.dia < 30, "dia"] = np.nan; dm.loc[dm.sys < 60, "sys"] = np.nan          # drop impossible readings
y = dm.kidney.values
A = ["age","male","bmi","waist","sys","dia","duration","insulin","pills","retinopathy"]   # questionnaire + vitals, no lab
B = A + ["hba1c"]
def lr():  return Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler()),("m",LogisticRegression(C=0.3,max_iter=3000))])
def gb():  return Pipeline([("i",SimpleImputer(strategy="median")),("m",HistGradientBoostingClassifier(max_depth=3,learning_rate=0.04,max_iter=150,min_samples_leaf=25,random_state=SEED))])
def knn(): return Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler()),("m",KNeighborsClassifier(n_neighbors=100))])
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
def cvauc(make, cols):
    a=[]
    for tr,te in cv.split(dm,y):
        m=make().fit(dm.iloc[tr][cols],y[tr]); a.append(roc_auc_score(y[te],m.predict_proba(dm.iloc[te][cols])[:,1]))
    return round(float(np.mean(a)),3), round(float(np.std(a)),3)
res = {}
for nm,mk,cols in [("Age only",lr,["age"]),("Age + systolic BP",lr,["age","sys"]),("LogReg: questionnaire+vitals",lr,A),
                   ("GradBoost: questionnaire+vitals",gb,A),("kNN 'people like you': questionnaire+vitals",knn,A),
                   ("LogReg: + HbA1c",lr,B),("GradBoost: + HbA1c",gb,B)]:
    res[nm]=cvauc(mk,cols); print(f"{nm:48s} AUC {res[nm][0]} ± {res[nm][1]}")
# operating point for the chosen model (LogReg A): out-of-fold predictions
oof = cross_val_predict(lr(), dm[A], y, cv=StratifiedKFold(5,shuffle=True,random_state=SEED), method="predict_proba")[:,1]
fpr,tpr,thr = roc_curve(y,oof); i=np.where(tpr>=0.80)[0][0]; T=float(thr[i])
pred=oof>=T; sens=pred[y==1].mean(); spec=(~pred)[y==0].mean(); ppv=y[pred].mean(); frac=pred.mean()
print(f"cut-off {T:.3f}: sens {sens:.2f} spec {spec:.2f} PPV {ppv:.2f} NPV {y[~pred].__rsub__(1).mean():.2f}; flags {frac:.0%} of patients; baseline prevalence {y.mean():.2f}")
bins=pd.qcut(oof,5,labels=False,duplicates="drop")
cal=pd.DataFrame({"pred":oof,"obs":y,"bin":bins}).groupby("bin").mean().round(3); print("calibration by risk quintile\n",cal)
print("Brier",round(brier_score_loss(y,oof),3),"vs prevalence-only",round(brier_score_loss(y,np.full(len(y),y.mean())),3))
# final models
final_lr=lr().fit(dm[A],y); final_knn=knn().fit(dm[A],y)
coef=pd.Series(final_lr.named_steps["m"].coef_[0],index=A).sort_values(key=abs,ascending=False).round(2); print("standardised coefficients\n",coef)
joblib.dump({"lr":final_lr,"features":A,"threshold":T,"medians":dm[A].median().to_dict(),
             "ref":dm[A+["kidney"]].to_dict(orient="list")},"kidney_model.joblib")
json.dump({"n":int(len(dm)),"prevalence":float(y.mean()),"cv_auc":res,"operating_point":{"threshold":T,"sens":float(sens),"spec":float(spec),"ppv":float(ppv),"flagged_fraction":float(frac)},
           "coef":coef.to_dict()},open("kidney_metrics.json","w"),indent=1)
