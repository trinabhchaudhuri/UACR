"""Merge NHANES 2015-16 tables -> diabetic adults with a urine albumin/creatinine (uACR) label."""
import pandas as pd, numpy as np, glob
def rd(code): return pd.read_sas(glob.glob(f"raw/*{code}.xpt")[0], format="xport")
demo = rd("DEMO_I")[["SEQN","RIAGENDR","RIDAGEYR"]]
diq  = rd("DIQ_I")[["SEQN","DIQ010","DID040","DIQ050","DIQ070","DIQ080"]]
bpx  = rd("BPX_I"); bmx = rd("BMX_I")[["SEQN","BMXBMI","BMXWAIST"]]
ghb  = rd("GHB_I")[["SEQN","LBXGH"]]; acr = rd("ALB_CR_I")[["SEQN","URDACT"]]
sy = [c for c in bpx.columns if c.startswith("BPXSY")]; di = [c for c in bpx.columns if c.startswith("BPXDI")]
bpx["sys"] = bpx[sy].replace(0, np.nan).mean(axis=1); bpx["dia"] = bpx[di].replace(0, np.nan).mean(axis=1)
d = demo.merge(diq,on="SEQN",how="left").merge(bpx[["SEQN","sys","dia"]],on="SEQN",how="left") \
        .merge(bmx,on="SEQN",how="left").merge(ghb,on="SEQN",how="left").merge(acr,on="SEQN",how="left")
d = d.rename(columns={"RIAGENDR":"male","RIDAGEYR":"age","BMXBMI":"bmi","BMXWAIST":"waist","LBXGH":"hba1c","URDACT":"uacr"})
d["male"] = (d.male == 1).astype(int)
adult = d[d.age >= 18].copy()
adult["diabetic"] = ((adult.DIQ010 == 1) | (adult.hba1c >= 6.5)).astype(int)
print("adults", len(adult), "| diabetic", adult.diabetic.sum(), "| diabetic with uACR", adult[(adult.diabetic==1)&adult.uacr.notna()].shape[0])
dm = adult[(adult.diabetic==1) & adult.uacr.notna()].copy()
dm["kidney"] = (dm.uacr >= 30).astype(int)           # albuminuria (uACR >=30 mg/g): standard early-DKD marker
dm["duration"] = np.where(dm.DID040.between(1,100), (dm.age - dm.DID040).clip(lower=0), np.nan)
dm["insulin"] = (dm.DIQ050 == 1).astype(float); dm["pills"] = (dm.DIQ070 == 1).astype(float)
dm["retinopathy"] = dm.DIQ080.map({1:1.0, 2:0.0})
dm.drop(columns=["DIQ010","DID040","DIQ050","DIQ070","DIQ080"]).to_csv("nhanes_diabetics.csv", index=False)
adult.to_csv("nhanes_adults.csv", index=False)
print(dm.kidney.value_counts().to_dict(), "prevalence %.1f%%" % (100*dm.kidney.mean()))
print(dm[["age","bmi","waist","sys","dia","hba1c","duration","insulin","pills","retinopathy"]].describe().round(1).T[["count","mean","min","max"]])
