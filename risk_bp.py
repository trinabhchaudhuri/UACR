"""Questionnaire risk demo.  python app_risk.py -> http://localhost:5002"""
import os, joblib, numpy as np, pandas as pd
from flask import Blueprint, jsonify, render_template_string, request
M = joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "risk_models.joblib")); bp = Blueprint("risk", __name__)
NAMES = {"age":"Age","male":"Sex (male)","bmi":"BMI","waist":"Waist size","sys":"Systolic blood pressure","dia":"Diastolic blood pressure","duration":"Years with diabetes",
         "insulin":"Uses insulin","pills":"Takes diabetes pills","retinopathy":"Diabetic eye disease","hba1c":"HbA1c",
         "HighBP":"High blood pressure","HighChol":"High cholesterol","BMI":"BMI","Smoker":"Smoking history","Stroke":"Past stroke","HeartDiseaseorAttack":"Heart disease/attack",
         "PhysActivity":"Physical activity","Fruits":"Daily fruit","Veggies":"Daily vegetables","HvyAlcoholConsump":"Heavy drinking","GenHlth":"Self-rated health",
         "MentHlth":"Poor mental-health days","PhysHlth":"Poor physical-health days","DiffWalk":"Difficulty walking","Sex":"Sex (male)","Age":"Age group"}
def num(d,k):
    v = d.get(k); 
    try: return float(v) if v not in (None,"") else np.nan
    except: return np.nan
def drivers(pipe, row, cols, top=4):
    s, lr = pipe.named_steps["s"], pipe.named_steps["m"]
    x = row[cols]
    if "i" in pipe.named_steps: x = pipe.named_steps["i"].transform(x)
    z = s.transform(x)[0]*lr.coef_[0]; o = np.argsort(-np.abs(z))[:top]
    return [{"factor":NAMES[cols[i]],"direction":"up" if z[i]>0 else "down"} for i in o]
def age_cat(a): return int(np.clip((a-18)//5+1, 1, 13)) if a<80 else 13
@bp.post("/diabetes")
def diabetes():
    d = request.get_json(force=True); h, w = num(d,"height"), num(d,"weight")
    if not (h>0 and w>0): return jsonify(error="Enter height and weight."), 400
    bmi = w/((h/100)**2); age = num(d,"age"); ac = age_cat(age)
    row = pd.DataFrame([{"HighBP":num(d,"HighBP"),"HighChol":num(d,"HighChol"),"BMI":bmi,"Smoker":num(d,"Smoker"),"Stroke":num(d,"Stroke"),
        "HeartDiseaseorAttack":num(d,"Heart"),"PhysActivity":num(d,"PhysActivity"),"Fruits":num(d,"Fruits"),"Veggies":num(d,"Veggies"),
        "HvyAlcoholConsump":num(d,"Alcohol"),"GenHlth":num(d,"GenHlth"),"MentHlth":num(d,"MentHlth"),"PhysHlth":num(d,"PhysHlth"),
        "DiffWalk":num(d,"DiffWalk"),"Sex":num(d,"Sex"),"Age":ac}])[M["F"]]
    if row.isna().any(axis=None): return jsonify(error="Please answer every question."), 400
    p = float(M["dl"].predict_proba(row)[0,1]); b = M["brfss"]
    sim = b[(b.Sex==row.Sex[0])&(b.Age.between(ac-1,ac+1))&(b.BMI.between(bmi-3,bmi+3))&(b.HighBP==row.HighBP[0])]
    tier = "HIGHER" if p>=M["d_thr"] else "LOWER"
    msg = ("Higher than most people your age. Get a fasting blood glucose or HbA1c test." if tier=="HIGHER"
           else "Lower risk on these answers. A blood test is still the only way to confirm; recheck yearly if you have risk factors.")
    return jsonify(risk=round(p,3), tier=tier, message=msg, bmi=round(bmi,1), drivers=drivers(M["dl"],row,M["F"]),
                   similar={"n":int(len(sim)),"pct":round(float(sim.Diabetes_binary.mean())*100,1) if len(sim)>=30 else None,"overall":round(M["d_prev"]*100,1)})
@bp.post("/kidney")
def kidney():
    d = request.get_json(force=True); h, w = num(d,"height"), num(d,"weight")
    bmi = w/((h/100)**2) if h>0 and w>0 else np.nan
    row = pd.DataFrame([{"age":num(d,"age"),"male":num(d,"male"),"bmi":bmi,"waist":num(d,"waist"),"sys":num(d,"sys"),"dia":num(d,"dia"),
        "duration":num(d,"duration"),"insulin":num(d,"insulin"),"pills":num(d,"pills"),"retinopathy":num(d,"retinopathy"),"hba1c":num(d,"hba1c")}])
    if np.isnan(row[["age","male"]]).any(axis=None): return jsonify(error="Age and sex are required."), 400
    use_b = not np.isnan(row.hba1c[0]); cols = M["B"] if use_b else M["A"]; pipe = M["kB"] if use_b else M["kA"]
    p = float(pipe.predict_proba(row[cols])[0,1]); lo, hi = M["k_cuts"]
    tier = "HIGHER" if p>=hi else "MODERATE" if p>=lo else "LOWER"
    msg = {"HIGHER":"Higher risk of kidney damage. Prioritise a urine albumin-to-creatinine (uACR) test and kidney blood test (eGFR).",
           "MODERATE":"Moderate risk. Include the urine uACR test at the next check-up.",
           "LOWER":"Lower risk on these answers, but even here about 1 in 8 diabetics had kidney damage. Do the yearly uACR test."}[tier]
    ids = M["nn"].kneighbors(M["prep"].transform(row[M["A"]].fillna(M["ref"][M["A"]].median())),return_distance=False)[0]
    sim = M["ref"].iloc[ids]
    filled = [NAMES[c] for c in cols if np.isnan(row[c][0])]
    return jsonify(risk=round(p,3), tier=tier, message=msg, with_hba1c=use_b, drivers=drivers(pipe,row,cols),
                   similar={"n":100,"cases":int(sim.kidney.sum()),"overall":round(M["k_prev"]*100,1)}, estimated=filled)
@bp.get("/risk")
def index(): return render_template_string(PAGE)
PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NephroScreen Risk</title><style>
:root{--ink:#10283d;--mut:#5d6d7e;--line:#dbe3ec;--bg:#f4f7fb;--blue:#1f6feb;--red:#c0392b;--amb:#d98e04;--grn:#1e8e5a}*{box-sizing:border-box}
body{margin:0;font:15px/1.45 system-ui,Segoe UI,Roboto,sans-serif;color:var(--ink);background:var(--bg)}header{padding:20px 28px;background:#fff;border-bottom:1px solid var(--line)}
h1{margin:0;font-size:22px}h1 span{color:var(--blue)}header p{margin:4px 0 0;color:var(--mut)}
.tabs{max-width:1100px;margin:18px auto 0;padding:0 18px;display:flex;gap:8px}.tabs button{padding:9px 16px;border:1px solid var(--line);background:#fff;border-radius:8px;font:inherit;cursor:pointer;color:var(--ink)}
.tabs button.on{background:var(--blue);color:#fff;border-color:var(--blue)}main{display:grid;grid-template-columns:1.2fr 1fr;gap:20px;max-width:1100px;margin:14px auto 30px;padding:0 18px}
@media(max-width:860px){main{grid-template-columns:1fr}}.card{background:#fff;border:1px solid var(--line);border-radius:12px;padding:18px}
h2{font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:var(--mut);margin:0 0 12px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
label{display:block;font-size:12.5px;color:var(--mut);margin-bottom:3px}input,select{width:100%;padding:8px 9px;border:1px solid var(--line);border-radius:8px;font:inherit;background:#fff}
button.go{margin-top:16px;padding:10px 18px;border-radius:8px;border:1px solid var(--blue);background:var(--blue);color:#fff;font:inherit;font-weight:600;cursor:pointer}
#pct{font-size:42px;font-weight:700}#tier{display:inline-block;padding:3px 10px;border-radius:99px;color:#fff;font-weight:700;font-size:12px;margin-left:8px;vertical-align:middle}
#gauge{height:12px;border-radius:6px;background:linear-gradient(90deg,var(--grn),var(--amb),var(--red));position:relative;margin:12px 0 6px}#pin{position:absolute;top:-5px;width:4px;height:22px;background:var(--ink);border-radius:2px;left:0;transition:left .4s}
.small{font-size:12.5px;color:var(--mut)}ul{padding-left:18px;margin:6px 0}.box{margin-top:12px;padding:10px 12px;border-radius:8px;background:#eef4ff;border:1px solid #cfe0fb}
.warn{margin-top:14px;padding:10px 12px;border-radius:8px;background:#fff6e5;border:1px solid #f0d9a8;font-size:12.5px}.err{color:var(--red);font-weight:600}.hide{display:none}</style></head><body>
<header><h1>Nephro<span>Screen</span> Risk · questionnaire screen</h1><p>Answer a few questions. The model compares you with thousands of people in public health surveys and says who should get tested first.</p></header>
<div style="max-width:1100px;margin:10px auto 0;padding:0 18px;font-size:14px"><a href="/">Strip reader</a> · <b>Risk questionnaire</b></div>
<div class="tabs"><button id="t1" class="on" onclick="tab(1)">1 · Diabetes risk</button><button id="t2" onclick="tab(2)">2 · Kidney damage risk (people with diabetes)</button></div>
<main><div class="card">
<form id="f1"><h2>Diabetes risk questionnaire</h2><div class="grid">
<div><label>Age (years)</label><input name="age" type="number" value="50" required></div>
<div><label>Sex</label><select name="Sex"><option value="0">Female</option><option value="1">Male</option></select></div>
<div><label>Height (cm)</label><input name="height" type="number" value="165" required></div><div><label>Weight (kg)</label><input name="weight" type="number" value="75" required></div>
<div><label>High blood pressure (told by doctor)</label><select name="HighBP"><option value="0">No</option><option value="1">Yes</option></select></div>
<div><label>High cholesterol (told by doctor)</label><select name="HighChol"><option value="0">No</option><option value="1">Yes</option></select></div>
<div><label>Smoked 100+ cigarettes in life</label><select name="Smoker"><option value="0">No</option><option value="1">Yes</option></select></div>
<div><label>Any physical activity, past 30 days</label><select name="PhysActivity"><option value="1">Yes</option><option value="0">No</option></select></div>
<div><label>Fruit at least once a day</label><select name="Fruits"><option value="1">Yes</option><option value="0">No</option></select></div>
<div><label>Vegetables at least once a day</label><select name="Veggies"><option value="1">Yes</option><option value="0">No</option></select></div>
<div><label>Heavy drinking</label><select name="Alcohol"><option value="0">No</option><option value="1">Yes</option></select></div>
<div><label>Past stroke</label><select name="Stroke"><option value="0">No</option><option value="1">Yes</option></select></div>
<div><label>Heart disease or heart attack</label><select name="Heart"><option value="0">No</option><option value="1">Yes</option></select></div>
<div><label>Difficulty walking or climbing stairs</label><select name="DiffWalk"><option value="0">No</option><option value="1">Yes</option></select></div>
<div><label>General health</label><select name="GenHlth"><option value="1">Excellent</option><option value="2">Very good</option><option value="3" selected>Good</option><option value="4">Fair</option><option value="5">Poor</option></select></div>
<div><label>Bad mental-health days (of last 30)</label><input name="MentHlth" type="number" min="0" max="30" value="0"></div>
<div><label>Bad physical-health days (of last 30)</label><input name="PhysHlth" type="number" min="0" max="30" value="0"></div></div>
<button class="go">Calculate</button></form>
<form id="f2" class="hide"><h2>Kidney damage risk · for people already diagnosed with diabetes</h2><div class="grid">
<div><label>Age (years)</label><input name="age" type="number" value="58" required></div><div><label>Sex</label><select name="male"><option value="0">Female</option><option value="1">Male</option></select></div>
<div><label>Height (cm)</label><input name="height" type="number" value="165"></div><div><label>Weight (kg)</label><input name="weight" type="number" value="80"></div>
<div><label>Waist (cm, optional)</label><input name="waist" type="number"></div><div><label>Years since diabetes diagnosis (optional)</label><input name="duration" type="number" value="8"></div>
<div><label>Blood pressure, top number (mmHg)</label><input name="sys" type="number" value="138"></div><div><label>Blood pressure, bottom number</label><input name="dia" type="number" value="82"></div>
<div><label>Takes insulin</label><select name="insulin"><option value="0">No</option><option value="1">Yes</option></select></div><div><label>Takes diabetes pills</label><select name="pills"><option value="1">Yes</option><option value="0">No</option></select></div>
<div><label>Diabetes has affected eyes</label><select name="retinopathy"><option value="">Don't know</option><option value="0">No</option><option value="1">Yes</option></select></div>
<div><label>Latest HbA1c % (optional, improves accuracy)</label><input name="hba1c" type="number" step="0.1"></div></div>
<button class="go">Calculate</button></form></div>
<div><div class="card"><h2>Result</h2><div id="res" class="small">Fill the form and press Calculate.</div></div>
<div class="card" style="margin-top:14px"><h2>How accurate is this?</h2><div id="stats" class="small">Loading…</div></div>
<div class="warn"><b>Research prototype, not a diagnosis.</b> Trained on US survey data (BRFSS 2015, NHANES 2015-16), which may not match Indian patients. The urine albumin-to-creatinine test (uACR) is the way to confirm kidney damage; a blood test confirms diabetes. <a href="/disclaimer">Read the full disclaimer</a></div></div></main>
<script>
let cur=1;function tab(n){cur=n;f1.classList.toggle('hide',n!=1);f2.classList.toggle('hide',n!=2);t1.classList.toggle('on',n==1);t2.classList.toggle('on',n==2);res.innerHTML='Fill the form and press Calculate.'}
const col={HIGHER:'var(--red)',MODERATE:'var(--amb)',LOWER:'var(--grn)'};
async function send(e,url){e.preventDefault();res.textContent='Calculating…';const r=await(await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(Object.fromEntries(new FormData(e.target)))})).json();
 if(r.error){res.innerHTML='<span class="err">'+r.error+'</span>';return}
 const s=r.similar;let sim=url=='/kidney'?`Among the <b>100 people with diabetes most similar to you</b> in a US national survey, <b>${s.cases}</b> had kidney damage (average for all: ${s.overall}%).`
  :(s.pct!==null?`Among <b>${s.n.toLocaleString()} survey respondents like you</b> (same sex, similar age, BMI and blood pressure), <b>${s.pct}%</b> had diabetes or prediabetes (average for all: ${s.overall}%).`:'');
 res.innerHTML=`<span id="pct">${Math.round(r.risk*100)}%</span><span id="tier" style="background:${col[r.tier]}">${r.tier}</span><div id="gauge"><div id="pin" style="left:calc(${Math.min(r.risk,1)*100}% - 2px)"></div></div>
 <div>${r.message}</div><ul><li class="small"><b>Main drivers</b></li>${r.drivers.map(x=>`<li>${x.factor} <span class="small">pushes risk ${x.direction}</span></li>`).join('')}</ul>
 <div class="box">${sim}</div>${r.estimated&&r.estimated.length?`<div class="small" style="margin-top:8px">Not provided, so typical values were used: ${r.estimated.join(', ')}.</div>`:''}
 ${r.with_hba1c?'<div class="small">HbA1c included.</div>':''}`}
f1.addEventListener('submit',e=>send(e,'/diabetes'));f2.addEventListener('submit',e=>send(e,'/kidney'));

fetch('/stats').then(r=>r.json()).then(S=>{const k=S.kidney_questionnaire,d=S.diabetes_questionnaire,t=k.tiers;stats.innerHTML=`
<b>Kidney damage (people with diabetes)</b><br>Tested on ${k.n} US adults with diabetes (${k.prevalence_pct}% had kidney damage). Score (AUC, 0.5 = coin flip, 1 = perfect): <b>${k.auc_questionnaire}</b> from the questionnaire, <b>${k.auc_with_hba1c}</b> with HbA1c; age alone ${k.auc_age_only}.
<ul><li>${t.LOWER.kidney_damage_pct}% of people rated LOWER had kidney damage</li><li>${t.MODERATE.kidney_damage_pct}% of MODERATE</li><li>${t.HIGHER.kidney_damage_pct}% of HIGHER</li></ul>
At the 80%-catch cut-off it flags ${k.flagged_pct}% of everyone, and only ${k.ppv_pct}% of those flagged really have damage. Healthy people correctly cleared: ${k.spec_pct}%.<br><br>
<b>Diabetes</b><br>Tested on ${d.n.toLocaleString()} survey respondents. AUC <b>${d.auc}</b> (age and BMI alone: ${d.auc_age_bmi_only}). At 80% catch it clears ${d.spec_pct}% of people without diabetes.<br><br>
<i>${k.source}. US data, not validated on Indian patients. A screening aid, not a diagnosis.</i>`});
</script></body></html>"""
