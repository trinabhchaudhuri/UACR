"""Open UACR strip screen.  python app.py -> http://localhost:5003   (research prototype, not a diagnosis)
Upload ONE photo of the strip/cassette. The app finds the colour card, albumin pad and creatinine pad, reads the pad colours,
and flags the albumin-to-creatinine band."""
import os, json, urllib.request, urllib.error, base64, joblib, numpy as np, pandas as pd, cv2
from flask import Flask, jsonify, request, render_template_string
from features import pad_features_arr
import detector, layout, synth
from risk_bp import bp as risk_bp
SR = joblib.load("synth_reader.joblib")
M = joblib.load("model.joblib"); app = Flask(__name__); app.register_blueprint(risk_bp); CL = ["SAFE", "MODERATE", "SEVERE"]
COL = {0: (255, 0, 255), 1: (0, 200, 0), 2: (255, 200, 0), 3: (0, 220, 255), 4: (200, 200, 200), 5: (120, 120, 255)}
def crop(img, box, shrink=0.55):
    x0, y0, x1, y1 = box; cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * shrink, (y1 - y0) * shrink
    return img[int(cy - h / 2):int(cy + h / 2), int(cx - w / 2):int(cx + w / 2)]
def b64(vis):
    sc = 900 / max(vis.shape[:2]); vis = cv2.resize(vis, None, fx=sc, fy=sc) if sc < 1 else vis
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()
def score(A, C, ann, detections, how):
    if A is None: return jsonify(error="The albumin pad region was too small to read. Move the camera closer.", annotated=ann), 400
    x = pd.DataFrame([{("Alb_" + k): v for k, v in A.items()}])[M["alb"]]
    zmax = float(np.abs(M["m3"].named_steps["standardscaler"].transform(x)).max())
    if zmax > 5.0:   # training pairs: 99% had max |z| under 4.5; this pad's colour is outside what the band model has seen
        return jsonify(band="OUT OF RANGE", message="The pad was found, but its colour is outside the range this model was trained on (a different pad or reagent type), so no band is given. A lab uACR is needed.",
                       detections=detections, annotated=ann, out_of_range_score=round(zmax, 1), found_by=how,
                       note="The band model was trained on 100 paper-pad samples; it cannot read other pad types.")
    p3 = M["m3"].predict_proba(x)[0]; pd_ = float(M["mb"].predict_proba(x)[0, 1]); top = int(p3.argmax())
    flag = "UNCERTAIN" if p3.max() < 0.45 else CL[top]
    msg = {"SAFE": "Pad colour looks like no albuminuria (uACR under 30).", "MODERATE": "Pad colour suggests moderate albuminuria (uACR 30-300). Get a lab uACR.",
           "SEVERE": "Pad colour suggests high albuminuria (uACR over 300). See a doctor and get a lab uACR and eGFR.",
           "UNCERTAIN": "The colour sits between bands. Retake the photo or get a lab uACR."}[flag]
    return jsonify(band=flag, message=msg, probabilities=dict(zip(CL, [round(float(v), 2) for v in p3])), albuminuria_probability=round(pd_, 2),
                   detections=detections, found_by=how, creatinine_pad_rgb=[round(C[k]) for k in ("R", "G", "B")] if C else None, annotated=ann,
                   note="Experimental: the band model was trained on 100 paper-pad samples. Confirm with a lab uACR.")
def off_ramp(tab, F):   # distance (RGB) from the pad's mean colour to the nearest colour on the assumed ramp
    g = np.exp(np.linspace(np.log(tab[0][0]), np.log(tab[-1][0]), 200)); r = np.array([synth.ramp(tab, v) for v in g])
    return float(np.min(np.linalg.norm(r - np.array([F["R"], F["G"], F["B"]]), axis=1)))
def demo_score(A, C, ann):
    if A is None or C is None: return jsonify(error="A pad region was too small to read. Move the camera closer.", annotated=ann), 400
    dA, dC = off_ramp(synth.ALB, A), off_ramp(synth.CRE, C)
    if max(dA, dC) > 75:
        return jsonify(band="OUT OF RANGE", message="A pad colour does not match the demo colour ramp, so no band is given. A lab uACR is needed.", annotated=ann, found_by="strip layout (corner markers)",
                       note="DEMO calibration only: assumed pad colours, not measured on real strips.", off_ramp=[round(dA), round(dC)])
    x = pd.DataFrame([{**{"A_" + k: v for k, v in A.items()}, **{"C_" + k: v for k, v in C.items()}}])[SR["cols"]]
    alb = float(np.exp(SR["alb"].predict(x)[0])); cre = float(np.exp(SR["cre"].predict(x)[0])); u = alb / (0.1131 * cre)
    flag = "SAFE" if u < 30 else ("MODERATE" if u <= 300 else "SEVERE")
    msg = {"SAFE": "Looks like no albuminuria (uACR under 30 mg/g).", "MODERATE": "Suggests moderate albuminuria (uACR 30-300 mg/g). Get a lab uACR.", "SEVERE": "Suggests high albuminuria (uACR over 300 mg/g). See a doctor and get a lab uACR and eGFR."}[flag]
    return jsonify(band=flag, message=msg, estimates=dict(albumin_mg_per_L=round(alb, 1), creatinine_mmol_per_L=round(cre, 1), uacr_mg_per_g=round(u)), annotated=ann, found_by="strip layout (corner markers)",
                   note="DEMO: calibrated on SIMULATED strips (assumed pad colours), not on real urine. For testing the pipeline only. Confirm with a lab uACR.")
@app.post("/analyze")
def analyze():
    f = request.files.get("photo")
    if not f: return jsonify(error="Upload a photo of the strip."), 400
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None: return jsonify(error="Could not read that image."), 400
    res = layout.read(img, wb=True)              # our own strip: corner markers -> positions come from strip_layout.json; white square sets white balance
    if res is not None:
        A = pad_features_arr(res["pads"]["albumin"], min_px=80); C = pad_features_arr(res["pads"]["creatinine"], min_px=80)
        return demo_score(A, C, b64(layout.draw(img, res)))
    det = detector.detect(img)                   # fallback: cassette photos (box detector)
    if 1 not in det or 2 not in det:   # a uACR strip needs BOTH pads
        return jsonify(error="Strip not recognised. Use the Open UACR strip with all four corner markers in view, flat and in even light.", found=[detector.NAMES[k] for k in det if k < 4]), 400
    vis = img.copy(); lw = max(3, img.shape[1] // 250)
    for k, (b, s) in det.items():
        if k > 3: continue
        cv2.rectangle(vis, tuple(map(int, b[:2])), tuple(map(int, b[2:])), COL[k], lw)
        cv2.putText(vis, f"{detector.NAMES[k]} {s:.2f}", (int(b[0]) + 4, int(b[1]) + 4 + 3 * lw), cv2.FONT_HERSHEY_SIMPLEX, max(0.6, img.shape[1] / 1800), COL[k], max(2, lw // 2))
    A = pad_features_arr(crop(img, det[1][0]), min_px=80); C = pad_features_arr(crop(img, det[2][0]), min_px=80) if 2 in det else None
    return score(A, C, b64(vis), {detector.NAMES[k]: round(s, 2) for k, (b, s) in det.items() if k < 4}, "box detector (cassette)")
SYSTEM = ("You explain results from a research prototype that screens for albuminuria from a photo of a urine test strip. "
          "You are NOT a doctor. Never diagnose, never recommend medicines or doses, never say the result is safe or confirmed. "
          "Use only the result summary you are given. Explain in plain words what uACR is (urine albumin-to-creatinine ratio; under 30 mg/g normal, 30-300 moderately raised, over 300 severely raised), "
          "what the result may mean, and what to ask a doctor. Always say it is a screening estimate that must be confirmed with a lab uACR and eGFR. "
          "If the user describes severe symptoms (swelling, little urine, chest pain, breathlessness, confusion) tell them to seek medical care promptly. "
          "If a question is unrelated to kidney health or this test, politely decline. Keep answers short.")
@app.post("/chat")
def chat():
    key = os.environ.get("GROQ_API_KEY", "")
    if not key: return jsonify(error="Chat is off: GROQ_API_KEY is empty. Put it in the .env file and restart."), 503
    j = request.get_json(silent=True) or {}
    msgs = [{"role": m.get("role"), "content": str(m.get("content", ""))[:1500]} for m in (j.get("history") or [])[-8:] if m.get("role") in ("user", "assistant")]
    q = str(j.get("question", ""))[:1000].strip()
    if not q: return jsonify(error="Type a question."), 400
    ctx = json.dumps(j.get("result") or {})[:1500]     # band + estimates only: the photo is never sent
    body = json.dumps({"model": os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"), "temperature": 0.3, "max_tokens": 450,
                       "messages": [{"role": "system", "content": SYSTEM + " Result summary (JSON): " + ctx}] + msgs + [{"role": "user", "content": q}]}).encode()
    req = urllib.request.Request("https://api.groq.com/openai/v1/chat/completions", body, {"Content-Type": "application/json", "Authorization": "Bearer " + key, "User-Agent": "open-uacr/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=40) as r: out = json.load(r)
        return jsonify(answer=out["choices"][0]["message"]["content"])
    except urllib.error.HTTPError as e:
        try: why = json.load(e).get("error", {}).get("message", "")[:200]
        except Exception: why = ""
        return jsonify(error=f"Chat provider error {e.code}: {why} (check the key, GROQ_MODEL in .env, or the free-tier limit)."), 502
    except Exception: return jsonify(error="Could not reach the chat provider."), 502
@app.get("/stats")
def stats(): return jsonify(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stats.json"))))
DISC = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Disclaimer</title><body style="font:15px system-ui;max-width:760px;margin:30px auto;padding:0 16px;color:#10283d;line-height:1.5"><p><a href="/">Strip reader</a> · <a href="/risk">Risk questionnaire</a></p><h2>Disclaimer: read before using</h2>
<p>This tool is a <b>screening aid, not a diagnosis</b>. It is open-source research software and has not been validated on real urine samples. A result from the app cannot confirm or rule out kidney disease. Only a laboratory urine albumin-to-creatinine ratio (uACR) and an eGFR blood test, interpreted by a doctor, can do that.</p>
<p>A result of "no albuminuria" does <b>not</b> mean your kidneys are healthy. If you have diabetes, high blood pressure, or a family history of kidney disease, ask your doctor about regular lab testing whatever this app says.</p>
<h3>Things that can raise urine protein temporarily (false alarms)</h3><p>Do not test, or repeat the test on another day, if any of these apply:</p><ul><li>Heavy exercise in the last 24 hours</li><li>Fever or any acute illness</li><li>Urinary tract infection</li><li>Menstruation</li><li>Very high blood sugar today</li><li>Very high blood pressure today</li><li>A heart failure flare</li><li>Dehydration (it mainly changes how concentrated the urine is)</li></ul>
<p>A raised result under any of these conditions may not reflect lasting kidney damage. A persistently raised result should be confirmed with a lab test, usually on repeat samples a few weeks apart.</p>
<h3>Limits of this tool</h3><ul><li>The strip reader is calibrated on <b>simulated</b> strip photos. Its accuracy figures are software tests, not real-world performance.</li><li>The risk questionnaire gives a population-level estimate from public survey data. It cannot tell you your personal risk.</li><li>The chatbot only explains results in plain language. It does not diagnose, prescribe, or replace a clinician.</li><li>The strip page asks you to confirm the list above before it lets you analyze a photo. That is a self-report: the app cannot check it for you.</li></ul>
<p>If you feel unwell, have swelling, blood in your urine, or very high blood pressure, see a doctor. Do not wait for an app result.</p>"""
@app.get("/disclaimer")
def disclaimer(): return DISC
@app.get("/")
def index(): return render_template_string(PAGE)
PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Open UACR strip screen</title>
<style>body{font:15px system-ui;max-width:760px;margin:30px auto;padding:0 16px;color:#10283d}button{margin-left:10px;padding:10px 18px;border-radius:8px;border:0;background:#1f6feb;color:#fff;font-weight:600}
#r{margin-top:20px;padding:14px;border:1px solid #dbe3ec;border-radius:10px;display:none}.t{font-size:26px;font-weight:700}img{max-width:100%;border-radius:8px;margin-top:10px}.w{margin-top:18px;padding:10px;background:#fff6e5;border:1px solid #f0d9a8;border-radius:8px;font-size:13px}</style>
<h2>Kidney albuminuria strip screen</h2><p>Upload one photo of the whole strip or cassette. The app finds the pads and reads them.</p>
<p><b>Strip reader</b> · <a href="/risk">Risk questionnaire</a></p><div id=pre style="margin:14px 0;padding:12px;border:1px solid #dbe3ec;border-radius:10px"><b>Before you test: do any of these apply?</b><p style="margin:6px 0;font-size:13px">These can raise urine protein for a short time and give a false alarm.</p><label style="display:block;margin:4px 0"><input type=checkbox class=ck> Heavy exercise in the last 24 hours</label><label style="display:block;margin:4px 0"><input type=checkbox class=ck> Fever or any acute illness</label><label style="display:block;margin:4px 0"><input type=checkbox class=ck> Urinary tract infection</label><label style="display:block;margin:4px 0"><input type=checkbox class=ck> Menstruation</label><label style="display:block;margin:4px 0"><input type=checkbox class=ck> Very high blood sugar today</label><label style="display:block;margin:4px 0"><input type=checkbox class=ck> Very high blood pressure today</label><label style="display:block;margin:4px 0"><input type=checkbox class=ck> A heart failure flare</label><label style="display:block;margin:4px 0"><input type=checkbox class=ck> Dehydration (it mainly changes how concentrated the urine is)</label><label style="display:block;margin-top:8px;font-weight:600"><input type=checkbox id=nn> None of these apply to me today</label><div id=pw style="display:none;margin-top:8px;padding:8px;background:#fdecea;border:1px solid #f1b5ae;border-radius:8px;font-size:13px"><b>Don't test now.</b> Wait until it has passed, then test on another day. A result taken during any of these may not mean lasting kidney damage.</div></div><form id=f><input type=file name=photo accept=image/* required><button id=go type=submit>Analyze</button></form><div id=r></div>
<div class=w><b>Research prototype, not a diagnosis.</b> Accuracy is modest and not validated on real urine or on printed strips. A lab uACR and eGFR confirm. <a href="/disclaimer">Read the full disclaimer</a></div>
<script>
(function(){
const $=id=>document.getElementById(id);
const form=$('f'),out=$('r'),go=$('go'),nn=$('nn'),pw=$('pw');
const cks=Array.from(document.querySelectorAll('.ck'));
function anyTicked(){return cks.some(c=>c.checked)}
function sync(src){
  if(src===nn&&nn.checked)cks.forEach(c=>c.checked=false);
  if(src&&src!==nn&&src.checked)nn.checked=false;
  pw.style.display=anyTicked()?'block':'none';
  go.style.opacity=(nn.checked&&!anyTicked())?'1':'0.55';
}
cks.concat([nn]).forEach(c=>c.addEventListener('change',()=>sync(c)));
addEventListener('pageshow',()=>sync(null));sync(null);
function esc(t){return String(t).replace(/&/g,'&amp;').replace(/</g,'&lt;')}
function show(j){
  const im=j.annotated?'<img src="'+j.annotated+'">':'';
  if(j.error)return '<b style="color:#c0392b">'+esc(j.error)+'</b>'+im;
  let h='<div class=t>'+esc(j.band)+'</div><p>'+esc(j.message||'')+'</p>';
  if(j.estimates)h+='<p>Albumin '+j.estimates.albumin_mg_per_L+' mg/L · Creatinine '+j.estimates.creatinine_mmol_per_L+' mmol/L · uACR ≈ '+j.estimates.uacr_mg_per_g+' mg/g</p>';
  if(j.probabilities){
    h+='<p>Probabilities: '+Object.keys(j.probabilities).map(k=>k+' '+Math.round(j.probabilities[k]*100)+'%').join(' · ')+'<br>Chance of albuminuria (uACR 30+): '+Math.round(j.albuminuria_probability*100)+'%';
    if(j.detections)h+='<br>Found: '+Object.keys(j.detections).map(k=>k+' '+j.detections[k]).join(', ');
    h+='</p>';
  }
  return h+im+'<p><small>'+esc(j.note||'')+'</small></p>';
}
async function run(ev){
  if(ev)ev.preventDefault();
  out.style.display='block';
  if(!nn.checked||anyTicked()){out.innerHTML='<b style="color:#c0392b">Tick "None of these apply to me today" first (and untick anything above).</b>';return}
  const file=form.querySelector('input[type=file]');
  if(!file.files||!file.files.length){out.innerHTML='<b style="color:#c0392b">Choose a photo first.</b>';return}
  out.textContent='Analyzing…';go.disabled=true;
  try{
    const resp=await fetch('/analyze',{method:'POST',body:new FormData(form)});
    const text=await resp.text();let j;
    try{j=JSON.parse(text)}catch(e){out.innerHTML='<b style="color:#c0392b">Server error ('+resp.status+'): '+esc(text.slice(0,200))+'</b>';return}
    out.innerHTML=show(j);
    if(j.band){window.lastResult={band:j.band,estimates:j.estimates||null,note:j.note};const c=$('chat');if(c){c.style.display='block';$('log').innerHTML='';window.chatHist=[]}}
  }catch(err){out.innerHTML='<b style="color:#c0392b">Could not reach the app: '+esc(err)+'</b>'}
  finally{go.disabled=false}
}
form.addEventListener('submit',run);
})();
</script>
<div id=acc style="margin-top:20px;padding:12px;border:1px solid #dbe3ec;border-radius:10px"><b>How accurate is this?</b><div id=accb>Loading…</div></div>
<script>fetch('/stats').then(r=>r.json()).then(S=>{const p=S.photo_real_pads,m=S.photo_simulated_strip;accb.innerHTML=`<p><b>On real paper pads (public dataset, lab uACR, ${p.n_samples} samples):</b> band score (macro-F1) is <b>${p.macro_f1}</b> for the three bands (under 30 / 30-300 / over 300); random guessing scores ${p.chance_f1} and perfect is 1.0. It separates damaged (30+) from not damaged with AUC <b>${p.auc_damaged_vs_safe}</b> (shuffled labels reach ${p.auc_shuffle_95}). It called ${p.severe_called_safe_pct}% of severe cases "safe". Recall: safe ${p.recall.safe}, moderate ${p.recall.moderate}, severe ${p.recall.severe}.</p><p><b>On simulated strips (our design, assumed colours):</b> ${m.band_accuracy_pct}% right band on ${m.n_test} test photos, ${m.severe_called_safe_pct}% severe called safe. This checks the software under bad lighting and tilt. <b>It is not real-world accuracy.</b></p><p><small>No result here has been tested on real urine on our own printed strip. ${p.source}</small></p>`});</script>
<div id=chat style="display:none"><h3>Ask about this result</h3><div id=log></div><form id=cf><input id=q placeholder="e.g. What does uACR mean?" style="width:70%" required><button>Ask</button></form><small>AI explanation only. Not medical advice; confirm with a lab uACR.</small></div>
<script>
(function(){
const $=id=>document.getElementById(id);window.chatHist=[];
$('cf').addEventListener('submit',async e=>{e.preventDefault();const q=$('q'),log=$('log'),t=q.value;q.value='';
log.innerHTML+='<p><b>You:</b> '+t.replace(/</g,'&lt;')+'</p>';
let a;try{const j=await(await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:t,history:window.chatHist,result:window.lastResult||null})})).json();a=j.answer||j.error||'No answer'}catch(err){a='Chat failed: '+err}
log.innerHTML+='<p><b>Assistant:</b> '+String(a).replace(/</g,'&lt;')+'</p>';window.chatHist.push({role:'user',content:t},{role:'assistant',content:a})});
})();
</script>"""
if __name__ == "__main__": app.run(host="0.0.0.0", port=5003)
