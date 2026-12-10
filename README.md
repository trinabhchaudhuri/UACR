# Open UACR strip screen

An open, low-cost way to screen for early kidney damage (albuminuria) in people with diabetes, from one phone photo of a printed two-pad strip. Built for Medathon'26, problem statement 10 (early diabetic nephropathy screening).

> **Research prototype, not a diagnosis.** The app screens, flags and refers. A lab urine albumin-to-creatinine ratio (uACR) and eGFR confirm. Treatment decisions stay with the doctor.

## What is in here

| Part | What it does |
|---|---|
| **Strip reader** (`/`) | Finds four corner markers on our own strip, straightens the photo, reads the albumin and creatinine pads, and returns the uACR band: under 30, 30-300, over 300 mg/g. Refuses to guess ("OUT OF RANGE") when pad colours don't match what it knows. |
| **Risk questionnaire** (`/risk`) | Diabetes risk and kidney-damage risk (for people with diabetes) from a short questionnaire, with the main drivers and "people like you" outcomes. |
| **Chat explainer** | Optional. Explains a result in plain words using a free Groq model. It only receives the band and estimates, never the photo. It does not diagnose. |
| **Accuracy panels** | Both pages show how accurate each part really is, including its limits. |
| **Strip design** | `strip_layout.json` (one config file), `make_sheet.py` (draws the printable artwork) and `STRIP_SPEC.md`. |
| **Simulator** | `synth.py` makes simulated dipped-strip photos (tilt, lighting, blur, noise) to test the software. |

## Run it

```
cp .env.example .env        # optional: put a Groq key in GROQ_API_KEY to turn on the chat box
docker compose up --build
```

Open http://localhost:5003 (strip reader) and http://localhost:5003/risk (questionnaire). Without Docker: `pip install -r requirements.txt` then `python app.py`.

## How accurate is it?

| Part | Result | What it means |
|---|---|---|
| Kidney-risk questionnaire | AUC 0.71 (0.76 with HbA1c); 927 US adults with diabetes, 5x5 cross-validation | In the highest-risk tier 52% had kidney damage, in the lowest 15% (overall 29%). Modest: it ranks who should get the urine test first. |
| Diabetes-risk questionnaire | AUC 0.82; 253,680 survey respondents | US data, not validated on Indian patients. |
| Strip reader, **real** paper pads | 3-band macro-F1 0.50 (guessing 0.34); damaged vs not AUC 0.76; 20% of severe called safe | Public dataset of 100 samples with lab uACR. This is a different pad design from our strip. |
| Strip reader, **simulated** strips | 92.7% correct band on 300 held-out simulated photos, no severe called safe | Uses assumed pad colours. It tests the software under bad lighting and tilt. **It is not real-world accuracy.** |

**Not yet done:** nothing has been tested on real urine on a strip we print ourselves. The strip chemistry, pad placement and calibration against lab uACR are the next steps. Until then the strip reader's band outputs are a demonstration of the pipeline.

## Design notes
- Everything about the strip layout lives in `strip_layout.json`. Change the strip, change one file.
- Corner markers (ArUco) place the pads; a printed white square sets white balance.
- A guard compares pad colours with the colours the model has seen and returns "OUT OF RANGE" instead of a number when they differ.
- `risk_training/` holds the scripts and metrics behind the questionnaire; `train*.py`, `binary.py`, `finalize.py`, `train_synth.py` train the strip reader (edit the data paths at the top).

## Data and credits
- Strip-reader band model: public paper-pad uACR dataset, [doditsuprianto/AI-on-paper-based-UACR-device-comparing-classical-ML-and-deep-learning-on-micropad-images](https://github.com/doditsuprianto/AI-on-paper-based-UACR-device-comparing-classical-ML-and-deep-learning-on-micropad-images) (data CC BY 4.0, code MIT).
- Cassette pad detector: Roboflow Universe datasets (CC BY 4.0), including a urine cassette set and TestStrip-Box-Only.
- Kidney-risk questionnaire: NHANES 2015-16 (US CDC). Diabetes-risk questionnaire: BRFSS 2015 (US CDC).

## Related work
Smartphone uACR tests already exist, for example Healthy.io's Minuteful Kidney and NeoDocs' kidney test. This project is an open, low-cost, India-focused take, not a replacement for those. The strip design here is our own draft.

## Licence
MIT. See `LICENSE`.
