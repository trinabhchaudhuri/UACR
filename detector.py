"""ONNX pad detector: whole photo -> boxes for colour card, protein/albumin pad, creatinine pad, cassette."""
import os, numpy as np, cv2, onnxruntime as ort
NAMES = ["color_card", "albumin_pad", "creatinine_pad", "cassette", "other_pad", "ref_colour"]   # model's 'protein_pad' is the albumin/protein reagent pad
S = 416
_sess = None
def sess():
    global _sess
    if _sess is None: _sess = ort.InferenceSession(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pad_detector.onnx"), providers=["CPUExecutionProvider"])
    return _sess
def detect(bgr, conf=0.25, iou=0.5):
    h, w = bgr.shape[:2]; r = min(S / h, S / w); nh, nw = round(h * r), round(w * r)
    canvas = np.full((S, S, 3), 114, np.uint8); py, px = (S - nh) // 2, (S - nw) // 2
    canvas[py:py + nh, px:px + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
    out = sess().run(None, {sess().get_inputs()[0].name: x})[0][0].T          # (N, 4+nc)
    sc = out[:, 4:]; cls = sc.argmax(1); conf_ = sc.max(1); k = conf_ >= conf
    out, cls, conf_ = out[k], cls[k], conf_[k]
    boxes = np.stack([out[:, 0] - out[:, 2] / 2, out[:, 1] - out[:, 3] / 2, out[:, 2], out[:, 3]], 1)
    best = {}
    for c in np.unique(cls):
        m = cls == c; b, s = boxes[m], conf_[m]; i = int(s.argmax())
        x0, y0 = (b[i, 0] - px) / r, (b[i, 1] - py) / r
        best[int(c)] = ([float(np.clip(x0, 0, w)), float(np.clip(y0, 0, h)), float(np.clip(x0 + b[i, 2] / r, 0, w)), float(np.clip(y0 + b[i, 3] / r, 0, h))], float(s[i]))
    return best
