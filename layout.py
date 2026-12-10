"""Reads a strip from its layout file: find the 4 corner markers, straighten the strip, cut out the pads at the configured positions.
Changing the strip design = editing strip_layout.json only."""
import json, os, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
CARD_RGB = {"white": (255, 255, 255), "grey50": (128, 128, 128), "red": (200, 30, 40), "green": (30, 150, 60), "blue": (30, 70, 190), "yellow": (240, 200, 20)}
def load(path=None):
    with open(path or os.path.join(HERE, "strip_layout.json")) as f: return json.load(f)
def _detector(L):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, L["aruco_dict"]))
    return cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
def read(img, L=None, wb=None):
    """Returns dict(pads={name: bgr crop}, boxes={name: (cx,cy,r) in photo px}, markers=[...], rectified=bgr) or None if the 4 markers aren't all found."""
    L = L or load(); k = L["px_per_mm"]
    corners, ids, _ = _detector(L).detectMarkers(img)
    if ids is None: return None
    found = {int(i): c.reshape(4, 2) for i, c in zip(ids.flatten(), corners)}
    want = {f["id"]: f for f in L["fiducials"]}
    if not all(i in found for i in want): return None
    src, dst = [], []
    for i, f in want.items():
        cx, cy = f["centre_mm"]; h = f["size_mm"] / 2
        for (px, py), (dx, dy) in zip(found[i], [(-h, -h), (h, -h), (h, h), (-h, h)]):   # aruco corner order: TL, TR, BR, BL
            src.append([px, py]); dst.append([(cx + dx) * k, (cy + dy) * k])
    H, _ = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, 3.0)
    if H is None: return None
    W, Hh = int(L["size_mm"][0] * k), int(L["size_mm"][1] * k)
    rect = cv2.warpPerspective(img, H, (W, Hh), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    Hi = np.linalg.inv(H); pads, boxes = {}, {}
    for name, p in L["pads"].items():
        cx, cy, r = p["centre_mm"][0] * k, p["centre_mm"][1] * k, p["radius_mm"] * k
        pads[name] = rect[int(cy - r):int(cy + r), int(cx - r):int(cx + r)]
        q = cv2.perspectiveTransform(np.float32([[[cx, cy]], [[cx + r, cy]]]), Hi).reshape(2, 2)
        boxes[name] = (float(q[0, 0]), float(q[0, 1]), float(np.linalg.norm(q[1] - q[0])))
    wb = L.get("white_balance_from_card", False) if wb is None else wb
    if wb:   # per-channel gain so the printed white square reads as white
        c0 = L["colour_card"]; n = len(c0["squares"]); span = n * c0["square_mm"] + (n - 1) * c0["gap_mm"]; xs = (L["size_mm"][0] - span) / 2
        j = c0["squares"].index("white"); cx = (xs + j * (c0["square_mm"] + c0["gap_mm"]) + c0["square_mm"] / 2) * k; cy = c0["y_mm"] * k; h = c0["square_mm"] * k * 0.3
        wm = rect[int(cy - h):int(cy + h), int(cx - h):int(cx + h)].reshape(-1, 3).mean(0)
        g = 245.0 / np.maximum(wm, 1); rect = np.clip(rect * g, 0, 255).astype(np.uint8)
        for name, p in L["pads"].items():
            cx, cy, r = p["centre_mm"][0] * k, p["centre_mm"][1] * k, p["radius_mm"] * k; pads[name] = rect[int(cy - r):int(cy + r), int(cx - r):int(cx + r)]
    card = {}
    c = L.get("colour_card")
    if c:
        n = len(c["squares"]); span = n * c["square_mm"] + (n - 1) * c["gap_mm"]; x0 = (L["size_mm"][0] - span) / 2
        for j, nm in enumerate(c["squares"]):
            cx = (x0 + j * (c["square_mm"] + c["gap_mm"]) + c["square_mm"] / 2) * k; cy = c["y_mm"] * k; h = c["square_mm"] * k * 0.3
            card[nm] = [float(v) for v in rect[int(cy - h):int(cy + h), int(cx - h):int(cx + h)].reshape(-1, 3).mean(0)[::-1]]   # RGB
    return dict(pads=pads, boxes=boxes, markers={i: found[i] for i in want}, rectified=rect, card=card)
def draw(img, res):
    out = img.copy(); lw = max(2, img.shape[1] // 300)
    for c in res["markers"].values(): cv2.polylines(out, [c.astype(np.int32)], True, (255, 0, 255), lw)
    for nm, (cx, cy, r) in res["boxes"].items():
        cv2.circle(out, (int(cx), int(cy)), int(r), (0, 200, 0), lw)
        cv2.putText(out, nm, (int(cx - r), int(cy - r - 6)), cv2.FONT_HERSHEY_SIMPLEX, max(0.6, img.shape[1] / 1500), (0, 200, 0), max(2, lw))
    return out
