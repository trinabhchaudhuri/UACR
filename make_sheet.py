"""Draws the printable strip artwork from strip_layout.json -> strip_spec_sheet.png (20 px/mm) plus a dimensioned version."""
import sys, numpy as np, cv2, layout
L = layout.load(); S = 20; W, H = int(L["size_mm"][0] * S), int(L["size_mm"][1] * S)
def art():
    im = np.full((H, W, 3), 255, np.uint8); im[int(L["dip_line_mm"] * S):] = (255, 240, 225)   # light blue-ish tint = wet zone (printed, under the markers)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, L["aruco_dict"]))
    for f in L["fiducials"]:
        px = int(f["size_mm"] * S); m = cv2.aruco.generateImageMarker(d, f["id"], px)
        cx, cy = (np.array(f["centre_mm"]) * S).astype(int); x0, y0 = cx - px // 2, cy - px // 2
        im[y0:y0 + px, x0:x0 + px] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    c = L["colour_card"]; n = len(c["squares"]); span = n * c["square_mm"] + (n - 1) * c["gap_mm"]; x0 = (L["size_mm"][0] - span) / 2
    for j, nm in enumerate(c["squares"]):
        x = int((x0 + j * (c["square_mm"] + c["gap_mm"])) * S); y = int((c["y_mm"] - c["square_mm"] / 2) * S); s = int(c["square_mm"] * S)
        im[y:y + s, x:x + s] = layout.CARD_RGB[nm][::-1]; cv2.rectangle(im, (x, y), (x + s, y + s), (150, 150, 150), 1)
    return im
def sheet(blank_pads=True):
    im = art()
    for nm, p in L["pads"].items():
        cx, cy = (np.array(p["centre_mm"]) * S).astype(int); r = int(p["radius_mm"] * S)
        cv2.circle(im, (cx, cy), r, (170, 170, 170), 3, cv2.LINE_AA)       # pad outline = where the reagent disc is placed
        cv2.putText(im, p["label"], (cx - 10, cy - r - 14), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2, cv2.LINE_AA)
    dl = int(L["dip_line_mm"] * S); bar = int(L["barrier_mm"] * S)
    for x in range(0, W, 24): cv2.line(im, (x, dl), (x + 12, dl), (0, 0, 0), 2)
    cv2.putText(im, "DIP TO THIS LINE", (int(W * 0.12), dl - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.line(im, (int(W * 0.3), bar), (int(W * 0.7), bar), (120, 120, 120), 6, cv2.LINE_AA)   # hydrophobic barrier between the pads
    cv2.putText(im, "HOLD HERE (DRY)", (int(W * 0.14), int(14 * S)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 2, cv2.LINE_AA)
    cv2.putText(im, "DIP THIS END", (int(W * 0.3), H - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.rectangle(im, (0, 0), (W - 1, H - 1), (0, 0, 0), 2)
    return im
if __name__ == "__main__":
    cv2.imwrite("strip_spec_sheet.png", sheet())
    print("wrote strip_spec_sheet.png", W, H)
