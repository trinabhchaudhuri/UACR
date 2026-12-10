"""Synthetic 'dipped strip' photos from strip_layout.json. Pad colours follow an ASSUMED ramp (sampled from the Biowick chart image),
then lighting / perspective / blur / noise are applied. Labels are the concentrations used to paint the pads. Not real measurements."""
import os, sys, csv, numpy as np, cv2, layout, make_sheet as ms
ALB = [(10, (216, 237, 230)), (30, (196, 230, 229)), (80, (161, 218, 227)), (150, (128, 210, 224))]            # mg/L -> RGB (chart swatches)
CRE = [(0.9, (217, 165, 53)), (4.4, (176, 143, 172)), (8.8, (134, 86, 131)), (17.7, (99, 64, 96)), (26.5, (84, 51, 78))]   # mmol/L -> RGB
def ramp(tab, v):
    xs = np.log([t[0] for t in tab]); cs = np.array([t[1] for t in tab], float); lv = np.log(np.clip(v, tab[0][0], tab[-1][0]))
    return np.array([np.interp(lv, xs, cs[:, c]) for c in range(3)])
def band(u): return "SAFE" if u < 30 else ("MODERATE" if u <= 300 else "SEVERE")
def paint(im, L, S, alb, cre, rng):
    for nm, v, tab in (("albumin", alb, ALB), ("creatinine", cre, CRE)):
        p = L["pads"][nm]; c = (np.array(p["centre_mm"]) * S).astype(int); r = int(p["radius_mm"] * S * 0.92)
        col = ramp(tab, v) + rng.normal(0, 3, 3)                          # batch-to-batch shade noise
        disc = np.zeros(im.shape[:2], np.float32); cv2.circle(disc, tuple(c), r, 1, -1, cv2.LINE_AA)
        yy, xx = np.mgrid[:im.shape[0], :im.shape[1]]; blot = 1 + 0.06 * np.sin((xx + rng.uniform(0, 99)) / rng.uniform(25, 60)) * np.cos((yy + rng.uniform(0, 99)) / rng.uniform(25, 60))   # uneven wetting
        disc = cv2.GaussianBlur(disc, (0, 0), 3)[..., None]; tile = np.clip(col[::-1][None, None, :] * blot[..., None], 0, 255)
        im[:] = (im * (1 - disc) + tile * disc).astype(np.uint8)
def photo(strip, rng, out=(900, 1250)):
    h, w = strip.shape[:2]; W, H = out
    bg = np.full((H, W, 3), rng.integers(40, 200, 3), np.uint8); bg = (bg + rng.normal(0, 8, bg.shape)).clip(0, 255).astype(np.uint8)
    s = rng.uniform(0.55, 0.8) * H / h; sw, sh = w * s, h * s; cx, cy = W / 2 + rng.uniform(-60, 60), H / 2 + rng.uniform(-40, 40)
    ang = np.deg2rad(rng.uniform(-12, 12)); R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]]); base = np.array([[-sw / 2, -sh / 2], [sw / 2, -sh / 2], [sw / 2, sh / 2], [-sw / 2, sh / 2]])
    dst = (base @ R.T) + [cx, cy] + rng.uniform(-0.05, 0.05, (4, 2)) * [sw, sh] * rng.uniform(0, 1)   # camera tilt
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32)); img = cv2.warpPerspective(strip, M, (W, H), dst=bg, borderMode=cv2.BORDER_TRANSPARENT)
    f = img.astype(np.float32)
    f *= rng.uniform(0.6, 1.15) * np.array([rng.uniform(0.88, 1.08), 1, rng.uniform(0.88, 1.08)])             # exposure + colour cast (warm/cool light)
    gx = np.linspace(0, 1, W)[None, :, None]; gy = np.linspace(0, 1, H)[:, None, None]; a = rng.uniform(-0.25, 0.25, 2)
    f *= 1 + a[0] * (gx - 0.5) * 2 + a[1] * (gy - 0.5) * 2                                                         # uneven light / shadow
    f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.3, 1.6)) + rng.normal(0, rng.uniform(1, 5), f.shape)           # focus blur + sensor noise
    return f.clip(0, 255).astype(np.uint8)
def main(n, out, seed=0):
    rng = np.random.default_rng(seed); L = layout.load(); S = ms.S; os.makedirs(out, exist_ok=True); rows = []
    for i in range(n):
        alb = float(np.exp(rng.uniform(np.log(5), np.log(300)))); cre = float(np.exp(rng.uniform(np.log(1.5), np.log(28))))
        uacr = alb / (0.1131 * cre)                                    # mg/g
        strip = ms.sheet(); paint(strip, L, S, alb, cre, rng)
        fn = f"synth_{i:04d}.jpg"; cv2.imwrite(os.path.join(out, fn), photo(strip, rng), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 95))])
        rows.append([fn, round(alb, 1), round(cre, 2), round(uacr, 1), band(uacr)])
    with open(os.path.join(out, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file", "albumin_mg_per_L", "creatinine_mmol_per_L", "uacr_mg_per_g", "band"]); w.writerows(rows)
    return rows
if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
