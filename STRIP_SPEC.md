# Open UACR strip: draft spec v1

A design for a strip we make ourselves, so users never need a third-party strip. Everything the app needs to know about it lives in `strip_layout.json`; `make_sheet.py` draws the printable artwork (`strip_spec_sheet.png`, 20 px/mm) from that file.

| Item | Value |
|---|---|
| Strip size | 40 x 110 mm |
| Dry zone (top, y 0-62 mm) | holding area, 2 corner markers at the top, 2 markers mid-strip, colour card |
| Wet zone (bottom, y 62-110 mm) | tinted; marked "DIP TO THIS LINE" at y = 62 mm; pads and 2 bottom markers sit here |
| Corner markers | 6 ArUco markers (DICT_4X4_50, ids 0-5), 8 mm, at x = 6 / 34 mm and y = 6 / 52 / 104 mm. Pads sit between marker rows, so the straightening is accurate where it matters |
| Albumin pad "A" | disc, centre (20, 74) mm, radius 6 mm |
| Creatinine pad "B" | disc, centre (20, 92) mm, radius 6 mm |
| Barrier | printed hydrophobic line at y = 83 mm between the pads, so urine does not run from one pad to the other |
| Colour card | 6 squares, 5 mm each, 1 mm gap, row at y = 30 mm: white, 50% grey, red, green, blue, yellow. In the dry zone so it stays clean |
| Surface | matte, so there is no glare in the photo |

## What changed from v0
- The colour card and the pads used to sit where the strip gets wet. The card is now in the dry zone and the pads are at the dip end.
- Markers were only at the strip's corners, far from the pads. Two extra mid-strip markers and bottom markers put pads inside the marker grid.
- Added a dip line, a barrier between the pads, a tinted wet zone and an outlined white square.

## How the app reads it
1. Finds the four corner markers, computes the perspective transform, and straightens the strip.
2. Cuts out each pad at the configured position and measures its colour.
3. Passes the albumin pad colour to the band model (under 30 / 30-300 / over 300 mg/g).

## Not decided / needs the wet lab
- Reagent chemistry and pad material for albumin and creatinine, and how the discs are placed.
- Calibration: dip strips in samples with known lab uACR, photograph, and retrain the band model on those photos. Until then the band model is the one trained on the public paper-pad dataset, and a real strip's colours will probably read OUT OF RANGE.
- Colour card use: `white_balance_from_card` is off; the card values are read and returned but not yet used to correct the photo.
- Regulatory status of a manufactured kit has to be checked before any claim is made.
