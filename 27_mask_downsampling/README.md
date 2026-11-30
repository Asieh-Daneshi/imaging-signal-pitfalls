# 27 - Downsampling a segmentation mask

Reducing a mask to a lower resolution looks like a harmless preprocessing step, but the rule you use decides what happens to thin structures. Here a thin line (think vessel or boundary) is drawn on a 256x256 grid, reduced by a factor of 4 to 64x64 with three common rules, scaled back up, and compared with the original. The data are synthetic.

Rules compared:

- **nearest**: keep one pixel per 4x4 block (what many resize calls do by default)
- **mean >= 0.5**: average each block and keep it if at least half is foreground
- **any**: keep a block if it contains any foreground

## Result (from the script, 200 random lines per width)

| Line width (px) | Rule | Dice | Area ratio | Pieces | Lost % |
|---|---|---|---|---|---|
| 1 | nearest | 0.271 | 1.01 | 13.30 | 1.0 |
| 1 | mean >= 0.5 | 0.000 | 0.00 | 0.00 | 100.0 |
| 1 | any | 0.348 | 4.78 | 1.00 | 0.0 |
| 3 | nearest | 0.664 | 1.00 | 8.89 | 0.0 |
| 3 | mean >= 0.5 | 0.700 | 1.11 | 5.79 | 0.0 |
| 3 | any | 0.612 | 2.27 | 1.00 | 0.0 |
| 8 | nearest | 0.875 | 1.00 | 1.00 | 0.0 |
| 8 | mean >= 0.5 | 0.884 | 1.04 | 1.00 | 0.0 |
| 8 | any | 0.807 | 1.48 | 1.00 | 0.0 |

The script prints widths 1, 2, 3, 4 and 8; the table shows three of them. A large disc of radius 40 is fine with every rule (Dice 0.959 to 0.977, area ratio 1.01 to 1.09).

What to notice:

- A 1-pixel line vanishes completely with the mean rule, and with the nearest rule one line breaks into about 13 pieces on average.
- The "any" rule keeps the line connected, but the area grows by a factor of 4.78 for 1-pixel lines.
- No rule gives both the right area and the right connectivity for thin structures. The rule is a choice that should be reported, and measurements on the reduced mask (length, area, number of components) should not be compared with measurements from the full-resolution mask.

## Run

```bash
python mask_downsampling.py
```
