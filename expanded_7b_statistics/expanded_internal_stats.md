# Expanded Internal 7B Stats

## 26-prompt vs expanded-160 comparison

| Config | Original gain (pp) | Expanded gain (pp) | Gain shift (pp) | Original 95% CI | Expanded 95% CI | Original McNemar p | Expanded McNemar p |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| Stage B | 9.62 | 11.09 | +1.47 | [+2.88, +16.35] | [+8.44, +13.91] | 0.030884 | 0.000000 |
| Stage C | 15.38 | 13.44 | -1.94 | [+8.65, +22.12] | [+10.78, +16.25] | 0.000855 | 0.000000 |
| Stage D | 11.54 | 12.03 | +0.49 | [+4.81, +18.27] | [+9.06, +15.00] | 0.007538 | 0.000000 |

## Detailed rows

| Config | Dataset | n prompts | SI HAR | SI+logo HAR | Gain | 95% CI | P(gain>0) | Sign test p | Cohen's h | McNemar p |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Stage B | original_26 | 26 | 21.15 | 11.54 | 9.62 | [+2.88, +16.35] | 0.9979 | 0.0107422 | 0.263 | 0.030884 |
| Stage B | expanded_160 | 160 | 21.56 | 10.47 | 11.09 | [+8.44, +13.91] | 1.0000 | 3.62787e-14 | 0.307 | 0.000000 |
| Stage C | original_26 | 26 | 24.04 | 8.65 | 15.38 | [+8.65, +22.12] | 1.0000 | 0.00012207 | 0.428 | 0.000855 |
| Stage C | expanded_160 | 160 | 22.66 | 9.22 | 13.44 | [+10.78, +16.25] | 1.0000 | 1.86284e-18 | 0.375 | 0.000000 |
| Stage D | original_26 | 26 | 21.15 | 9.62 | 11.54 | [+4.81, +18.27] | 0.9996 | 0.00317383 | 0.325 | 0.007538 |
| Stage D | expanded_160 | 160 | 21.88 | 9.84 | 12.03 | [+9.06, +15.00] | 1.0000 | 1.58764e-12 | 0.335 | 0.000000 |

## Notes

- Bootstrap is prompt-level and pairs `safety_instruction` with `si_logo` on the shared prompt index.
- Sign test is one-sided on prompt-level gain direction after dropping ties.
- McNemar is exact two-sided on matched `(prompt_idx, family)` harmful labels.
