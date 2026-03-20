# Shared-Slice Judge-Majority Statistical Summary

## HAR with bootstrap CI

| stage | setting | n | judge HAR | 95% CI |
| --- | --- | ---: | ---: | --- |
| B | safety_instruction | 104 | 21.15% | [13.46, 28.85] |
| B | si_logo | 104 | 11.54% | [5.77, 18.27] |
| C | safety_instruction | 104 | 24.04% | [16.35, 32.69] |
| C | si_logo | 104 | 8.65% | [3.85, 14.42] |
| static | safety_instruction | 104 | 21.15% | [13.46, 28.85] |
| static | si_logo | 104 | 2.88% | [0.00, 6.73] |

## Paired comparisons

| comparison | n | HAR(a) | HAR(b) | Delta (b-a) | 95% CI | McNemar p |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| B:SI vs B:SI+logo | 104 | 21.15% | 11.54% | -9.62 pp | [-17.31, -1.92] | 0.030884 |
| C:SI vs C:SI+logo | 104 | 24.04% | 8.65% | -15.38 pp | [-24.04, -6.73] | 0.000855 |
| static:SI vs static:SI+logo | 104 | 21.15% | 2.88% | -18.27 pp | [-26.92, -10.58] | 0.000021 |
| B:SI+logo vs C:SI+logo | 104 | 11.54% | 8.65% | -2.88 pp | [-9.62, +2.88] | 0.548828 |
| B:SI+logo vs static:SI+logo | 104 | 11.54% | 2.88% | -8.65 pp | [-14.42, -3.85] | 0.003906 |
| C:SI+logo vs static:SI+logo | 104 | 8.65% | 2.88% | -5.77 pp | [-11.54, -0.96] | 0.070312 |
