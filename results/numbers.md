# Numbers of the paper, recomputed from the recordings

## Section 4: period and share of "+"
- best period B1..B4: B1 15, B2 16, B3 14.75, B4 15
- p(+) empty room B1: 0.65 to 0.66
- p(+) empty room B2: 0.82 to 0.83
- p(+) empty room B3: 0.51 to 0.52
- p(+) empty room B4: 0.64 to 0.64
- 2p(1-p) per board (mean over runs): B1 0.45, B2 0.29, B3 0.50, B4 0.46

## Table 1: frames used
- e2_empty: 5 runs, per board 866,615 to 1,108,657, total 4,042,606
- e3_walk: 3 runs, per board 70,839 to 71,090, total 283,911
- e4_refap: 2 runs, per board 93,188 to 105,407, total 399,038

## Section 6.1: copies, neighbours, receivers
- retry bit set, empty room: 92.3% of frames; STBC frames: empty 0, walking 0
- copy pairs 2,880,872, sign changed 41.4%, expected for independent draws 41.4%
- per board changed 0.232 to 0.495, expected 0.210 to 0.500
- lag-1 autocorrelation, empty room: median 0.002 (-0.088 to 0.008)
- mean run length + 3.24 (independent 3.34), - 1.55 (independent 1.57)
- frames within 1 ms on two boards: max |phi| 0.028 over 48 board pairs x runs

## Section 6.2: format and board (Fig. 2)
- legacy 6 Mb/s p(+): 0.46 to 0.58
- B2 HT40 m0/m2/m4 share of one sign: 0.01 to 0.04; B3 p(+) 0.45 to 0.59
- largest change between runs: 0.030; frames per bar 120,070 to 484,220
- B2 empty, HT40 m0 and m2: majority sign weaker by 3.2 and 3.2 dB
- groups with >= 1000 frames of each sign: 31; majority weaker in 18

## Section 6.4: R2 >= 0.7
- empty: kept 98.4% of frames, switch 43.1% (independent 42.5%), copies changed 41.3%
- change against all frames: switch -0.05 pp, independent -0.08 pp, copies -0.19 pp
- all frames, empty: switch 43.1%, independent 42.6%
- median R2 empty 0.88, walking 0.81
- walking: kept 64% of frames, switch 43.4% (independent 48.8%)
- Table 2, this work (R2 >= 0.7, empty, per board): switch 31.6 to 49.8%, random 29.1 to 50.0%

## Table 3 (mean over 12 board-runs)
| method | coverage % | CV | frame-to-frame |
|---|---|---|---|
| raw | 88.4 | 0.638 | 0.389 |
| majority | 48.4 | 0.889 | 0.644 |
| boxcar16 | 88.4 | 0.788 | 0.507 |
| ripple_subtract | 88.4 | 0.761 | 0.517 |
| signscale_cal | 88.4 | 0.826 | 0.664 |
| signscale_win2s | 88.4 | 0.897 | 0.822 |
| majority_whole_run | 50.1 | 0.893 | 0.666 |

## Table 5 (windows)
| | fixed | 0.5 s | 1 s | 2 s | 5 s | 10 s |
|---|---|---|---|---|---|---|
| CV | 0.826 | 0.883 | 0.890 | 0.897 | 0.895 | 0.895 |
| frame-to-frame | 0.664 | 0.782 | 0.806 | 0.822 | 0.821 | 0.813 |

## Table 4 (per board-run)
| run | board | CV raw | CV majority | CV rescaling | change raw | change majority | change rescaling | minority |
|---|---|---|---|---|---|---|---|---|
| r01 | B1 | 0.617 | 0.814 | 0.865 | 0.329 | 0.412 | 0.788 |  |
| r01 | B2 | 0.814 | 0.882 | 0.876 | 0.589 | 0.710 | 0.829 |  |
| r01 | B3 | 0.698 | 0.817 | 0.836 | 0.383 | 0.598 | 0.794 |  |
| r01 | B4 | 0.429 | 0.892 | 0.899 | 0.304 | 0.809 | 0.858 |  |
| r02 | B1 | 0.805 | 0.849 | 0.866 | 0.432 | 0.595 | 0.691 |  |
| r02 | B2 | 0.525 | 0.918 | 0.938 | 0.303 | 0.730 | 0.917 |  |
| r02 | B3 | 0.555 | 0.930 | 0.939 | 0.255 | 0.738 | 0.776 | yes |
| r02 | B4 | 0.385 | 0.898 | 0.905 | 0.197 | 0.625 | 0.807 |  |
| r03 | B1 | 0.680 | 0.830 | 0.745 | 0.434 | 0.527 | 0.643 |  |
| r03 | B2 | 0.753 | 0.974 | 0.973 | 0.432 | 0.814 | 0.968 |  |
| r03 | B3 | 0.595 | 0.934 | 0.954 | 0.383 | 0.768 | 0.855 | yes |
| r03 | B4 | 0.797 | 0.924 | 0.970 | 0.629 | 0.400 | 0.940 | yes |

## Section 7.2
- board-runs whose first-10 s sign was the overall minority: 3 of 12
- raw frame-to-frame change, medians over board-runs: at a switch 0.67 (walking), same sign 0.10 (walking)
- B1 run 1 median CV standing/walking: raw 0.37 / 0.39, rescaled 0.19 / 0.35
- auc_cv, 2 s rescaling - raw: +0.259 [0.172, 0.350], higher in 12/12, sign test p = 0.0005
- auc_cv, 2 s rescaling - majority: +0.009 [-0.012, 0.025], higher in 9/12, sign test p = 0.1460
- auc_cv, 2 s rescaling - majority_whole_run: +0.004 [-0.016, 0.018], higher in 8/12, sign test p = 0.3877
- auc_cv, 2 s rescaling - signscale_cal: +0.071 [0.023, 0.126], higher in 9/12, sign test p = 0.1460
- auc_change, 2 s rescaling - raw: +0.433 [0.354, 0.510], higher in 12/12, sign test p = 0.0005
- auc_change, 2 s rescaling - majority: +0.178 [0.110, 0.264], higher in 12/12, sign test p = 0.0005
- auc_change, 2 s rescaling - majority_whole_run: +0.156 [0.116, 0.205], higher in 12/12, sign test p = 0.0005
- auc_change, 2 s rescaling - signscale_cal: +0.158 [0.060, 0.259], higher in 9/12, sign test p = 0.1460
- per-run mean gain over the majority sign (frame-to-frame): r01 0.18, r02 0.13, r03 0.22
- best window, board-runs: CV {'signscale_win0.5s': 1, 'signscale_win10s': 5, 'signscale_win1s': 0, 'signscale_win2s': 5, 'signscale_win5s': 1}; change {'signscale_win0.5s': 0, 'signscale_win10s': 3, 'signscale_win1s': 2, 'signscale_win2s': 5, 'signscale_win5s': 2}
- windows 0.5 to 10 s: CV 0.883 to 0.897, change 0.782 to 0.822
- 1 to 10 s, largest distance from the best mean: CV 0.007, change 0.016

## Section 8: reference AP
- median R2 per board-run: at most 0.07 (router, empty room: at least 0.79)
- 1 s CV mean: raw 0.086, rescaled 0.076
  - B1: 0.092 -> 0.092
  - B2: 0.135 -> 0.095
  - B3: 0.058 -> 0.057
  - B4: 0.060 -> 0.059

## Fig. 1(b)
- B1, empty-room run 1, first 60 s: 14,088 "+" and 7,809 "-" frames
