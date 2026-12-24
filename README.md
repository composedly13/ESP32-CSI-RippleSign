# ESP32-CSI-RippleSign

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25593950.svg)](https://doi.org/10.5281/zenodo.25593950)

Analysis code for the preprint

> Taeyoun Kim, "Frame-Preserving Correction of Random Ripple Sign Inversion in ESP32 Wi-Fi Channel State
> Information for Device-Free Human Motion Sensing," preprint, 2026.

An 802.11n access point with two transmit chains delays the second chain by a cyclic shift, which leaves a ripple
along the subcarriers of the CSI that a single-antenna ESP32 measures. With the ipTIME AX2004T router studied here,
the relative sign of the two chains, and with it the position of the ripple, changed at random from frame to frame.
**Sign rescaling** estimates each frame's sign from the position of its ripple and multiplies the "−" frames by the
ratio of the mean "+" to the mean "−" amplitude in a short window, so that every frame is kept.

The recordings are on Hugging Face:
[TaeyounKim/ESP32-CSI-RippleSign](https://huggingface.co/datasets/TaeyounKim/ESP32-CSI-RippleSign)
(doi: [10.57967/hf/12770](https://doi.org/10.57967/hf/12770), CC BY 4.0).

## Use the correction

```python
import numpy as np
from ripplesign import best_period, ripple_fit, ripple_sign, sign_rescale
from ripplesign.ripple import CAL_S, plus_is_majority_of

# A: frames x subcarriers, amplitude of each frame scaled to a maximum of 1; t: time in seconds
P = best_period(A_quiet)[0]                 # once per receiver, on a recording without motion
phase, _, r2 = ripple_fit(A, P)
s = plus_is_majority_of(ripple_sign(t, phase), t < CAL_S)
A_corrected = sign_rescale(A, t, s, t < CAL_S, win=2.0)   # same frames, sign effect removed
```

To check whether your own AP inverts the ripple, fit the period on a quiet recording and compare the share of
neighbouring frames whose sign differs, `ripplesign.ripple.switch_rate(s)`, with `2p(1 − p)`, where `p` is the
share of "+" frames. A rate close to `2p(1 − p)` means the sign is drawn independently for each frame.

## Reproduce the paper

```bash
pip install -r requirements.txt
# download the dataset's data/ folder from Hugging Face, then:
python scripts/reproduce.py --data path/to/ESP32-CSI-RippleSign/data --out results
python scripts/public_tplink.py --zip path/to/dataset.zip --out results   # Zenodo record 25020011
python scripts/figures.py --results results --out figures
```

`reproduce.py` takes a few minutes and about 3 GB of memory. It writes one CSV per analysis and
`results/numbers.md`, which lists every number of the paper that comes from the recordings, grouped by section and
table. The CSV files in `results/` of this repository were written by these scripts.

| Paper | Code | Output in `results/` |
|---|---|---|
| Section 4, Table 1 | `paper.recordings` | `recordings.csv` |
| Section 5, Algorithm 1 | `rescale.sign_rescale` | |
| Section 6.1 | `paper.sign_independence`, `paper.crossboard_phi` | `sign_independence.csv`, `crossboard_phi.csv` |
| Section 6.2, Fig. 2 | `paper.format_shares`, `paper.majority_strength` | `format_shares.csv`, `fig2_format_shares.csv`, `majority_strength.csv` |
| Section 6.3, Table 2, Fig. 3 | `public`, `scripts/public_tplink.py` | `public_tplink.csv`, `public_dlink_keenetic.csv` |
| Section 6.4 | `paper.sign_independence` | `sign_independence.csv` |
| Section 7, Tables 3 to 5, Figs. 4 and 5 | `paper.walk_detection`, `paper.detection_tests` | `walk_detection.csv`, `table3_table5.csv`, `table4.csv`, `detection_tests.csv`, `fig5_*.csv` |
| Section 8 | `paper.reference_ap` | `reference_ap.csv` |
| Fig. 1 | `paper.principle_curves` | `fig1b_b1_r01_first60s.csv` |

The figures drawn by `figures.py` show the same data as the paper's figures; fonts and spacing may differ.

### Public data sets

Section 6.3 compares three public ESP32 data sets recorded with other APs:

- TP-Link TL-WR840N: Razzino and Piroddi, Zenodo, doi: [10.5281/zenodo.25020011](https://doi.org/10.5281/zenodo.25020011), read by `scripts/public_tplink.py`.
- D-Link AX3000: Lim et al., [Mendeley Data x4x5xttvwt](https://data.mendeley.com/datasets/x4x5xttvwt), described in *Data Brief* 57, 111101 (2024), doi: [10.1016/j.dib.2024.111101](https://doi.org/10.1016/j.dib.2024.111101).
- Keenetic AP: [ilyakolosov/WIFI-CSI-Dataset](https://huggingface.co/datasets/ilyakolosov/WIFI-CSI-Dataset) on Hugging Face.

The analysis of all three is in `ripplesign/public.py`. Readers for the D-Link and Keenetic file formats are not
included in this release; `results/public_dlink_keenetic.csv` holds the per-receiver results of the original
analysis that the paper reports.

## Layout

```
ripplesign/
  io.py        read the board recordings of the dataset
  ripple.py    ripple fit, period search, sign estimate, switching statistics
  rescale.py   sign rescaling (Algorithm 1)
  frames.py    per-frame quantities of one board recording
  detect.py    per-second CV and frame-to-frame change, AUC, coverage
  stats.py     copies of one reply, autocorrelation, bootstrap, sign test
  paper.py     the analyses of the paper's own recordings, one function per section
  public.py    the analysis of the public data sets
scripts/       reproduce.py, public_tplink.py, figures.py
tests/         unit tests on synthetic frames (python -m unittest discover -s tests -t .)
results/       the outputs of the scripts
```

## Citation

Please cite the preprint above; `CITATION.cff` has the details. The code is archived on Zenodo: version 1.0.0,
which produced the numbers of the paper, has doi: [10.5281/zenodo.25593950](https://doi.org/10.5281/zenodo.25593950),
and doi: [10.5281/zenodo.25593949](https://doi.org/10.5281/zenodo.25593949) always resolves to the latest version.
If you use the recordings, please also cite the dataset (doi: 10.57967/hf/12770).

## License

The code is released under the MIT License (`LICENSE`). The dataset is released separately under CC BY 4.0.

---

## 한국어 요약

ESP32 Wi-Fi CSI에서 송신 안테나 두 개짜리 공유기가 만드는 리플의 부호가 프레임마다 무작위로 바뀌는 문제와,
프레임을 버리지 않고 이를 보정하는 부호 재조정(sign rescaling)의 분석 코드입니다. 데이터는 허깅페이스
[TaeyounKim/ESP32-CSI-RippleSign](https://huggingface.co/datasets/TaeyounKim/ESP32-CSI-RippleSign)에 있습니다.
`scripts/reproduce.py`에 데이터 폴더를 주면 논문의 표와 본문 수치가 `results/numbers.md`로 다시 나옵니다.
코드는 MIT 라이선스, 데이터는 CC BY 4.0입니다.
