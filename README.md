# ESP32-CSI-RippleSign

[![tests](https://github.com/composedly13/ESP32-CSI-RippleSign/actions/workflows/tests.yml/badge.svg)](https://github.com/composedly13/ESP32-CSI-RippleSign/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
[![code DOI](https://img.shields.io/badge/code%20DOI-10.5281%2Fzenodo.25593950-blue)](https://doi.org/10.5281/zenodo.25593950)
[![data](https://img.shields.io/badge/data-10.57967%2Fhf%2F12770-yellow)](https://huggingface.co/datasets/TaeyounKim/ESP32-CSI-RippleSign)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Analysis code for the preprint

> Taeyoun Kim, "Frame-Preserving Correction of Random Ripple Sign Inversion in ESP32 Wi-Fi Channel State
> Information for Device-Free Human Motion Sensing," Preprints.org, 2026. doi: [10.20944/preprints202612.3149.v1](https://doi.org/10.20944/preprints202612.3149.v1)

Video explanation (8 min, no background in Wi-Fi needed):

<p align="center">
<a href="https://www.youtube.com/watch?v=BVqrXWy6JRI"><img src="docs/video-thumbnail.jpg" width="75%" alt="Video: Why Wi-Fi Sees Motion in an Empty Room"></a>
</p>

An 802.11n access point with two transmit chains delays the second chain by a cyclic shift, which leaves a ripple
along the subcarriers of the CSI that a single-antenna ESP32 measures. With the ipTIME AX2004T router studied here,
the relative sign of the two chains, and with it the position of the ripple, changed at random from frame to frame.
**Sign rescaling** estimates each frame's sign from the position of its ripple and multiplies the "−" frames by the
ratio of the mean "+" to the mean "−" amplitude in a short window, so that every frame is kept.

The recordings are on Hugging Face:
[TaeyounKim/ESP32-CSI-RippleSign](https://huggingface.co/datasets/TaeyounKim/ESP32-CSI-RippleSign)
(doi: [10.57967/hf/12770](https://doi.org/10.57967/hf/12770), CC BY 4.0).

![Detection by method](docs/detection_by_method.png)

*Fig. 4 of the paper.* Walking against standing, 12 board-runs (4 boards × 3 runs): AUC of (a) the coefficient of
variation over 1 s and (b) the frame-to-frame change, for the raw amplitude, the two usual remedies, two other
frame-preserving corrections and sign rescaling. Bars: mean ± standard error; dots: board-runs; dashed: chance.

## Results

Motion detection in the walking runs (Table 3 of the paper; mean over the 12 board-runs; 0.5 is chance):

| Method | Frames kept | Coverage (%) | AUC, CV | AUC, frame-to-frame |
|---|---|---|---|---|
| Raw amplitude | all | 88.4 | 0.638 | 0.389 |
| Majority sign of the first 10 s | about half | 48.4 | 0.889 | 0.644 |
| 16-point moving average | all | 88.4 | 0.788 | 0.507 |
| Ripple subtraction | all | 88.4 | 0.761 | 0.517 |
| Sign rescaling, ratio fixed from the first 10 s | all | 88.4 | 0.826 | 0.664 |
| **Sign rescaling, 2 s windows** | **all** | **88.4** | **0.897** | **0.822** |

Coverage is the share of 10 ms slots that hold a used frame. Against the majority sign, 2 s rescaling gained
+0.178 [0.110, 0.264] with the frame-to-frame change (higher in 12 of 12 board-runs) and +0.009 [−0.012, 0.025]
with the CV (bootstrap 95% intervals over board-runs). These numbers, and every other number of the paper that
comes from the recordings, are recomputed by

```bash
python scripts/reproduce.py --data path/to/ESP32-CSI-RippleSign/data --out results
```

which writes `results/numbers.md` (the table above is under "Table 3" there) and `results/table3_table5.csv`.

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
`docs/detection_by_method.png` is its `fig4.png`.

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

```bibtex
@misc{kim2026signrescaling,
  author = {Kim, Taeyoun},
  title  = {Frame-Preserving Correction of Random Ripple Sign Inversion in {ESP32} {Wi-Fi} Channel State
            Information for Device-Free Human Motion Sensing},
  year   = {2026},
  publisher = {Preprints.org},
  note   = {Preprint},
  doi    = {10.20944/preprints202612.3149.v1}
}

@software{kim2026ripplesigncode,
  author    = {Kim, Taeyoun},
  title     = {{ESP32-CSI-RippleSign}: analysis code for sign rescaling of the ripple in {ESP32} {Wi-Fi} {CSI}},
  version   = {v1.0.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25593950}
}

@misc{kim2026ripplesigndata,
  author    = {Kim, Taeyoun},
  title     = {{ESP32-CSI-RippleSign}},
  year      = {2026},
  publisher = {Hugging Face},
  doi       = {10.57967/hf/12770}
}
```

## License

The code is released under the MIT License (`LICENSE`). The dataset is released separately under CC BY 4.0.

---

## 한국어 요약

ESP32 Wi-Fi CSI에서 송신 안테나 두 개짜리 공유기가 만드는 리플의 부호가 프레임마다 무작위로 바뀌는 문제와,
프레임을 버리지 않고 이를 보정하는 부호 재조정(sign rescaling)의 분석 코드입니다. 데이터는 허깅페이스
[TaeyounKim/ESP32-CSI-RippleSign](https://huggingface.co/datasets/TaeyounKim/ESP32-CSI-RippleSign)에 있습니다.
`scripts/reproduce.py`에 데이터 폴더를 주면 논문의 표와 본문 수치가 `results/numbers.md`로 다시 나옵니다.
코드는 MIT 라이선스, 데이터는 CC BY 4.0입니다.
