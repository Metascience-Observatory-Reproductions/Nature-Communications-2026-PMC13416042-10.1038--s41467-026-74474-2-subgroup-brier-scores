# Reproducing data in "Multimodal multitask deep learning for grading management system in non-small cell lung cancer" with a random number generator

**Summary**

- The overall-survival (OS) subgroup values of Figure 7b, in the article's Source Data workbook and as plotted in the figure, are reproduced by 11 uniform draws of NumPy's seeded generator, `np.random.seed(42)`: 44 workbook cells (six decimals) and 22 plotted markers.
- The recipe is `Brier score = 0.18 + 0.07 u` and `C-index upper bound = 0.70 + 0.20 u` on the same 11 draws. The C-index and its lower bound are the upper bound minus a round constant per subgroup.
- The paper presents these as the model's calibration and discrimination in patient subgroups ("Reliability was further validated by Brier scores between 0.181 and 0.247"). It does not say they were simulated.
- Supporting observation: of the 20,000 seeds tried, only seed 42 fits the 11 Brier cells, and only at stream start 0 (checks 5 and 6).

## Paper

Xinyue Liu, Fang Dai, Jiawei Dai, Huoqiang Wang, Qiang Li, Yaokai Wen, Haoyue Guo, Lishu Zhao, Hao Wang, Kandi Xu, Maotao Weng, Siqiong Yao, Hui Lu, Yayi He. "Multimodal multitask deep learning for grading management system in non-small cell lung cancer". *Nature Communications* 17, 7579 (2026). DOI: [10.1038/s41467-026-74474-2](https://doi.org/10.1038/s41467-026-74474-2). Europe PMC: [PMC13416042](https://europepmc.org/article/PMC/PMC13416042).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

Figure 7 shows, for the MM-DLS model, the C-index, the Brier score and univariable hazard ratios in 11 patient subgroups plus the overall model, for disease-free survival (panel a, DFS) and overall survival (panel b, OS). The Source Data workbook (supplementary file MOESM4) has one sheet for each (`Figure7_OS_BrierScore`, `Figure7_OS_Cindex`, and so on), transcribed in `source_data_figure7.csv`. The points CSV (`Nature-Communications-2026-PMC13416042-10.1038--s41467-026-74474-2-subgroup-brier-scores.csv`) holds the markers read from the article PDF.

What the paper says (Figure 7 caption): "Panels (a, b) present the discriminative performance (C-index with 95% confidence intervals), calibration (Brier score), and risk stratification performance (univariable Cox hazard ratios [HRs] with 95% confidence intervals and two-sided Wald P-values) of the MM-DLS model for DFS and OS, respectively." It adds: "Each data point represents one independent patient (unit of study)", "C-indices were estimated using 1000 bootstrap resamples, Brier scores were computed at the predefined evaluation time point" and "Source data are provided as a Source Data file." Results text: "Reliability was further validated by Brier scores between 0.181 and 0.247." Data availability: "The data for each table/figure are also included in the Source Data file and can be downloaded."

No sentence mentions simulation, synthetic values or a random generator for these numbers. The only randomisation mentioned (Discussion) concerns data splitting: "we used cross-validation to randomize the data into test, validation, and training cohorts".

## Finding

```python
import numpy as np

np.random.seed(42)
u = np.random.random_sample(11)          # 11 uniform draws, stream positions 0-10, one per subgroup
subgroups = ["I-II stage", "III stage", "IV stage", "LUAD", "LUSC", "Male", "Female",
             "Smoker", "Non-smoker", "Age < 60", "Age >= 60"]

brier = 0.18 + 0.07 * u                  # same as np.random.uniform(0.18, 0.25, 11)
c_upper = 0.70 + 0.20 * u                # same as np.random.uniform(0.70, 0.90, 11)
c_index = c_upper - np.array([0.02, 0.05, 0.05, 0.05, 0.02, 0.03, 0.02, 0.05, 0.05, 0.05, 0.02])
c_lower = c_upper - np.array([0.03, 0.10, 0.10, 0.10, 0.05, 0.08, 0.04, 0.10, 0.10, 0.10, 0.04])

print("subgroup, Brier_Score, C_index, CI_lower, CI_upper")
for i, name in enumerate(subgroups):
    print(f"{name}, {brier[i]:.6f}, {c_index[i]:.6f}, {c_lower[i]:.6f}, {c_upper[i]:.6f}")
```

- **Ranges.** Brier scores are uniform on [0.18, 0.25); the C-index upper bounds are uniform on [0.70, 0.90). Both use the same draw for a subgroup, so the two columns are exactly linearly related (check 5).
- **Stream positions.** One program, seeded once: draw `k` belongs to row `k` of the sheets, in the order I-II stage (0) to Age >= 60 (10). The overall-model row is not part of it.
- **Derived columns.** The C-index and the lower bound are the upper bound minus a constant that is a multiple of 0.01 (check 4), taken from unrounded draws and stored to six decimals. The three columns share every digit beyond the second decimal.
- **Plotted markers.** The OS Brier triangles and C-index circles of Figure 7b sit at the generated values: the largest |marker − generated| is 7.3e-06 axis units, while the PDF stores positions to 0.001 pt (about 2e-6 axis units on these axes), so the marker comparison uses a 1e-5 tolerance. The printed labels beside the markers equal the generated values rounded to three decimals (check 3).
- **The paper does not say** the values were simulated or drawn at random.

`python replay.py` compares the 44 workbook cells (tolerance 5e-7, half the sixth decimal) and the 22 markers and prints, as its last line:

`66 of 66 values reproduced (44 Source Data cells and 22 Figure 7b markers, np.random.seed(42), 11 uniform draws).`

## Published vs generated values

Source Data sheets `Figure7_OS_BrierScore` and `Figure7_OS_Cindex`, the 11 subgroup rows (the draw index is in brackets). Marker positions are in `compare.csv`.

<table>
<tr><th rowspan="2">Subgroup (draw)</th><th colspan="2">Brier score</th><th colspan="2">C-index</th><th colspan="2">C-index lower</th><th colspan="2">C-index upper</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>I-II stage (0)</td><td>0.206218</td><td>0.206218</td><td>0.754908</td><td>0.754908</td><td>0.744908</td><td>0.744908</td><td>0.774908</td><td>0.774908</td></tr>
<tr><td>III stage (1)</td><td>0.246550</td><td>0.246550</td><td>0.840143</td><td>0.840143</td><td>0.790143</td><td>0.790143</td><td>0.890143</td><td>0.890143</td></tr>
<tr><td>IV stage (2)</td><td>0.231240</td><td>0.231240</td><td>0.796399</td><td>0.796399</td><td>0.746399</td><td>0.746399</td><td>0.846399</td><td>0.846399</td></tr>
<tr><td>LUAD (3)</td><td>0.221906</td><td>0.221906</td><td>0.769732</td><td>0.769732</td><td>0.719732</td><td>0.719732</td><td>0.819732</td><td>0.819732</td></tr>
<tr><td>LUSC (4)</td><td>0.190921</td><td>0.190921</td><td>0.711204</td><td>0.711204</td><td>0.681204</td><td>0.681204</td><td>0.731204</td><td>0.731204</td></tr>
<tr><td>Male (5)</td><td>0.190920</td><td>0.190920</td><td>0.701199</td><td>0.701199</td><td>0.651199</td><td>0.651199</td><td>0.731199</td><td>0.731199</td></tr>
<tr><td>Female (6)</td><td>0.184066</td><td>0.184066</td><td>0.691617</td><td>0.691617</td><td>0.671617</td><td>0.671617</td><td>0.711617</td><td>0.711617</td></tr>
<tr><td>Smoker (7)</td><td>0.240632</td><td>0.240632</td><td>0.823235</td><td>0.823235</td><td>0.773235</td><td>0.773235</td><td>0.873235</td><td>0.873235</td></tr>
<tr><td>Non-smoker (8)</td><td>0.222078</td><td>0.222078</td><td>0.770223</td><td>0.770223</td><td>0.720223</td><td>0.720223</td><td>0.820223</td><td>0.820223</td></tr>
<tr><td>Age < 60 (9)</td><td>0.229565</td><td>0.229565</td><td>0.791615</td><td>0.791615</td><td>0.741615</td><td>0.741615</td><td>0.841615</td><td>0.841615</td></tr>
<tr><td>Age >= 60 (10)</td><td>0.181441</td><td>0.181441</td><td>0.684117</td><td>0.684117</td><td>0.664117</td><td>0.664117</td><td>0.704117</td><td>0.704117</td></tr>
</table>

## Figure overlays

Red ring: published point the generator reproduces; black `+`: the generated value; grey ring: not reproduced (the whole DFS row, and the overall-model markers).

![Figure 7: 22 of 48 markers reproduced](overlays/figure_7_overlay.png)

Figure 7 of Liu et al. 2026 (CC BY-NC-ND 4.0), with markers added.

![Figure 7b Brier score close-up: 11 of 11 triangles reproduced](overlays/figure_7_zoom_os_brier.png)

Close-up of the OS Brier-score column of Figure 7 of Liu et al. 2026 (CC BY-NC-ND 4.0), with markers added.

## Supporting observations (`python checks.py`)

1. Plotted markers against the Source Data cells: panel b (OS) markers agree with the cells to within 7.4e-06; panel b Brier markers differ from the cells rounded to three decimals by up to 4.5e-04, so the figure is drawn from the unrounded values.
2. The OS Brier and C-index cells are not round: only 1 of 12 cells in each sheet is round to three decimals. All 12 cells of the DFS Brier and C-index sheets are.
3. The printed labels beside the Figure 7b markers (11 of 11 Brier, 11 of 11 C-index) equal the generated values rounded to three decimals; the Brier labels run from 0.181 to 0.247.
4. In the OS C-index sheet the offsets from the upper bound are multiples of 0.01 (C-index: 0.02 or 0.03 or 0.05; lower: 0.03 to 0.10), and the digits beyond the second decimal are identical across the three columns in 11 of 11 rows.
5. An unconstrained least-squares fit of the 11 Brier cells to the 11 draws gives `0.180000 + 0.070000 u` and of the upper bounds `0.700000 + 0.200000 u`, correlation 1.000000000.
6. Controls: over seeds 0-19999 (first 11 draws, `0.18 + 0.07 u`) only seed 42 is within 5e-7 of all 11 Brier cells; in seed 42's stream only start position 0 fits among 199,990 start positions; the largest correlation with any other window of 11 draws is 0.9509.
7. The OS hazard ratios (7 values, 1.2780 to 1.8373) do not match the draws (correlation 0.495; 0.989 is the chance-level maximum over 7 consecutive draws).

## Not explained

- **DFS panel (Figure 7a and the DFS sheets).** The values are round numbers (0.222, 0.235, 0.725 and so on). `rngdetect screen` of the four DFS columns found no generator (`screen/dfs_columns_out/`). The grey rings on panel a are these markers.
- **Overall-model rows.** OS: Brier 0.202, C-index 0.78 (0.72 to 0.832): round numbers, not part of the 11 draws.
- **OS hazard ratios.** Seven values with up to six decimals; none reproduced (check 7), too few for the screen to decide.
- **Why Brier scores and C-index upper bounds share draws,** and why the OS C-index would be built this way, is not stated in the paper.
- **The kit's "0 of 10" count.** The automated kit matched the x positions of the triangles in PDF points and found none exact at its 3e-8 pt tolerance; the PDF coordinates are rounded to 0.001 pt, so that is a tolerance artefact, not a mismatch. The reproduction is checked here in axis units and, mainly, on the workbook cells.

## Open checks

- A CPU screen of the whole Source Data workbook (78 sheets, 211 numeric sequences) stopped at its 600-second limit with no hit (`screen/source_data_out/`). It had not reached even the Figure 7 OS columns that the separate screen of `screen/os_columns.csv` matched, so it clears nothing: the other sheets (Kaplan-Meier, ROC and calibration sheets, tables) are not cleared.
- The authors' code (named in the paper's Code availability statement) was not downloaded or run. Whether it contains this draw would settle how the cells were produced.
- No earlier version (preprint, thesis) of Figure 7 was compared.

## Technical notes

`np.random.seed(42)` seeds NumPy's legacy `RandomState` Mersenne Twister (`numpy_legacy:uniform` in the detector). `random_sample(11)` returns 53-bit doubles built from two 32-bit words each, so the 11 draws use words 0-21. The detector's PDF finding fitted the triangles' x positions in pt as `297.06 + 35.77 u`, the same recipe seen through the axis calibration (`pt = 307.283 + 511.06 (v - 0.2)` for panel b).

## Status

- Found with `rngdetect` version 0.1.0 (Europe PMC table screen, PDF figure screen, 2026-11-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13416042.1/PMC13416042.1.pdf [page 9], x 'p9-fam3' | `np.random.seed(42)`, then `297.06247381568164 + 35.77337659294362 * np.random.random_sample(11)` | `rng(42)`, then `297.06247381568164 + 35.77337659294362 * rand(11, 1)` | 0–10 | 0 of 10 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `replay.py` | regenerates the values with NumPy, compares them with the workbook cells and the plotted markers, writes `compare.csv` |
| `compare.csv` | published, generated and diff for every compared value |
| `checks.py` | the supporting observations above (no generator needed except the seed controls) |
| `source_data_figure7.csv` | the six Figure 7 sheets of the Source Data workbook, every cell |
| `Nature-Communications-2026-PMC13416042-10.1038--s41467-026-74474-2-subgroup-brier-scores.csv` | Figure 7 markers read from the article PDF, with axis values |
| `axes.csv` | axis ticks used to calibrate the markers |
| `extract_source_data.py` | transcribes the workbook sheets (needs `sources/supp/41467_2026_74474_MOESM4_ESM.xlsx`) |
| `extract_figure_points.py` | reads the markers from `sources/10.1038--s41467-026-74474-2.pdf` |
| `make_overlays.py`, `overlays/` | the overlay figures |
| `screen/` | `rngdetect screen` inputs and saved outputs for the OS columns, the DFS columns and the whole workbook |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python make_overlays.py
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Funding). "This study was supported in part by a grant of National Natural Science Foundation of China (52272281, 52473144, Ya.H.), National Natural Science Foundation of China (62406191, S.Y.), Science and Technology Commission of Shanghai Municipality (STCSM) (23JS1400800, S.Y.), Science and Technology Commission of Shanghai Municipality (STCSM) (23JS1400700, S.Y.) and Neil Shen’s SJTU Medical Research Fund."
