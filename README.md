# BlockFormer: Heart Rate from RGB Face Video

**Team Kalman (ID 29018)** · IEEE Signal Processing Cup 2027, FaceVitals · Round 1 (heart rate)

BlockFormer estimates heart rate from ordinary RGB video of a face. It splits the face into 25 skin blocks, learns how much to rely on each block, and combines consecutive 10 s clips over time.

| Test MAE (ensemble) | Test MAE (single model) | POS baseline | Parameters (single model) |
|:---:|:---:|:---:|:---:|
| **7.34 bpm** | **7.66 bpm** | 11.53 bpm | **0.712 M** |

*Clip-level results on 75 test videos (4,897 clips of 10 s). The single-model value is the mean of 3 seeds.*

## Contents

1. [Method](#1-method)
2. [Quick start](#2-quick-start)
3. [Data and evaluation protocol](#3-data-and-evaluation-protocol)
4. [Main results](#4-main-results)
5. [Challenge conditions](#5-challenge-conditions)
6. [Subgroups, confidence and cost](#6-subgroups-confidence-and-cost)
7. [Ablation studies](#7-ablation-studies)
8. [Development history](#8-development-history)
9. [Reading these results](#9-reading-these-results)
10. [Discussion](#10-discussion)
11. [Repository layout](#11-repository-layout)
12. [Complete figure gallery](#12-complete-figure-gallery)

---

## 1. Method

```mermaid
flowchart LR
    A[RGB video] --> B[YuNet face detection<br/>eye-aligned face region]
    B --> C[YCrCb skin mask<br/>5 x 5 blocks]
    C --> D[YUV maps<br/>3 x 25 x 300<br/>10 s, 0.5 s step]
    D --> E[Shared 1D CNN<br/>per block]
    E --> F[2-layer transformer<br/>across 25 blocks]
    F --> G[Pulse waveform]
    F --> H[GRU over 6 clips]
    H --> I[Heart rate and<br/>71 HR bins]
```

| Stage | Description |
|---|---|
| Face region | YuNet face and eye detection, eye-aligned region, YCrCb skin mask with the eyes removed |
| Input | 25 block colour signals in YUV, 300 frames (10 s at 30 fps), weighted by block validity and signal-to-noise ratio |
| Invalid blocks | A block with fewer than 20 skin pixels is marked invalid and can be switched off in the transformer |
| Network | Shared temporal CNN, cross-block transformer, waveform output, GRU over 6 clips; 711,634 parameters, 225 MMACs per clip |
| Outputs | Heart-rate regression, a distribution over 40–180 bpm (2 bpm bins) and a pulse waveform |
| Loss | Heart-rate L1, bin cross-entropy, smoothness, negative Pearson on the waveform (where a pulse label exists), and a spectral term around the reference heart rate |
| Training | Adam (learning rate 1e-3, cosine schedule), 30 epochs × 50 steps, 16 sequences × 6 clips, seeds 42–44, clean training videos with random signal-level degradations |
| Final system | Ensemble of 6 models (F25 and F50, 3 seeds each) followed by Viterbi smoothing (**offline**) |
| Compact system | One F50 model, combining the regression, bin and waveform estimates |

**F0** uses the narrow degradation library. **F25** and **F50** use the wide library at 25 % and 50 % of its base probabilities. **F50D** is F50 with skin-tone reweighting.

![Face pipeline](figures/method_pipeline_masked.png)
*Figure 1. Face pipeline on one UBFC-rPPG recording (face masked): detection frame, fraction of frames in which each block is valid, and the centre-block colour signals.*

![Training degradations](figures/method_degradation_gallery.png)
*Figure 2. Signal-level degradations. Top: the 25-block input map (Y channel) of one clip. Bottom: the block weights.*

![Degraded test frames](figures/method_degraded_frames_masked.png)
*Figure 3. Simulated pixel-level test conditions (faces masked for publication). The blue patch is the synthetic face mask.*

---

## 2. Quick start

### Install
```
pip install -r requirements.txt
```
The YuNet face detector (about 0.2 MB, OpenCV model zoo) is downloaded into `weights/` on first use. For offline use, place `face_detection_yunet_2023mar.onnx` there beforehand.

### Weights
**The trained weights are not included in this release.** Before running `process_round1.py` or `tools/verify_parity.py`, place `F25_s42.pt` to `F25_s44.pt` and `F50_s42.pt` to `F50_s44.pt` in `weights/`.

### Run
```
cd Round1_Baseline
python process_round1.py --video <UBFC1>/10-gt/vid.avi --gt <UBFC1>/10-gt/gtdump.xmp --subject UBFC1_10-gt
python process_round1.py --video <UBFC1>/10-gt/vid.avi --gt <UBFC1>/10-gt/gtdump.xmp --subject UBFC1_10-gt --condition lowlight
python process_round1.py --video <UBFC1>/10-gt/vid.avi --gt <UBFC1>/10-gt/gtdump.xmp --subject UBFC1_10-gt --condition qvga
```
| Option | Behaviour |
|---|---|
| `--mode ensemble` (default) | 6 models + Viterbi. Uses the whole recording, so it is **offline** |
| `--mode single` | One BlockFormer (`F50_s42`). Estimates come from 10 s clips processed in groups of 6 |

A live-camera (streaming) program is not included.

### Train
```
python train.py --data <datasets folder> --out runs
```
Training needs a GPU. The datasets are not included. GPU training is not deterministic, so a new run will not give identical weights.

### Verification status
| Check (Kaggle GPU) | Outcome |
|---|---|
| Parity with the original experiment's predictions, UBFC-1 videos (ensemble and F50 seed 42) | **Passed**: 16 checks, largest per-video mean difference 0.027 bpm |
| Round 1 baseline file generation (clean condition, ensemble) | Completed |
| `train.py`, constraint options and `--mode single` of this package | Not yet run |

**Round 1 baseline recording** (UBFC-1 `10-gt`, 66 clips, ensemble): MAE 1.21 bpm, RMSE 1.42 bpm, bias −0.16 bpm, limits of agreement −2.93 to +2.62 bpm, r = −0.09. The reference heart rate varies little in this recording, so r is not informative. The recording was chosen for its file size; it also had the lowest ensemble MAE of the 8 UBFC-1 videos, so it is **not** representative of average accuracy.

---

## 3. Data and evaluation protocol

| Dataset | Videos used | Test videos | Test clips | Reference label |
|---|:---:|:---:|:---:|---|
| UBFC-rPPG, part 1 | 8 | 8 (test only) | 1,138 | Heart rate over time |
| UBFC-rPPG, part 2 | 42 | 8 | 882 | Heart rate over time, pulse waveform |
| PhysDrive (subset) | 6 | 1 | 526 | Heart rate per frame, pulse waveform |
| MM-HE | 290 | 58 | 2,351 | One spot pulse rate per video |

* **Split:** 234 training, 37 validation and 75 test videos, grouped by subject.
* **Model selection:** epoch, output head and ensemble members were chosen on validation data.
* **Metrics:** MAE, RMSE, Pearson r, Bland-Altman bias and 95 % limits of agreement. "Clip" pools all 10 s clips; "video" gives one heart rate per video.
* **Reference methods:** POS and CHROM (no training).
* The datasets are not distributed with this code. Each is subject to its own terms. The origin and licence of the MM-HE videos are not established.

![Dataset overview](figures/data_overview.png)
*Figure 4. Videos, reference heart-rate distribution, label validity, face detection, estimated skin tone (ITA), age, split and skin luminance.*

<details>
<summary><b>Reference-label checks</b></summary>

![Label alignment](figures/data_label_alignment.png)
*Figure 5. POS and CHROM against the reference heart rate, one example per dataset.*

![MM-HE label audit](figures/data_label_audit.png)
*Figure 6. MM-HE label audit. In 71 of 290 videos (24 %), POS and CHROM both differ from the spot label by more than 20 bpm (red).*

</details>

---

## 4. Main results

### 4.1 Test set (75 videos, 4,897 clips)

| Measure | POS | BlockFormer F50 (single) | **Ensemble + Viterbi** |
|---|:---:|:---:|:---:|
| Clip MAE (bpm) | 11.53 | 7.66 ± 0.11 | **7.34** |
| Clip RMSE (bpm) | 17.89 | 11.31 | **10.53** |
| Pearson r | 0.527 | 0.698 | **0.740** |
| Within 5 bpm | 48.9 % | 54.4 % | **55.1 %** |
| Within 10 bpm | 63.7 % | 72.5 % | **73.0 %** |
| Bland-Altman bias (bpm) | −4.71 | −0.23 | −0.39 |
| 95 % limits of agreement (bpm) | −38.5 to +29.1 | −22.4 to +21.9 | **−21.0 to +20.2** |
| Video MAE (bpm) | 10.31 | **9.16** | 9.35 |
| Video Pearson r | – | 0.566 | **0.579** |
| Parameters | 0 | **0.712 M** | 4.270 M |

![Agreement](figures/g3_agreement.png)
*Figure 7. Ensemble agreement: clip scatter, one value per video, Bland-Altman plot (one value per video: bias −0.38 bpm, limits −24.5 to +23.7 bpm) and error distribution by dataset.*

![Overall metrics](figures/g3_overall_metrics.png)
*Figure 8. All BlockFormer variants and reference methods.*

### 4.2 Per dataset (clip MAE in bpm; video MAE in brackets)

| Dataset | POS | F50 (single) | Ensemble |
|---|:---:|:---:|:---:|
| UBFC-rPPG part 1 | 4.73 (2.37) | **3.11** (1.70) | 3.22 (2.16) |
| UBFC-rPPG part 2 | 4.15 (3.01) | **3.29** (2.63) | 3.33 (3.00) |
| PhysDrive (1 video) | 10.98 (0.33) | 4.28 (1.55) | **3.77** (2.84) |
| MM-HE | 17.70 (12.58) | 12.26 (11.22) | **11.64** (11.32) |

Ensemble Pearson r is 0.966 on UBFC part 1, 0.954 on UBFC part 2 and 0.360 on MM-HE. MM-HE makes up 58 of the 75 test videos, and its estimates stay in a much narrower range than its labels.

![Per dataset](figures/g3_per_dataset.png)
*Figure 9. Clip and video MAE by dataset.*

### 4.3 Paired comparisons (per-video MAE, 95 % bootstrap interval)

| Comparison | Difference (bpm) | Interval | Reading |
|---|:---:|:---:|---|
| F25 vs F0 | −0.30 | −0.69 to +0.07 | Not clearly different |
| F50 vs F0 | −0.56 | −1.03 to −0.13 | F50 better |
| F50D vs F50 | +0.17 | −0.18 to +0.55 | Not clearly different |
| Ensemble vs F50 | −0.54 | −1.06 to −0.03 | Ensemble better |

![Paired differences](figures/g3_paired_differences.png)
*Figure 10. Paired differences between model variants.*

### 4.4 Effect of the decoder (clip MAE in bpm)

| Model | Per-clip spectrum peak | Median of 5 clips | Viterbi path |
|---|:---:|:---:|:---:|
| F0 | 8.21 | 8.17 | **7.86** |
| F25 | 7.98 | 7.94 | **7.57** |
| F50 | 8.09 | 8.07 | **7.83** |
| F50D | 8.36 | 8.32 | **8.06** |
| Ensemble | 7.56 | 7.54 | **7.34** |

All three columns decode the heart-rate bin output. F50 reaches 7.66 bpm with its validation-selected combined output, which does not use Viterbi.

---

## 5. Challenge conditions

All conditions below are **simulated**. They do not replace real recordings.

### 5.1 Degraded video pixels (29 test videos)

The face pipeline was run again on degraded copies of the videos. MAE in bpm:

| Condition | Constraint | POS | F50 (single) | Ensemble |
|---|:---:|:---:|:---:|:---:|
| Clean | – | 8.11 | 5.92 | **5.90** |
| VGA | C4 | 8.77 | 6.24 | **6.15** |
| QVGA | C4 | 8.33 | **6.21** | 6.28 |
| Synthetic face mask | C7 | 8.17 | 6.00 | **5.87** |
| Wrinkle texture | supplementary | 8.25 | 6.08 | **5.83** |
| Low light (gain 0.17, about 50 lux) | C1 | 18.43 | 12.27 | **11.58** |
| Darker low light (gain 0.08) | C1 | 33.13 | 26.44 | **23.54** |
| 10 fps + 500 kbps | C5 | 43.44 | 19.47 | **16.76** |
| Low light + QVGA + 10 fps | combined | 24.37 | 14.58 | **13.70** |

Full ensemble metrics:

| Condition | MAE | RMSE | r | Bias | 95 % limits of agreement |
|---|:---:|:---:|:---:|:---:|:---:|
| Clean | 5.90 | 9.50 | 0.84 | −1.00 | −19.5 to +17.5 |
| VGA | 6.15 | 9.75 | 0.83 | −1.58 | −20.4 to +17.3 |
| QVGA | 6.28 | 9.94 | 0.82 | −1.27 | −20.6 to +18.0 |
| Synthetic face mask | 5.87 | 9.47 | 0.84 | −1.36 | −19.7 to +17.0 |
| Wrinkle texture | 5.83 | 9.37 | 0.85 | −1.37 | −19.5 to +16.8 |
| Low light | 11.58 | 14.98 | 0.49 | +0.77 | −28.6 to +30.1 |
| Darker low light | 23.54 | 28.47 | undefined | −22.72 | −56.3 to +10.9 |
| 10 fps + 500 kbps | 16.76 | 20.74 | 0.36 | +10.54 | −24.5 to +45.6 |
| Combined | 13.70 | 17.16 | 0.31 | −2.22 | −35.6 to +31.1 |

Resolution, mask and wrinkle texture leave the error close to the clean value. Low light and low bandwidth increase it substantially. In the darker low-light case the estimates carry no usable heart-rate information.

![Pixel conditions](figures/g3_pixel_conditions.png)
*Figure 11. MAE per condition, increase over clean, and heat map for all variants.*

![Signed error per condition](figures/g3_conditions_bland_altman.png)
*Figure 12. Signed error and Bland-Altman limits per condition (ensemble).*

### 5.2 Signal-level stress (all 4,897 test clips)

Degradations are applied to the block signals. "Unseen" severities were not used in training or validation: darker gain (0.03), 5 fps, harder low bandwidth, partial-width mask and colour shift.

| Model | Clean | Mean seen | Worst seen | Mean unseen | Worst unseen |
|---|:---:|:---:|:---:|:---:|:---:|
| F0 | 8.07 | 8.29 | 9.23 | 8.82 | 11.48 |
| F25 | 7.81 | 8.20 | 9.56 | 8.78 | 11.97 |
| F50 | 7.66 | 8.02 | 9.21 | 8.55 | 11.45 |
| F50D | 7.94 | 8.36 | 9.74 | 8.87 | 12.09 |
| **Ensemble** | **7.34** | **7.63** | **8.21** | **8.06** | **9.93** |

These errors are much lower than the pixel-level errors, so signal-level simulation is the easier test.

![Trade-off](figures/g3_tradeoff.png)
*Figure 13. Clean, seen and unseen severities.*

<details>
<summary><b>More stress results: per-preset heat map and internal targets</b></summary>

![Signal-level stress](figures/g3_signal_stress.png)
*Figure 14. MAE for each signal-level preset.*

![Internal targets](figures/g3_gates.png)
*Figure 15. Variants against our internal targets (clean ≤ 7.6, worst pixel condition ≤ 15, worst unseen severity ≤ 11 bpm). These are not competition thresholds.*

</details>

### 5.3 Two people in the frame (C3, 6 composite videos, ensemble)

| Face selection | Frames on target | MAE against target (bpm) |
|---|:---:|:---:|
| Largest face | 57.2 % | 11.08 |
| Kalman + Hungarian tracker | **100 %** | 11.52 |

The tracker keeps the intended person selected, but it did **not** reduce the heart-rate error.

![Multi-face tracking](figures/multiface_tracking_masked.png)
*Figure 16. Two recordings placed side by side (people masked). Green: tracked target. White: other detected face. In this example, both selection rules stay on the target.*

### 5.4 Face-mask handling

The error under the synthetic mask stays close to clean. However, the separate **mask-detection flag did not work**: it fired on 0 of 270 masked clips (and 0 of 270 clean clips).

<details>
<summary><b>Block validity and attention under a mask</b></summary>

![Block validity](figures/g3_mask_blocks.png)
*Figure 17. Fraction of frames in which each block is valid, clean and masked. Validity changes only slightly under the mask.*

![Mask attention](figures/run2_mask_attention.png)
*Figure 18. Mean block attention with and without a mask (earlier BlockFormer, BF1). The pattern barely changes. The lower blocks already receive little attention on clean input.*

</details>

---

## 6. Subgroups, confidence and cost

### 6.1 Subgroups (ensemble, MAE in bpm)

| Grouping | Worst group | Worst MAE | Best MAE | Gap |
|---|---|:---:|:---:|:---:|
| Skin tone, ITA estimate (all datasets) | V brown | 11.63 | 3.03 | 8.61 |
| Skin-tone label (MM-HE) | Fair | 12.42 | 11.40 | 1.02 |
| Age band (MM-HE) | 60+ | 14.94 | 10.23 | 4.71 |
| Lighting (MM-HE) | Dim | 14.42 | 8.22 | 6.20 |
| Protocol (MM-HE) | Task / walking | 11.79 | 11.54 | 0.24 |
| Cohort (MM-HE) | Abnormal | 11.67 | 11.62 | 0.05 |
| Dataset | MM-HE | 11.64 | 3.22 | 8.42 |

Some groups are small. Estimated skin tone is confounded with dataset: most light-skin videos are laboratory recordings, while most brown and dark ones come from MM-HE. These results do not isolate the effect of skin tone.

![Subgroups](figures/g3_subgroups.png)
*Figure 19. MAE by subgroup with 90 % bootstrap intervals. POS is blue. F0 and the ensemble share the red colour: within each group, F0 is the second bar and the ensemble is the last.*

### 6.2 Confidence and selective reporting (ensemble)

| Clips reported (most confident first) | 100 % | 80 % | 60 % | 40 % |
|---|:---:|:---:|:---:|:---:|
| MAE (bpm) | 7.34 | 5.96 | 4.94 | 4.91 |

Rejecting low-confidence clips lowers the error. Confidence is not perfectly ordered, however: error does not fall at every confidence step, and confidence values of good and bad clips overlap.

![Confidence](figures/g3_confidence.png)
*Figure 20. Selective-reporting curve, error by confidence octile and confidence histogram.*

### 6.3 Computational cost

| Quantity | Single model | Ensemble |
|---|:---:|:---:|
| Parameters | 0.712 M | 4.270 M |
| Compute per 10 s clip | 225 MMACs | 6 × 225 MMACs |
| Weight size (fp32) | 3.14 MB | about 6 × 3.14 MB |

On one CPU thread of a Kaggle machine, the measured stages were face detection (9.8 ms per call), region and skin processing (3.1 ms per frame) and the network (about 0.7 ms per frame), measured with the F0 and F25 models. The experiment's figure of **about 5.7 ms per frame assumes face detection on every 5th frame**. This package detects the face on **every** frame; the stage times add up to about 13.6 ms (calculated, not measured). The ensemble was not timed, and nothing was measured on a Raspberry Pi.

![Cost](figures/g3_edge_cost.png)
*Figure 21. Experiment timing with detection on every 5th frame, and accuracy against model size and compute (seed 42).*

---

## 7. Ablation studies

### 7.1 Waveform and spectral losses

An earlier BlockFormer experiment used the same data split (2 seeds).

| Training loss | Clip MAE | Seed SD | RMSE | r | Within 5 bpm |
|---|:---:|:---:|:---:|:---:|:---:|
| Heart-rate losses only | 11.28 | 1.86 | 15.04 | 0.41 | 34.0 % |
| **+ waveform and spectral losses** | **7.94** | **0.07** | **11.69** | **0.67** | **52.7 %** |

In the same experiment, adding degraded training videos (10.73) and filtering unreliable MM-HE labels (10.79) did not help.

### 7.2 Degradation library (BlockFormer)

| Variant | Clip MAE | RMSE | r | Within 5 bpm | Video MAE |
|---|:---:|:---:|:---:|:---:|:---:|
| F0, narrow library | 8.07 | 11.93 | 0.664 | 52.4 % | 9.71 |
| F25, wide 25 % | 7.81 | 11.55 | 0.687 | 54.0 % | 9.47 |
| **F50, wide 50 %** | **7.66** | 11.31 | 0.698 | 54.4 % | **9.16** |
| F50D, F50 + skin-tone reweighting | 7.94 | 11.73 | 0.670 | 53.1 % | 9.46 |

The wide library helped on clean test clips but not in every condition. For 10 fps + 500 kbps video, MAE was 14.45 (F0), 17.29 (F25) and 19.47 (F50).

<details>
<summary><b>Training curves (seed 42)</b></summary>

**F0**
![F0 curves](figures/g3_curves_F0.png)
**F25**
![F25 curves](figures/g3_curves_F25.png)
**F50**
![F50 curves](figures/g3_curves_F50.png)
**F50D**
![F50D curves](figures/g3_curves_F50D.png)

</details>

<details>
<summary><b>Earlier BlockFormer: block attention, severity curves and unseen datasets</b></summary>

![Block attention](figures/run2_block_attention.png)
*Figure 22. Mean attention on each of the 25 blocks, by dataset.*

![Severity curves](figures/run2_degradation_curves.png)
*Figure 23. Signal-level MAE against light level, resolution and frame rate.*

![Leave one dataset out](figures/run2_leave_one_dataset_out.png)
*Figure 24. Leave-one-dataset-out. Holding out UBFC part 2 raised its MAE from 3.37 to 13.06 bpm; holding out MM-HE raised its MAE from 12.59 to 14.35 bpm.*

</details>

<details>
<summary><b>Training techniques, one at a time (RhythmNet-style model, 2 seeds)</b></summary>

| Added to the plain recipe (MAE 8.20) | Clip MAE | Outcome against its reference |
|---|:---:|---|
| SNR block weights | 8.73 | Worse |
| Spectrum cross-entropy with HR bins | 7.82 | Better |
| Noise injection | 8.36 | Not clearly different |
| 10–15 fps resampling | 8.41 | Not clearly different |
| Mask block dropout | 8.56 | Not clearly different |
| Resolution and compression | 8.46 | Not clearly different |
| Skin-tone reweighting | 8.33 | Not clearly different |
| Huber loss | 8.08 | Not clearly different |
| All of the above | 8.39 | Not clearly different |
| All + degraded training videos | 12.07 | Worse than "all of the above" |
| Ensemble of the last two + Viterbi | 8.05 | Better than "all of the above" |

![Technique ablation, paired](figures/ablation_techniques_paired.png)
*Figure 25. Paired differences. The reference for each row is named in its label.*

![Technique ablation, metrics](figures/ablation_techniques_metrics.png)
*Figure 26. Overall metrics for each variant.*

</details>

<details>
<summary><b>Label reliability (RhythmNet-style model, 3 seeds)</b></summary>

| Training pool | All test | Reliable subset | MM-HE reliable | MM-HE unreliable |
|---|:---:|:---:|:---:|:---:|
| All videos | 8.17 | 7.39 | 11.07 | 18.71 |
| Unreliable MM-HE removed | 8.29 | 7.31 | 11.23 | 21.51 |
| Reliability-weighted sampling | 8.54 | 7.62 | 12.00 | 20.97 |
| Ensemble + Viterbi | 7.60 | 6.55 | 10.50 | 21.83 |

Removing or down-weighting unreliable labels did not improve accuracy.

![Label subsets](figures/ablation_label_subsets.png)
*Figure 27. MAE by label-reliability subset.*

![MM-HE scatter](figures/ablation_mmhe_scatter.png)
*Figure 28. MM-HE estimates against the spot label.*

</details>

<details>
<summary><b>Degradation library share (RhythmNet-style model, 11.47 M parameters, 3 seeds)</b></summary>

| Variant | L0 (clean only) | L1 (narrow) | W25 | **W50** | W100 |
|---|:---:|:---:|:---:|:---:|:---:|
| Clean MAE | 8.18 | 8.14 | 8.35 | **7.60** | 9.79 |
| Worst unseen severity | 14.8 | 11.6 | 12.6 | **10.8** | 12.5 |

![Library trade-off](figures/ablation_library_tradeoff.png)
*Figure 29. Clean accuracy against robustness for each library share.*

![RhythmNet overall](figures/g2_overall_metrics.png)
*Figure 30. Overall metrics by variant.*

![RhythmNet pixel conditions](figures/g2_pixel_conditions.png)
*Figure 31. Pixel-level conditions by variant.*

![RhythmNet agreement](figures/g2_agreement.png)
*Figure 32. W50 agreement for a single seed (the table above reports the 3-seed mean).*

</details>

---

## 8. Development history

These experiments led to the final model. Only rows with the same test set and clip step can be compared directly.

### 8.1 Same test set and 0.5 s clip step (75 videos, 4,897 clips)

| Experiment | Best model | Clip MAE | RMSE | r | Parameters |
|---|---|:---:|:---:|:---:|:---:|
| Teacher–student study | RhythmNet baseline | 8.21 | 12.01 | 0.66 | 11.47 M |
| Training-technique study | Spectrum cross-entropy variant | 7.82 | 11.23 | 0.70 | 11.47 M |
| Label-reliability study | Ensemble + Viterbi | 7.60 | 11.16 | 0.70 | 6 models |
| Degradation-library study | RhythmNet W50 | 7.60 | 11.34 | 0.69 | 11.47 M |
| First BlockFormer study | BF1 | 7.94 | 11.69 | 0.67 | 0.71 M |
| **Final study, single** | **BlockFormer F50** | **7.66** | 11.31 | 0.698 | **0.71 M** |
| **Final study, ensemble** | **6 × BlockFormer + Viterbi** | **7.34** | **10.53** | **0.740** | 4.27 M |

Models from different studies were not tested against each other pairwise, and seed counts differ (2 or 3). Treat differences below about 1 bpm with caution.

In the teacher–student study, the full teacher–student recipe (8.26 bpm) did not improve on the RhythmNet baseline (8.21 bpm).

### 8.2 Video models (1 s clip step, 2,020 test clips)

| Model | Clip MAE | Parameters |
|---|:---:|:---:|
| PhysMamba-style model, own simplified implementation | 11.11 | 0.50 M |
| Same, with self-supervised pre-training | 10.27 | 0.50 M |
| Temporal-shift student with distillation | 15.90 | 0.052 M |

Feature distillation and the pulse-band student variants collapsed during training (MAE above 40 bpm).

### 8.3 Backbone benchmark (different protocol)

We trained 17 backbone and temporal-head combinations on UBFC-rPPG part 2 and tested them on part 1 (8 videos, 1,157 clips, 1 seed, no validation-based selection).

| Model | MAE | RMSE | r |
|---|:---:|:---:|:---:|
| DenseNet-121 + GRU | 3.36 | 4.66 | 0.97 |
| ResNet-18 + BiGRU | 3.68 | 5.56 | 0.95 |
| ResNet-18 + Mamba | 3.77 | 5.94 | 0.94 |
| ResNet-34 + GRU | 4.04 | 6.55 | 0.94 |
| ResNet-18 + GRU (RhythmNet baseline) | 4.11 | 6.84 | 0.92 |

With 8 test videos and one seed, the gaps among these models are not established as significant.

---

## 9. Reading these results

* **Offline ensemble.** The 7.34 bpm result uses Viterbi smoothing over the whole recording.
* **Test-set reuse.** The same 75-video test split was used across successive studies, which informed later design choices. The reported error may therefore be optimistic for new data.
* **Dataset mix.** MM-HE is 58 of the 75 test videos and has one spot label per video, so it strongly affects the overall figures.
* **Small groups.** PhysDrive has one test video, and several subgroups are small.
* **Simulation.** All degraded conditions are generated in software.
* **Cross-dataset use.** Accuracy dropped on a dataset left out of training (Figure 24).

---

## 10. Discussion

**Method.** The face region is split into 25 skin blocks. BlockFormer runs one shared temporal network on every block, uses a transformer to weight the blocks by how reliable they are, and combines consecutive 10 s clips with a GRU. This lets it down-weight poor blocks without relying on one fixed forehead or cheek region.

**Robustness strategy.** Blocks with too few skin pixels are marked invalid and can be switched off, so the model can rely on the remaining parts of the face. During training, the block signals are randomly degraded to imitate conditions such as low light, low resolution, low frame rate and partial masking. The code can also apply some of these conditions to the video pixels for testing.

---

## 11. Repository layout

| Path | Content |
|---|---|
| `Round1_Baseline/process_round1.py` | Round 1 entry point: video to `.mat`, MP4 and CSV files |
| `facevitals/face_worker.py` | Face detection, skin mask, 5×5 blocks, pixel-level degradations, multi-face tracker |
| `facevitals/extraction.py` | Runs the face pipeline |
| `facevitals/signals.py` | Block signals, reference labels, ITA, POS / CHROM |
| `facevitals/maps.py` | Input maps, SNR weights, training degradations |
| `facevitals/model.py` | BlockFormer |
| `facevitals/data.py` | Clip sampling |
| `facevitals/infer.py` | Prediction, Viterbi, ensemble |
| `facevitals/metrics.py` | MAE, RMSE, Pearson r, Bland-Altman |
| `facevitals/datasets.py`, `train.py` | Dataset readers, subject-grouped split, training |
| `tools/verify_parity.py` | Compares this code with the original experiment's predictions |
| `figures/` | Figures used in this document |
| `weights/` (not included) | `F25_s42-44.pt`, `F50_s42-44.pt` |

This package is a cleaned port of the code of the final study; the face worker is unchanged. The code for the ablations, the other models and the report figures is not included. Their results are reported above for context and cannot be reproduced from this package.

**Figure privacy.** Faces and people in the example images are covered, and individual video identifiers have been removed from the MM-HE examples and label-check panels. Some other figures were cropped for the same reason.

---

## 12. Complete figure gallery

These are the remaining figures from all experiments. Identical copies appear once. Click a heading to open it.

Labels such as "FINAL" inside a chart mean the model selected **within that study**. The final submitted system is the one in Sections 1–6. Timing charts assume face detection on every 5th frame. Agreement figures show the summary panels only, and some may show one seed.

<details>
<summary><b>Face pipeline on the other datasets</b></summary>

**Face pipeline, UBFC-rPPG part 2 (face masked)**
![Face pipeline, UBFC-rPPG part 2 (face masked)](figures/gallery/common_03_pipeline_UBFC2_subject10_masked.png)

**Face pipeline, PhysDrive (face masked)**
![Face pipeline, PhysDrive (face masked)](figures/gallery/common_03_pipeline_PhysDrive_0001_AS_masked.png)

</details>

<details>
<summary><b>Teacher–student study</b> (18 figures)</summary>

RhythmNet baseline, student and teacher variants.

**Overall metrics**
![Teacher–student study: Overall metrics](figures/gallery/run1_10_overall_metrics.png)

**Results by dataset**
![Teacher–student study: Results by dataset](figures/gallery/run1_11_per_dataset.png)

**Agreement (summary panels)**
![Teacher–student study: Agreement (summary panels)](figures/gallery/run1_12_agreement_S3.png)

**Signal-level stress**
![Teacher–student study: Signal-level stress](figures/gallery/run1_13_stress_signal_level.png)

**Pixel-level conditions**
![Teacher–student study: Pixel-level conditions](figures/gallery/run1_21_pixel_conditions.png)

**Error against severity**
![Teacher–student study: Error against severity](figures/gallery/run1_22_degradation_curves.png)

**Block validity under a mask**
![Teacher–student study: Block validity under a mask](figures/gallery/run1_23_mask_blocks.png)

**Subgroups (recomputed from saved predictions)**
![Teacher–student study: Subgroups (recomputed from saved predictions)](figures/gallery/run1_30_subgroups_recomputed.png)

**Confidence and selective reporting**
![Teacher–student study: Confidence and selective reporting](figures/gallery/run1_31_confidence.png)

**Leave-one-dataset-out**
![Teacher–student study: Leave-one-dataset-out](figures/gallery/run1_40_lodo.png)

**Training curves, L0 (seed 42)**
![Teacher–student study: Training curves, L0 (seed 42)](figures/gallery/run1_curves_L0_seed_42.png)

**Training curves, L3 (seed 42)**
![Teacher–student study: Training curves, L3 (seed 42)](figures/gallery/run1_curves_L3_seed_42.png)

**Training curves, R (seed 42)**
![Teacher–student study: Training curves, R (seed 42)](figures/gallery/run1_curves_R_seed_42.png)

**Training curves, S0 (seed 42)**
![Teacher–student study: Training curves, S0 (seed 42)](figures/gallery/run1_curves_S0_seed_42.png)

**Training curves, S1 (seed 42)**
![Teacher–student study: Training curves, S1 (seed 42)](figures/gallery/run1_curves_S1_seed_42.png)

**Training curves, S2 (seed 42)**
![Teacher–student study: Training curves, S2 (seed 42)](figures/gallery/run1_curves_S2_seed_42.png)

**Training curves, S3 (seed 42)**
![Teacher–student study: Training curves, S3 (seed 42)](figures/gallery/run1_curves_S3_seed_42.png)

**Training curves, T (seed 42)**
![Teacher–student study: Training curves, T (seed 42)](figures/gallery/run1_curves_T_seed_42.png)

</details>

<details>
<summary><b>First BlockFormer study</b> (13 figures)</summary>

Variants R, R2 and BF0–BF3.

**Overall metrics**
![First BlockFormer study: Overall metrics](figures/gallery/run2_10_overall_metrics.png)

**Results by dataset**
![First BlockFormer study: Results by dataset](figures/gallery/run2_11_per_dataset.png)

**Agreement (summary panels)**
![First BlockFormer study: Agreement (summary panels)](figures/gallery/run2_12_agreement_ENS.png)

**Signal-level stress**
![First BlockFormer study: Signal-level stress](figures/gallery/run2_13_stress_signal_level.png)

**Pixel-level conditions**
![First BlockFormer study: Pixel-level conditions](figures/gallery/run2_21_pixel_conditions.png)

**Subgroups**
![First BlockFormer study: Subgroups](figures/gallery/run2_30_subgroups.png)

**Confidence and selective reporting**
![First BlockFormer study: Confidence and selective reporting](figures/gallery/run2_31_confidence.png)

**Training curves, BF0 (seed 42)**
![First BlockFormer study: Training curves, BF0 (seed 42)](figures/gallery/run2_curves_BF0_seed_42.png)

**Training curves, BF1 (seed 42)**
![First BlockFormer study: Training curves, BF1 (seed 42)](figures/gallery/run2_curves_BF1_seed_42.png)

**Training curves, BF2 (seed 42)**
![First BlockFormer study: Training curves, BF2 (seed 42)](figures/gallery/run2_curves_BF2_seed_42.png)

**Training curves, BF3 (seed 42)**
![First BlockFormer study: Training curves, BF3 (seed 42)](figures/gallery/run2_curves_BF3_seed_42.png)

**Training curves, R2 (seed 42)**
![First BlockFormer study: Training curves, R2 (seed 42)](figures/gallery/run2_curves_R2_seed_42.png)

**Training curves, R (seed 42)**
![First BlockFormer study: Training curves, R (seed 42)](figures/gallery/run2_curves_R_seed_42.png)

</details>

<details>
<summary><b>Training-technique study</b> (19 figures)</summary>

RhythmNet-style model, variants B0–B10.

**Results by dataset**
![Training-technique study: Results by dataset](figures/gallery/nb2_11_per_dataset.png)

**Agreement (summary panels)**
![Training-technique study: Agreement (summary panels)](figures/gallery/nb2_12_agreement_ENS.png)

**Signal-level stress**
![Training-technique study: Signal-level stress](figures/gallery/nb2_13_stress_signal_level.png)

**Pixel-level conditions**
![Training-technique study: Pixel-level conditions](figures/gallery/nb2_21_pixel_conditions.png)

**Signed error by condition**
![Training-technique study: Signed error by condition](figures/gallery/nb2_21b_conditions_bland_altman.png)

**Subgroups**
![Training-technique study: Subgroups](figures/gallery/nb2_30_subgroups.png)

**Confidence and selective reporting**
![Training-technique study: Confidence and selective reporting](figures/gallery/nb2_31_confidence.png)

**Processing cost**
![Training-technique study: Processing cost](figures/gallery/nb2_41_edge.png)

**Training curves, B0 (seed 42)**
![Training-technique study: Training curves, B0 (seed 42)](figures/gallery/nb2_curves_B0_seed_42.png)

**Training curves, B10 (seed 42)**
![Training-technique study: Training curves, B10 (seed 42)](figures/gallery/nb2_curves_B10_seed_42.png)

**Training curves, B1 (seed 42)**
![Training-technique study: Training curves, B1 (seed 42)](figures/gallery/nb2_curves_B1_seed_42.png)

**Training curves, B2 (seed 42)**
![Training-technique study: Training curves, B2 (seed 42)](figures/gallery/nb2_curves_B2_seed_42.png)

**Training curves, B3 (seed 42)**
![Training-technique study: Training curves, B3 (seed 42)](figures/gallery/nb2_curves_B3_seed_42.png)

**Training curves, B4 (seed 42)**
![Training-technique study: Training curves, B4 (seed 42)](figures/gallery/nb2_curves_B4_seed_42.png)

**Training curves, B5 (seed 42)**
![Training-technique study: Training curves, B5 (seed 42)](figures/gallery/nb2_curves_B5_seed_42.png)

**Training curves, B6 (seed 42)**
![Training-technique study: Training curves, B6 (seed 42)](figures/gallery/nb2_curves_B6_seed_42.png)

**Training curves, B7 (seed 42)**
![Training-technique study: Training curves, B7 (seed 42)](figures/gallery/nb2_curves_B7_seed_42.png)

**Training curves, B8 (seed 42)**
![Training-technique study: Training curves, B8 (seed 42)](figures/gallery/nb2_curves_B8_seed_42.png)

**Training curves, B9 (seed 42)**
![Training-technique study: Training curves, B9 (seed 42)](figures/gallery/nb2_curves_B9_seed_42.png)

</details>

<details>
<summary><b>Label-reliability study</b> (13 figures)</summary>

RhythmNet-style model, variants G0–G2.

**Overall metrics**
![Label-reliability study: Overall metrics](figures/gallery/g1_10_overall_metrics.png)

**Results by dataset**
![Label-reliability study: Results by dataset](figures/gallery/g1_11_per_dataset.png)

**Agreement (summary panels)**
![Label-reliability study: Agreement (summary panels)](figures/gallery/g1_12_agreement_ENS.png)

**Signal-level stress**
![Label-reliability study: Signal-level stress](figures/gallery/g1_13_stress_signal_level.png)

**Paired differences**
![Label-reliability study: Paired differences](figures/gallery/g1_15_paired_differences.png)

**Pixel-level conditions**
![Label-reliability study: Pixel-level conditions](figures/gallery/g1_21_pixel_conditions.png)

**Signed error by condition**
![Label-reliability study: Signed error by condition](figures/gallery/g1_21b_conditions_bland_altman.png)

**Subgroups**
![Label-reliability study: Subgroups](figures/gallery/g1_30_subgroups.png)

**Confidence and selective reporting**
![Label-reliability study: Confidence and selective reporting](figures/gallery/g1_31_confidence.png)

**Processing cost**
![Label-reliability study: Processing cost](figures/gallery/g1_41_edge.png)

**Training curves, G0 (seed 42)**
![Label-reliability study: Training curves, G0 (seed 42)](figures/gallery/g1_curves_G0_seed_42.png)

**Training curves, G1 (seed 42)**
![Label-reliability study: Training curves, G1 (seed 42)](figures/gallery/g1_curves_G1_seed_42.png)

**Training curves, G2 (seed 42)**
![Label-reliability study: Training curves, G2 (seed 42)](figures/gallery/g1_curves_G2_seed_42.png)

</details>

<details>
<summary><b>Degradation-library study</b> (12 figures)</summary>

RhythmNet-style model, variants L0, L1, W25, W50 and W100.

**Results by dataset**
![Degradation-library study: Results by dataset](figures/gallery/g2_11_per_dataset.png)

**Signal-level stress**
![Degradation-library study: Signal-level stress](figures/gallery/g2_13_stress_signal_level.png)

**Paired differences**
![Degradation-library study: Paired differences](figures/gallery/g2_15_paired_differences.png)

**Signed error by condition**
![Degradation-library study: Signed error by condition](figures/gallery/g2_21b_conditions_bland_altman.png)

**Subgroups**
![Degradation-library study: Subgroups](figures/gallery/g2_30_subgroups.png)

**Confidence and selective reporting**
![Degradation-library study: Confidence and selective reporting](figures/gallery/g2_31_confidence.png)

**Processing cost**
![Degradation-library study: Processing cost](figures/gallery/g2_41_edge.png)

**Training curves, L0 (seed 42)**
![Degradation-library study: Training curves, L0 (seed 42)](figures/gallery/g2_curves_L0_seed_42.png)

**Training curves, L1 (seed 42)**
![Degradation-library study: Training curves, L1 (seed 42)](figures/gallery/g2_curves_L1_seed_42.png)

**Training curves, W100 (seed 42)**
![Degradation-library study: Training curves, W100 (seed 42)](figures/gallery/g2_curves_W100_seed_42.png)

**Training curves, W25 (seed 42)**
![Degradation-library study: Training curves, W25 (seed 42)](figures/gallery/g2_curves_W25_seed_42.png)

**Training curves, W50 (seed 42)**
![Degradation-library study: Training curves, W50 (seed 42)](figures/gallery/g2_curves_W50_seed_42.png)

</details>

<details>
<summary><b>PhysMamba-style video model</b> (12 figures)</summary>

Variants M0 and M1; 1 s clip step.

**Overall metrics**
![PhysMamba-style video model: Overall metrics](figures/gallery/nb5_10_overall_metrics.png)

**Results by dataset**
![PhysMamba-style video model: Results by dataset](figures/gallery/nb5_11_per_dataset.png)

**Agreement (summary panels)**
![PhysMamba-style video model: Agreement (summary panels)](figures/gallery/nb5_12_agreement_M0.png)

**Signal-level stress**
![PhysMamba-style video model: Signal-level stress](figures/gallery/nb5_13_stress_signal_level.png)

**Paired differences**
![PhysMamba-style video model: Paired differences](figures/gallery/nb5_15_paired_differences.png)

**Pixel-level conditions**
![PhysMamba-style video model: Pixel-level conditions](figures/gallery/nb5_21_pixel_conditions.png)

**Signed error by condition**
![PhysMamba-style video model: Signed error by condition](figures/gallery/nb5_21b_conditions_bland_altman.png)

**Subgroups**
![PhysMamba-style video model: Subgroups](figures/gallery/nb5_30_subgroups.png)

**Confidence and selective reporting**
![PhysMamba-style video model: Confidence and selective reporting](figures/gallery/nb5_31_confidence.png)

**Processing cost**
![PhysMamba-style video model: Processing cost](figures/gallery/nb5_41_edge.png)

**Training curves, M0 (seed 42)**
![PhysMamba-style video model: Training curves, M0 (seed 42)](figures/gallery/nb5_curves_M0_seed_42.png)

**Training curves, M1 (seed 42)**
![PhysMamba-style video model: Training curves, M1 (seed 42)](figures/gallery/nb5_curves_M1_seed_42.png)

</details>

<details>
<summary><b>Distilled student models</b> (17 figures)</summary>

**Warning:** S3 and S4a–S4c collapsed during training. The chart label "FINAL student" (S4b) refers to a failed model; its agreement, condition, subgroup and confidence plots are not usable results.

**Overall metrics**
![Distilled student models: Overall metrics](figures/gallery/nb6_10_overall_metrics.png)

**Results by dataset**
![Distilled student models: Results by dataset](figures/gallery/nb6_11_per_dataset.png)

**Agreement (summary panels)**
![Distilled student models: Agreement (summary panels)](figures/gallery/nb6_12_agreement_S4b.png)

**Signal-level stress**
![Distilled student models: Signal-level stress](figures/gallery/nb6_13_stress_signal_level.png)

**Paired differences**
![Distilled student models: Paired differences](figures/gallery/nb6_15_paired_differences.png)

**Pixel-level conditions**
![Distilled student models: Pixel-level conditions](figures/gallery/nb6_21_pixel_conditions.png)

**Signed error by condition**
![Distilled student models: Signed error by condition](figures/gallery/nb6_21b_conditions_bland_altman.png)

**Subgroups**
![Distilled student models: Subgroups](figures/gallery/nb6_30_subgroups.png)

**Confidence and selective reporting**
![Distilled student models: Confidence and selective reporting](figures/gallery/nb6_31_confidence.png)

**Processing cost**
![Distilled student models: Processing cost](figures/gallery/nb6_41_edge.png)

**Training curves, S0 (seed 42)**
![Distilled student models: Training curves, S0 (seed 42)](figures/gallery/nb6_curves_S0_seed_42.png)

**Training curves, S1 (seed 42)**
![Distilled student models: Training curves, S1 (seed 42)](figures/gallery/nb6_curves_S1_seed_42.png)

**Training curves, S2 (seed 42)**
![Distilled student models: Training curves, S2 (seed 42)](figures/gallery/nb6_curves_S2_seed_42.png)

**Training curves, S3 (seed 42)**
![Distilled student models: Training curves, S3 (seed 42)](figures/gallery/nb6_curves_S3_seed_42.png)

**Training curves, S4a (seed 42)**
![Distilled student models: Training curves, S4a (seed 42)](figures/gallery/nb6_curves_S4a_seed_42.png)

**Training curves, S4b (seed 42)**
![Distilled student models: Training curves, S4b (seed 42)](figures/gallery/nb6_curves_S4b_seed_42.png)

**Training curves, S4c (seed 42)**
![Distilled student models: Training curves, S4c (seed 42)](figures/gallery/nb6_curves_S4c_seed_42.png)

</details>

<details>
<summary><b>Temporal-shift video model: failed run</b> (5 figures)</summary>

**Warning: no trained-model results.** Every training step failed, so these charts show only reference methods and data checks.

**Overall metrics**
![Temporal-shift video model: failed run: Overall metrics](figures/gallery/nb3_10_overall_metrics.png)

**Results by dataset**
![Temporal-shift video model: failed run: Results by dataset](figures/gallery/nb3_11_per_dataset.png)

**Pixel-level conditions**
![Temporal-shift video model: failed run: Pixel-level conditions](figures/gallery/nb3_21_pixel_conditions.png)

**Block validity under a mask**
![Temporal-shift video model: failed run: Block validity under a mask](figures/gallery/nb3_23_mask_blocks.png)

**Subgroups**
![Temporal-shift video model: failed run: Subgroups](figures/gallery/nb3_30_subgroups.png)

</details>
