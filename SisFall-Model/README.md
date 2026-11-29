# SisFall-Model: Activity-Aware Fall Detection, Anomaly Scoring and Fall Severity Estimation from Wearable Sensor Signals

**A four-stage research pipeline that turns waist-worn accelerometer and gyroscope signals into time-frequency mosaic images, recognises the daily activity being performed, scores each window for fall-like abnormality *relative to that activity*, and (by design) estimates how severe a fall's impact was from the raw, unnormalised signals.**

| | |
|---|---|
| **Dataset** | [SisFall](http://sistemic.udea.edu.co/en/research/projects/english-falls/): 38 subjects (23 young adults, 15 elderly), 200 Hz, 19 ADL types, 15 simulated fall types |
| **Stage 1** | Sensor-to-image: CWT scalogram, STFT spectrogram and CWT-based kurtogram packed into two 2 x 2 RGB mosaic formats |
| **Stage 2** | EfficientNetV2-S, 15-class activity classifier: **96.65 %** test accuracy, macro-F1 **0.9562** |
| **Stage 3** | Four activity-specific PatchCore detectors: strong for Walking and Jogging (ROC-AUC > 0.999), **weak for Sitting and Standing_GettingUp** (specificity 3.56 % and 14.04 %) |
| **Stage 4** | Fall severity: a physics-based kinematic impact index computed from the raw signals (primary: vertical impact velocity; secondary: vertical kinetic energy). **Designed, not yet implemented; no results** |
| **Status** | Stages 1 to 3 implemented and executed; Stages 2 and 3 were trained and evaluated separately. The routing from Stage 2 to Stage 3 and the whole of Stage 4 are designed but not implemented |
| **Validation** | Window-wise splits only (every subject appears in both training and evaluation data). Results are **in-distribution**, not evidence of generalisation to unseen people |

> [!IMPORTANT]
> **What is and is not implemented.** Stages 1, 2 and 3 are implemented and were executed; every result in this document is copied from recorded notebook outputs. Three parts are **designed only, with no runnable code**: the classifier-to-PatchCore routing (described only by a commented example at the end of the PatchCore trainer cell), a unified fall/no-fall inference step, and the **Stage 4 fall severity index** ([Section 9](#9-stage-4-fall-severity-estimation)). Stages 2 and 3 were evaluated with **window-wise splits**. See [Section 11](#11-validation-protocol-and-limitations).

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Project Status](#2-project-status)
3. [The SisFall Dataset](#3-the-sisfall-dataset)
4. [Pipeline Files and Data Flow](#4-pipeline-files-and-data-flow)
5. [End-to-End System Architecture](#5-end-to-end-system-architecture)
6. [Stage 1: Sensor-to-Image Generation](#6-stage-1-sensor-to-image-generation)
7. [Stage 2: EfficientNetV2-S Activity Classification](#7-stage-2-efficientnetv2-s-activity-classification)
8. [Stage 3: Activity-Specific PatchCore Anomaly Detection](#8-stage-3-activity-specific-patchcore-anomaly-detection)
9. [Stage 4: Fall Severity Estimation](#9-stage-4-fall-severity-estimation)
10. [Experimental Results](#10-experimental-results)
11. [Validation Protocol and Limitations](#11-validation-protocol-and-limitations)
12. [References](#12-references)

---

## 1. Project Overview

Fall detection from wearable inertial sensors is usually framed as a single binary classification problem. This pipeline splits it into three questions:

1. **Which activity is this window?** Identify the daily activity a 5-second sensor window belongs to (Stage 2).
2. **Is this window abnormal for that activity?** Compare the window with a memory bank of normal windows from the same activity group, and flag it when its anomaly score reaches an activity-specific, calibrated threshold (Stage 3).
3. **How hard was the impact?** For a fall, estimate the downward speed of the waist just before impact from the raw, unnormalised signals, as a continuous kinematic impact index (Stage 4, designed).

The same signal energy can be routine in one context (jogging) and alarming in another (sitting down). Separating the first two questions lets each anomaly detector model a narrower, more homogeneous notion of "normal". The two learning paradigms also fit the data: many well-labelled ADL windows suit a **supervised** classifier, while scarce, simulated and varied falls suit a **one-class** detector that learns only what normal movement looks like. The third question needs absolute signal magnitude, which the images do not keep, so it is answered from the raw signals instead of the images.

### 1.1 The four stages

| Stage | Location | Responsibility | Key technology | Status |
|---|---|---|---|---|
| 1. Sensor-to-image generation | `Dataset to image generation model/` | Converts raw SisFall `.txt` recordings into two purpose-built RGB mosaic datasets | Morlet CWT, STFT, sliding-window kurtosis, global ADL-only colour bounds | Implemented |
| 2. Activity classification | `EfficientNetV2-S Model/` | Predicts one of 15 merged daily-activity classes from the ADL mosaic | EfficientNetV2-S, progressive fine-tuning, focal loss, class balancing, EMA/SWA, 3-crop TTA, Grad-CAM | Implemented |
| 3. Anomaly detection | `PatchCore model/` | Builds four activity-specific one-class detectors from the PatchCore mosaic | Frozen WideResNet-50-2, multi-layer patch embeddings, greedy coreset memory banks, max nearest-neighbour distance, calibrated thresholds, heatmaps | Implemented |
| 4. Fall severity estimation | Planned script `severity_index.py` (not yet written) | Computes one kinematic impact index per fall trial from the raw signals | Unit conversion, orientation filter, SVM-peak impact, integrated vertical velocity, kinetic energy | **Designed only** |

### 1.2 Headline results

| Model | Result |
|---|---|
| EfficientNetV2-S (2,477 test windows, 3-crop TTA) | Accuracy **96.65 %**, macro-F1 **0.9562**, weighted-F1 **0.9666**, Top-2 **99.64 %**, Top-3 **99.92 %** |
| PatchCore, Walking | Recall 99.86 %, specificity 91.97 %, ROC-AUC 0.9996 |
| PatchCore, Jogging | Recall 100.00 %, specificity 90.14 %, ROC-AUC 0.9992 |
| PatchCore, Sitting | Recall 99.86 %, specificity **3.56 %**, ROC-AUC 0.8072 |
| PatchCore, Standing_GettingUp | Recall 100.00 %, specificity **14.04 %**, ROC-AUC 0.7568 |
| Severity index (Stage 4) | **No results yet.** With no severity labels in SisFall, it will be judged by construct-validity tests, not by an accuracy figure |

High recall alone does not make a detector usable: the Sitting and Standing_GettingUp detectors flag almost every normal window. Full tables are in [Section 10](#10-experimental-results).

---

## 2. Project Status

| Component | Status | Evidence |
|---|---|---|
| Stage 1: dual-mosaic generation script | Implemented | `SisFall_RGB_Mosaic_images_Pipeline.py` |
| Stage 2: EfficientNetV2-S training and evaluation | Implemented, executed, results recorded | Notebook cell outputs |
| Stage 3: organiser, window refiner, four detectors, calibration, evaluation, heatmaps, manual verification | Implemented, executed, results recorded | Notebook cell outputs |
| Classifier-to-PatchCore routing | **Designed only** (commented example, no executable code) | End of PatchCore trainer cell |
| Unified end-to-end inference | **Not implemented** | n/a |
| Anomaly detectors for the other 10 classifier classes | **Not implemented** | Only 4 detector groups exist |
| Stage 4: fall severity index | **Designed only**: method, outputs and validation plan specified; no code, outputs or results | Design note *Fall Severity Estimation: What, Why and How in the SisFall Pipeline* (30 Nov 2026); all ten work-plan tasks still open |
| Subject-independent validation (e.g. LOSO) | **Not performed** | Both splits are window-wise |

---

## 3. The SisFall Dataset

**SisFall** is a public dataset of simulated falls and activities of daily living (ADLs) recorded with a self-developed device (two accelerometers and one gyroscope) fixed to the waist as a belt buckle, released by the SISTEMIC research group, Universidad de Antioquia, Colombia.

- Official page: <http://sistemic.udea.edu.co/en/research/projects/english-falls/>
- Dataset paper: Sucerquia, A.; López, J.D.; Vargas-Bonilla, J.F. *SisFall: A Fall and Movement Dataset.* Sensors 2017, 17(1), 198. <https://doi.org/10.3390/s17010198>

### 3.1 Subjects

| Group | Subject IDs | Count | Age (years) | Activities performed (per the dataset paper) |
|---|---|---|---|---|
| Young adults | `SA01` to `SA23` | 23 (11 male, 12 female) | 19 to 30 | All 19 ADL types and all 15 fall types |
| Elderly | `SE01` to `SE15` | 15 (8 male, 7 female) | 60 to 75 | No falls, and not D06, D13, D18 or D19 (on the advice of a sports physician); some also skipped other activities because of personal impairments. **Exception:** `SE06` (aged 60, a judo expert) performed all ADLs and all falls |
| **Total** | | **38** | | |

The generated data are consistent with this. `SE06` is the only elderly subject that appears in fall filenames in the PatchCore logs. The classes built from D13, D18 and D19 each have exactly 360 windows, which is 24 subjects (23 `SA` + `SE06`) x 15 windows, and Stairs_Fast (D06) averages 43.4 windows per subject over the same 24 subjects. The pipeline enforces the subject-folder pattern `^(SA|SE)\d{2}$`. Per-subject age, height and weight are listed in the SisFall readme.

### 3.2 Recording format and sensors

Each trial is a plain-text file (one row per sample, nine data columns) sampled at **200 Hz**, named `{code}_{subject}_R{repetition}.txt` (e.g. `D01_SA01_R01.txt`, `F05_SA01_R02.txt`). Values are raw analogue-to-digital converter (ADC) counts.

| Sensor | Type | Range, resolution (dataset paper) | Columns | Name in code | Used by |
|---|---|---|---|---|---|
| ADXL345 | Accelerometer | ±16 g, 13 bits | 0 to 2 (X, Y, Z) | `Acc1` | Stages 1 and 4 |
| ITG3200 | Gyroscope | ±2000 °/s, 16 bits | 3 to 5 (X, Y, Z) | `Gyro` | Stages 1 and 4 |
| MMA8451Q | Accelerometer | ±8 g, 14 bits | 6 to 8 (X, Y, Z) | `Acc2` | **Not used** (deliberately dropped) |

The script maps `Acc1`, `Gyro` and `Acc2` to column triplets 0-2, 3-5 and 6-8; the chip names come from the SisFall documentation, not the script. `Acc2` is excluded because it is a second accelerometer at the same mounting location and is judged redundant with `Acc1`, whereas the gyroscope adds a complementary modality (angular velocity). Dropping it also makes the mosaic a square 2 x 2 grid. On the device, the positive z-axis points forward, the positive y-axis in the gravity direction and the positive x-axis to the wearer's right.

Stage 1 uses the raw counts directly, because its per-recording normalisation makes physical units irrelevant to the images. Stage 4 must convert counts to physical units, because it needs absolute magnitude ([Section 9.4](#94-algorithm-planned-severity_indexpy)).

### 3.3 Activity labels

**Activities of Daily Living (D01 to D19)**

| Code | Activity | Code | Activity |
|---|---|---|---|
| D01 | Walking slowly | D11 | Sitting, trying to get up, collapse into chair |
| D02 | Walking quickly | D12 | Sitting, lying down slowly, sit again |
| D03 | Jogging slowly | D13 | Sitting, lying down quickly, sit again |
| D04 | Jogging quickly | D14 | Back and lateral position change |
| D05 | Stairs, slowly | D15 | Standing, bending at knees, getting up |
| D06 | Stairs, quickly | D16 | Standing, bending without knees, getting up |
| D07 | Sit, half-height chair, slowly | D17 | Get into a car, sit, get out |
| D08 | Sit, half-height chair, quickly | D18 | Stumble while walking |
| D09 | Sit, low-height chair, slowly | D19 | Gentle jump to reach an object |
| D10 | Sit, low-height chair, quickly | | |

**Simulated Falls (F01 to F15)**, with the PatchCore detector each is assigned to (Stage 3) and the validation group each belongs to for the severity index (Stage 4):

| Code | Fall type | PatchCore group (Stage 3) | Severity validation group (Stage 4) |
|---|---|---|---|
| F01 | Forward fall while walking, caused by a slip | Walking | Standing-height |
| F02 | Backward fall while walking, caused by a slip | Walking | Standing-height |
| F03 | Lateral fall while walking, caused by a slip | Walking | Standing-height |
| F04 | Forward fall while walking, caused by a trip | Walking | Standing-height |
| F05 | Forward fall while jogging, caused by a trip | Jogging | Standing-height |
| F06 | Vertical fall while walking, caused by fainting | Walking | Standing-height |
| F07 | Fall while walking with hands on a table to dampen it, caused by fainting | Walking | Standing-height |
| F08 | Forward fall when trying to get up | Standing_GettingUp | Sit-down / get-up |
| F09 | Lateral fall when trying to get up | Standing_GettingUp | Sit-down / get-up |
| F10 | Forward fall when trying to sit down | Sitting | Sit-down / get-up |
| F11 | Backward fall when trying to sit down | Sitting | Sit-down / get-up |
| F12 | Lateral fall when trying to sit down | Sitting | Sit-down / get-up |
| F13 | Forward fall while sitting, caused by fainting or falling asleep | Sitting | Seated |
| F14 | Backward fall while sitting, caused by fainting or falling asleep | Sitting | Seated |
| F15 | Lateral fall while sitting, caused by fainting or falling asleep | Sitting | Seated |

Both groupings are manual judgements from the fall descriptions. The PatchCore grouping assigns each fall to the activity during which it occurs; the severity grouping is used only to test the severity index and is never used as a severity label.

### 3.4 Trial structure

| Activities | Trials per subject | Trial duration | Full 5-s windows per trial (2.5-s hop) |
|---|---|---|---|
| D01 to D04 (walking, jogging) | 1 | 100 s | 39 |
| D05, D06 (stairs), D17 (car) | 5 | 25 s | 9 |
| D07 to D16, D18, D19 | 5 | 12 s | 3 |
| F01 to F15 (falls) | 5 | 15 s | 5 |

Durations and trial counts are from the dataset paper. The generated data match: about 39 windows per subject for D01 and D02, exactly 15 windows per subject for D11 to D16, D18 and D19, and about 4.9 windows per fall trial. The dataset paper reports 1,798 fall trials in total.

### 3.5 Dataset limitations relevant to this pipeline

- **Simulated, cushioned falls.** All falls were simulated by volunteers using safety landing mats; they are not real-world falls.
- **Young-adult-dominated falls.** Only one elderly participant (`SE06`) performed falls. The dataset authors note that he is not representative of the population, being a judo expert who always tried to cushion the falls, and that young volunteers tend to simulate falls faster, without trying to avoid the impact.
- **No severity or injury labels.** SisFall labels only the activity or fall scenario.

---

## 4. Pipeline Files and Data Flow

### 4.1 Code files

```text
SisFall-Model/
├── README.md
├── Dataset to image generation model/
│   └── SisFall_RGB_Mosaic_images_Pipeline.py              # Stage 1: raw SisFall -> Mosaic_ADL_2x2 + Mosaic_PatchCore_2x2
├── EfficientNetV2-S Model/
│   └── sisfall-efficientnetv2-s-train2-advanced2.ipynb    # Stage 2: cell 0 discovery, cell 1 full training/evaluation script
└── PatchCore model/
    └── sisfall-patchcore-train5.ipynb                     # Stage 3: 6 cells (discovery, organiser, refiner, trainer, heatmaps, verification)

# Stage 4 (planned, not yet created; location not yet decided)
#   severity_index.py                                      # raw fall trial -> one row of severity measures per trial
```

### 4.2 Data produced by each stage

```text
<project_root>/
├── SisFall_dataset/                              # INPUT: raw SisFall data (read by Stage 1 and, planned, Stage 4)
│   ├── SA01/ ... SA23/                           #   *.txt trials
│   └── SE01/ ... SE15/
│
└── Generated_Images_Mosaic/                      # STAGE 1 OUTPUT
    ├── Mosaic_ADL_2x2/                           #   384 x 384 mosaics -> Stage 2
    │   ├── Daily Living/{activity}/{subject}/{stem}.png   # e.g. Walking_Slow/SA01/D01_SA01_R01_T0.0-5.0s.png
    │   └── Fall/{subject}/{stem}.png                       # e.g. SA01/F05_SA01_R02_T5.0-10.0s.png
    └── Mosaic_PatchCore_2x2/                     #   456 x 456 mosaics -> Stage 3
        ├── Daily Living/{activity}/{subject}/{stem}.png
        └── Fall/{subject}/{stem}.png
```

`{activity}` is the folder name from `ACTIVITY_LABELS` (e.g. `Walking_Slow`, `Sit_HalfHeight_Fast`, `Collapse_Into_Chair`). Window filenames follow `{trial}_T{t0:.1f}-{t1:.1f}s.png`; the time suffix is omitted when a recording yields only one window.

**Stage 3 working structure** (built inside the notebook's working directory):

```text
PatchCore_Ready/                                  # built by cell 1 (copies), modified by cell 2 (moves)
└── {Walking | Jogging | Sitting | Standing_GettingUp}/
    ├── train/good/{sub_activity}/*.png           # normal windows for the memory bank, one folder per source ADL
    └── test/
        ├── good/*.png                            # held-out normal ADL windows
        ├── anomaly/*.png                         # refined fall windows (top-2 kurtogram intensity per trial)
        ├── prefall_context/*.png                 # early windows from fall trials, treated as normal
        └── anomaly_excluded_ambiguous_postfall/  # set aside (moved, not deleted)

patchcore_models/                                 # cell 3: memory_bank_{Activity}.pt, analysis plots, patchcore_summary.csv
heatmap_visualizations/                           # cell 4: overview grids, 15-image individual test suite
manual_verification/                              # cell 5: window-selection spot checks
```

**Stage 4 planned outputs** (none produced yet):

```text
subjects.csv                                      # per-subject body mass, copied from the SisFall readme
severity_features.csv                             # one row per fall trial: times, v_impact, KE, KE per kg, comparators, quality flag
```

---

## 5. End-to-End System Architecture

Solid arrows are implemented; dashed arrows and dashed boxes are designed but not implemented.

```mermaid
flowchart TD
    A["Raw SisFall recordings (.txt)<br/>SA01-SA23, SE01-SE15, 200 Hz, raw ADC counts<br/>Acc1 + Gyro used, Acc2 dropped"] --> B["Stage 1: per-axis normalisation of the full recording<br/>5 s windows, 50% overlap, 3 s context padding"]
    B --> C["Per-window transforms, computed once<br/>CWT scalogram | STFT spectrogram | sliding-kurtosis kurtogram"]
    C --> D["Mosaic_ADL_2x2<br/>Acc1/Gyro x scalogram/spectrogram<br/>384 x 384"]
    C --> E["Mosaic_PatchCore_2x2<br/>Acc1/Gyro x scalogram/kurtogram<br/>456 x 456"]
    D --> F["Stage 2: EfficientNetV2-S<br/>15-class activity classifier"]
    F --> G["Predicted activity"]
    G -. "routing: designed, not implemented" .-> H{"Select PatchCore detector"}
    E --> I["Stage 3: frozen WideResNet-50-2<br/>layer2 + layer3 patch features"]
    H -. routing .-> J
    I --> J["Nearest-neighbour distance to the<br/>selected activity memory bank"]
    J --> K["Anomaly score = max over 784 patches"]
    K --> L{"Score >= calibrated<br/>activity threshold?"}
    L -- yes --> M["Fall-like anomaly"]
    L -- no --> N["Normal for this activity"]
    A -. "Stage 4 branch: skips normalize()" .-> S1["Unit conversion<br/>counts to g and °/s"]
    S1 -.-> S2["Orientation filter<br/>vertical acceleration a_v(t)"]
    S2 -.-> S3["Impact = SVM peak<br/>onset by a fixed rule"]
    S3 -.-> S4["Integrate a_v from onset to impact<br/>v_impact; KE = ½ m v²"]
    S4 -.-> S5["severity_features.csv<br/>one row per fall trial"]
    M -. "deployment: run on flagged falls" .-> S1
    classDef planned stroke-dasharray: 5 5
    class S1,S2,S3,S4,S5 planned
```

### 5.1 How the stages relate

1. **Stage 1** is a shared front end for the image models. Both mosaics come from the *same* per-window CWT/STFT/kurtosis computation; they differ only in which representations fill the columns and in the final cell size.
2. **Stage 2** consumes `Mosaic_ADL_2x2` (scalogram + spectrogram), chosen for activity identification.
3. **Stage 3** consumes `Mosaic_PatchCore_2x2` (scalogram + kurtogram). The kurtogram is included to expose impulsive events such as impacts.
4. Stages 2 and 3 depend only on Stage 1 and were **trained and evaluated independently** of each other.
5. **Stage 4** (designed) does not use the images at all. It reads the same raw recordings as Stage 1 but **branches off before normalisation**, so absolute magnitude is kept and no image model needs retraining. For the research evaluation it runs on the true fall trials; in deployment it would run on falls flagged by Stage 3.

### 5.2 Intended end-to-end workflow (design only)

Steps 1 to 5 come from the commented example at the end of the PatchCore trainer cell; step 6 comes from the severity design ([Section 9](#9-stage-4-fall-severity-estimation)).

1. Generate both mosaics for a new 5-second window from the same raw sensor slice.
2. Run the classifier on `Mosaic_ADL_2x2` to obtain the predicted activity.
3. Map the activity to a PatchCore group (table below).
4. Load `memory_bank_{group}.pt` and score the window's `Mosaic_PatchCore_2x2` image.
5. Compare the score with that group's calibrated threshold from `patchcore_summary.csv`.
6. If a fall is flagged, compute the severity index from the raw (unnormalised) signal of the event and report v_impact (primary), KE, KE per kg and the comparators. How a flagged 5-s window is mapped to the raw signal segment that is scored is not yet specified.

| Classifier output class | PatchCore detector |
|---|---|
| `Walking_Slow`, `Walking_Fast` | Walking |
| `Jogging` | Jogging |
| `Sitting` | Sitting |
| `Collapse_Into_Chair` | Standing_GettingUp |
| `Stairs_Slow`, `Stairs_Fast`, `Lying_Slow_SitAgain`, `Lying_Fast_SitAgain`, `Back_Lateral_Change`, `Standing_KneeBend`, `Standing_NoKneeBend`, `Car_InOut`, `Stumble_Walking`, `Gentle_Jump` (10 classes) | **No detector; fallback policy undefined** |

The comment lists possible fallbacks (route to the nearest available group, or flag the window as an "unmonitored activity") but does not choose one. Before any end-to-end claim, the severity design requires the routing to be implemented, Stages 2 and 3 to be re-evaluated with subject-independent (LOSO) splits, and Sitting and Standing_GettingUp specificity to improve.

---

## 6. Stage 1: Sensor-to-Image Generation

**File:** `Dataset to image generation model/SisFall_RGB_Mosaic_images_Pipeline.py`

### 6.1 Processing pipeline

| Step | Implementation |
|---|---|
| Input parsing | `read_df` tries three delimiter configurations, strips trailing semicolons and drops all-empty columns; files with fewer than 9 columns are skipped |
| Channels | `Acc1` (cols 0-2) and `Gyro` (cols 3-5). `Acc2` (cols 6-8) is defined but not processed (`MOSAIC_ROW_DEVICES = ['Acc1', 'Gyro']`) |
| Sampling rate | `FS = 200.0` Hz |
| Normalisation | Each axis of the **full recording** is zero-meaned and peak-normalised to [-1, +1] **once**, not per window |
| Windowing | `SPLIT_WINDOW_S = 5.0` s, `SPLIT_OVERLAP = 0.5` (hop 2.5 s); **only full-length windows** are emitted |
| Context handling | `CONTEXT_S = 3.0`: each window is transformed with up to 3 s of extra signal on each side (limited by the recording edges) and then cropped to the window, removing CWT/STFT edge artefacts |
| Transforms | CWT, STFT and kurtosis map, computed once per device per window and reused by both mosaics |
| Rendering | Each single-axis map is drawn with matplotlib (8 x 4.5 in, 150 dpi, no axes), captured in memory, resized (LANCZOS) to 224 x 224 and converted to **grayscale** (ITU-R BT.601 luma) |
| Channel packing | The X, Y and Z axis maps of a device become the **R, G and B** channels of one 224 x 224 cell |
| Mosaic assembly | Cells are resized (LANCZOS) to the variant's cell size and pasted into a 2 x 2 grid with 8 px black gutters |
| Output | Only the two mosaic variants are saved (`SAVE_INDIVIDUAL_REPRESENTATIONS = False`) |

> [!NOTE]
> **About "RGB".** A cell is not a colour-mapped picture. The colour map is applied only to render each single-axis map, which is then reduced to grayscale; R, G and B carry the X, Y and Z axes. Colour maps matter only through their **luminance ordering**, which is why monotonic-luminance maps (`viridis`, `inferno`, `cividis`) were chosen.

### 6.2 Time-frequency representations

| Representation | Method | Parameters | Colour map | What it conveys |
|---|---|---|---|---|
| **Scalogram** | CWT magnitude (`pywt.cwt`) | Morlet (`morl`), scales 1 to 128, `sampling_period = 1/FS` | `viridis` | Multi-scale time-frequency energy; resolves both periodic gait cycles and short impacts. Small scales correspond to high frequencies |
| **Spectrogram** | STFT power in dB (`scipy.signal.spectrogram`) | Hann, `nperseg=256`, `noverlap=128`, `nfft=256`, `scaling='spectrum'`, `10·log10(S + 1e-12)`; displayed 0 to 100 Hz | `inferno` | Frequency content at a fixed resolution (256 samples = 1.28 s); shows cadence bands of rhythmic activities |
| **Kurtogram** | Sliding-window **excess kurtosis** (bias-corrected) of the CWT magnitude along time, per scale | Window 128 samples (0.64 s), step 64 (0.32 s); `scales[8:]` only (`KURT_MIN_SCALE_IDX = 8`) | `cividis` | **Impulsiveness**: near 0 for steady segments, strongly positive for sudden impacts, negative for very regular segments |

> [!NOTE]
> **Terminology.** The "kurtogram" here is a custom CWT-based sliding-kurtosis map. It is **not** the fast kurtogram of Antoni (2007), which is cited only as background.

**Why the eight highest-frequency scales are excluded from the kurtogram ("FIX A" in the code).** Scales 1 to 8 are noise-dominated and previously rendered as a flat bright band that consumed luminance range. Excluding them returns that range to the mid/low scales where fall-related impulsiveness appears. The scalogram and spectrogram keep their full ranges.

**Scale invariance.** Kurtosis is invariant to positive rescaling, so the kurtogram is unaffected by the per-recording peak normalisation. The same property is one reason the images cannot express how hard an impact was ([Section 9.2](#92-why-a-separate-raw-signal-branch)).

### 6.3 Global colour bounds

Intensities are mapped with **global** `(vmin, vmax)` bounds so brightness is comparable across all images. The bound scan uses **ADL files only** (never falls) and only `Acc1` and `Gyro`: per-file 1st/99th percentiles are aggregated with the 2nd/98th percentile across files, and the kurtogram range is made symmetric around zero. A genuine fall therefore saturates against a scale calibrated on normal activity, whereas per-image min/max scaling would hide how energetic an image is relative to normal activity.

With `USE_HARDCODED_BOUNDS = True` (the setting in the script) the scan is skipped and these values are used:

| Representation | vmin | vmax |
|---|---|---|
| Scalogram | 3.7879e-05 | 3.6433 |
| Spectrogram (dB) | -110.91 | -16.12 |
| Kurtogram | -7.1396 | +7.1396 |

Running the script with `--bounds-only` re-scans the ADL files and prints fresh bounds; they must be recomputed whenever the CWT scales, STFT settings, kurtogram scale range or device set change.

### 6.4 The two mosaic variants

```text
          Mosaic_ADL_2x2 (384 x 384)                 Mosaic_PatchCore_2x2 (456 x 456)
   ┌──────────────────┬──────────────────┐     ┌──────────────────┬──────────────────┐
   │ Acc1  scalogram  │ Acc1 spectrogram │     │ Acc1  scalogram  │ Acc1  kurtogram  │
   │    188 x 188     │    188 x 188     │     │    224 x 224     │    224 x 224     │
   ├──────────────────┼──────────────────┤     ├──────────────────┼──────────────────┤
   │ Gyro  scalogram  │ Gyro spectrogram │     │ Gyro  scalogram  │ Gyro  kurtogram  │
   └──────────────────┴──────────────────┘     └──────────────────┴──────────────────┘
       8 px black gutters; each cell: R = X axis, G = Y axis, B = Z axis
```

| Property | `Mosaic_ADL_2x2` | `Mosaic_PatchCore_2x2` |
|---|---|---|
| Rows | Acc1, Gyro | Acc1, Gyro |
| Columns | scalogram, spectrogram | scalogram, kurtogram |
| Cell size | **188 x 188** px | **224 x 224** px |
| Canvas | **384 x 384** px (2·188 + 8) | **456 x 456** px (2·224 + 8) |
| Purpose | Activity identification | Anomaly / fall detection |
| Consumer | EfficientNetV2-S (Stage 2) | PatchCore (Stage 3) |

Each representation is rendered and cached once at 224 x 224; each variant then performs only a cheap final resize. The ADL canvas is square, so resizing to a square network input does not distort the aspect ratio. Fall files are identified by a filename starting with `F`, ADLs by `D`.

### 6.5 Computational notes

- Per window: 2 devices x 3 axes x 3 representations = **18 matplotlib renders**; dropping `Acc2` saves nine per window.
- The kurtogram reuses the CWT magnitudes already computed for the scalogram.
- The stage is CPU-bound (matplotlib, PyWavelets, SciPy).

---

## 7. Stage 2: EfficientNetV2-S Activity Classification

**File:** `EfficientNetV2-S Model/sisfall-efficientnetv2-s-train2-advanced2.ipynb`

### 7.1 Task, data and labels

- **Task:** supervised 15-class activity classification of a 5-second window.
- **Input:** `Mosaic_ADL_2x2` images at 384 x 384, ImageNet mean/std normalisation.
- **Data in the recorded run:** 16,437 windows from 38 subjects.
- **Class merging:** the 19 D-codes become **15** classes through two merges, `D03+D04 -> Jogging` and `D07+D08+D09+D10 -> Sitting`, motivated by slow/fast variants the model confused. All other codes stay separate; `Standing_KneeBend` is deliberately kept as its own class so its confusion with Sitting stays visible.

| Class | Source codes | Images | Train | Val | Test |
|---|---|---|---|---|---|
| Walking_Slow | D01 | 1,476 | 1,033 | 221 | 222 |
| Walking_Fast | D02 | 1,508 | 1,055 | 226 | 227 |
| Jogging | D03 + D04 | 2,942 | 2,059 | 441 | 442 |
| Stairs_Slow | D05 | 1,685 | 1,179 | 252 | 254 |
| Stairs_Fast | D06 | 1,041 | 728 | 156 | 157 |
| Sitting | D07 to D10 | 2,250 | 1,575 | 337 | 338 |
| Collapse_Into_Chair | D11 | 569 | 398 | 85 | 86 |
| Lying_Slow_SitAgain | D12 | 570 | 399 | 85 | 86 |
| Lying_Fast_SitAgain | D13 | 360 | 251 | 54 | 55 |
| Back_Lateral_Change | D14 | 570 | 399 | 85 | 86 |
| Standing_KneeBend | D15 | 570 | 399 | 85 | 86 |
| Standing_NoKneeBend | D16 | 569 | 398 | 85 | 86 |
| Car_InOut | D17 | 1,607 | 1,124 | 241 | 242 |
| Stumble_Walking | D18 | 360 | 251 | 54 | 55 |
| Gentle_Jump | D19 | 360 | 251 | 54 | 55 |
| **Total** | | **16,437** | **11,499** | **2,461** | **2,477** |

Class sizes range from 360 to 2,942 windows (about 8 : 1).

### 7.2 Split methodology

`window_wise_split` shuffles **each class independently at the image level** (seed 42). Per class, `floor(70 %)` of windows go to training, `floor(15 %)` to validation and the remainder to test. **All 38 subjects contribute to all three partitions**, so this is not a subject-independent split ([Section 11](#11-validation-protocol-and-limitations)).

### 7.3 Model and training recipe

| Item | Setting |
|---|---|
| Architecture | `torchvision.models.efficientnet_v2_s`, weights `EfficientNet_V2_S_Weights.IMAGENET1K_V1` (unmodified Fused-MBConv / MBConv backbone) |
| Classifier head | `model.classifier[1]` replaced by `nn.Linear(in_features, 15)`; the preceding dropout layer is kept |
| Weight loading | 3-attempt retry loop that removes corrupted cache files; falls back to random initialisation with a warning if all attempts fail (the recorded run loaded the pretrained weights on the first attempt) |
| Loss | Custom **focal loss** (`gamma = 2.0`) on cross-entropy with **label smoothing 0.15** and softened class weights |
| Class weights | `(1/count)^0.5`, normalised to sum to the number of classes (`ALPHA = 0.5`) |
| Sampling | `WeightedRandomSampler`, per-sample weight `1/count` of its class, `replacement=True` |
| Optimiser | AdamW, `weight_decay = 2e-4` |
| Batch size / seed | 32 / 42 |
| Augmentation (train only) | `RandomResizedCrop(384, scale=(0.90, 1.0), ratio=(1.0, 1.0))` and `RandomErasing(p=0.2, scale=(0.02, 0.06), ratio=(0.5, 2.0))`. **No flips, rotations or colour jitter** |
| EMA | Decay 0.999 (`get_ema_avg_fn`, with a manual fallback for older PyTorch), updated after every optimiser step in stages B and C |
| SWA | `AveragedModel` + `SWALR` (`swa_lr = 1e-5`), SGD (lr 1e-5, momentum 0.9, weight decay 2e-4), 8 epochs, then `update_bn` |
| Early stopping | Patience 8 epochs per stage, reset whenever raw or EMA validation accuracy improves; **never triggered** in the recorded run |

**Progressive fine-tuning schedule (63 epochs in total)**

| Stage | Trainable parts | Learning rate(s) | Epochs | Scheduler |
|---|---|---|---|---|
| A: head only | Classifier | 1e-3 | 10 | None |
| B: last 3 | Last 3 child modules of `model.features` + classifier | features 1e-5, classifier 1e-4 | 30 | Cosine (T_max 30) |
| C: last 6 | Last 6 child modules of `model.features` + classifier | features 3e-6, classifier 3e-5 | 15 | Cosine (T_max 15) |
| D: SWA | Same as stage C (the optimiser receives all parameters, but the earlier blocks stay frozen) | SGD 1e-5 | 8 | SWALR |

**Checkpoint selection.** Raw, EMA and SWA checkpoints are saved and the one with the highest **validation** accuracy is used for testing. Recorded: raw 96.67 % (epoch 55), EMA 96.63 %, SWA 96.67 %. The raw checkpoint was selected (on a tie, the first candidate, raw, wins), so EMA and SWA gave no measurable gain in this run.

### 7.4 Training trajectory (recorded)

| Point | Validation accuracy | Validation macro-F1 |
|---|---|---|
| End of stage A (epoch 10) | 72.90 % | 0.6741 |
| First epoch of stage B (epoch 11) | 80.82 % | 0.7735 |
| End of stage C (epoch 55, selected checkpoint) | 96.67 % | 0.9564 |

The largest jump comes at the first unfreezing. At epoch 55, training accuracy was 98.66 % against 96.67 % validation.

### 7.5 Evaluation protocol

- **3-crop test-time augmentation (TTA):** the full image, a 95 % centre crop and a 90 % centre crop, each resized to 384 x 384; softmax probabilities are averaged before `argmax`.
- **Metrics:** classification report, raw and row-normalised confusion matrices, per-class TP/TN/FP/FN, precision, recall, specificity, F1, Top-2 and Top-3 accuracy.
- **Weak-group analysis:** a sub-confusion matrix and bar chart for eight sit/stand/lying/car classes (`Sitting`, `Collapse_Into_Chair`, both `Lying` classes, `Back_Lateral_Change`, both `Standing` classes, `Car_InOut`).
- **Grad-CAM:** written from scratch with forward/backward hooks on `features[-1][0]` (the final 1 x 1 convolution), run on four random weak-group test samples (without TTA) with the *true* class as target, to check that attention falls on signal content rather than gutters or borders.

### 7.6 Design rationale

| Technique | Why it is used here |
|---|---|
| ImageNet transfer learning | Small dataset relative to model size; pretrained edge and texture detectors transfer to time-frequency images |
| Progressive unfreezing with lower backbone learning rates | Adapts the new head first and protects pretrained features |
| AdamW weight decay | Counters the train/validation gap |
| Focal loss + label smoothing | Concentrates learning on ambiguous sit/stand/lying classes and reduces over-confidence between near-identical classes |
| Softened class weights + weighted sampler | Two complementary corrections for the 8 : 1 class imbalance |
| Restricted augmentation | Flips, rotations or colour jitter would create physically impossible signals or break the intensity encoding |
| EMA / SWA | Candidate smoother weights, compared with raw weights on validation |
| 3-crop TTA | Small robustness gain at inference (not ablated) |
| Grad-CAM | Qualitative check of where the model looks |

---

## 8. Stage 3: Activity-Specific PatchCore Anomaly Detection

**File:** `PatchCore model/sisfall-patchcore-train5.ipynb` (six code cells, run in order)

| Cell | Role |
|---|---|
| 0 | Discovers the dataset folders |
| 1 | **Dataset organiser:** builds `PatchCore_Ready/` per activity group (copies files; the source mosaics are untouched) |
| 2 | **Anomaly window refiner:** labels fall windows as anomaly / pre-fall context / excluded (moves files; must run exactly once) |
| 3 | **PatchCore trainer and evaluator:** memory banks, threshold calibration, metrics |
| 4 | **Heatmap visualisation:** overview grids (8 normal + 8 fall samples) and a 15-image-per-detector individual test suite |
| 5 | **Manual verification:** visual spot-checks of the window-selection heuristic (8 trials per detector) |

### 8.1 Why PatchCore, and why activity-specific

- **One-class suitability.** Labelled falls are scarce, simulated and risky to collect from the people who most need protection. PatchCore needs **no gradient training, loss function or anomalous training examples**: its memory bank is built from normal ADL windows only.
- **Localisation.** Per-patch distances give an anomaly heatmap, an interpretability a single scalar classifier lacks.
- **Activity-specific detectors.** Jogging-level motion would look abnormal for sitting. A single global bank must cover every normal pattern and becomes permissive; per-activity banks model a narrower "normal" and allow a per-activity threshold.

### 8.2 The four detectors and their data

| Detector | Normal (ADL) source folders | Fall codes treated as anomalies |
|---|---|---|
| **Walking** | `Walking_Slow`, `Walking_Fast` (D01, D02) | F01, F02, F03, F04, F06, F07 |
| **Jogging** | `Jogging_Slow`, `Jogging_Fast` (D03, D04) | F05 |
| **Sitting** | `Sit_HalfHeight_Slow/Fast`, `Sit_LowHeight_Slow/Fast` (D07 to D10) | F10 to F15 |
| **Standing_GettingUp** | `Collapse_Into_Chair` (D11 only) | F08, F09 |

The Standing_GettingUp detector's *normal* data comes **only from D11**, the closest available ADL to a get-up motion; D15 and D16 are not used.

**Dataset sizes (recorded run)**

| Detector | train/good | test/good | Fall windows before refinement (trials) | Kept anomaly | Pre-fall context | Excluded |
|---|---|---|---|---|---|---|
| Walking | 2,387 | 597 | 3,529 (719) | 1,438 (40.7 %) | 650 (18.4 %) | 1,441 (40.8 %) |
| Jogging | 2,354 | 588 | 596 (120) | 240 (40.3 %) | 26 (4.4 %) | 330 (55.4 %) |
| Sitting | 1,800 | 450 | 3,555 (719) | 1,438 (40.5 %) | 119 (3.3 %) | 1,998 (56.2 %) |
| Standing_GettingUp | 455 | 114 | 1,188 (240) | 480 (40.4 %) | 50 (4.2 %) | 658 (55.4 %) |

The four groups together hold 1,798 fall trials (719 + 120 + 719 + 240), the total number of falls reported in the SisFall paper.

**Normal training windows per sub-activity:** Walking_Fast 1,204 / Walking_Slow 1,183; Jogging_Fast 1,141 / Jogging_Slow 1,213; Sit_HalfHeight_Fast 462 / Sit_HalfHeight_Slow 456 / Sit_LowHeight_Fast 441 / Sit_LowHeight_Slow 441; Collapse_Into_Chair 455.

Normal windows are split **80 % train / 20 % test** (`TRAIN_GOOD_FRACTION = 0.80`) at the image level (`window_wise_good_split`, seed 42). All 38 subjects appear in both `train/good` and `test/good` for Walking, Jogging and Sitting; for Standing_GettingUp, 38 appear in `train/good` and 34 in `test/good`. All fall windows go to `test/anomaly`, since no fall data is used to build memory banks.

### 8.3 Fall-window refinement (heuristic)

A 15-second fall trial yields about five overlapping windows, but only one or two contain the impact. Labelling all of them as anomalies would mark calm pre- and post-fall windows as falls and drag the threshold down. For each trial, the refiner:

1. Scores each window by the **standard deviation of pixel values in the kurtogram column** of the mosaic (x = 232 to 456, both rows), as a proxy for impulsiveness.
2. Keeps the **two highest-scoring windows** (`TOP_K_WINDOWS_PER_TRIAL = 2`) as `test/anomaly`.
3. Orders the windows in time. The window immediately before the earliest kept window is an ambiguous buffer (`PREFALL_BUFFER_WINDOWS = 1`); windows **at least two positions** before it go to `test/prefall_context` and are treated as normal.
4. Moves the buffer and all other remaining windows (between or after the kept windows) to `test/anomaly_excluded_ambiguous_postfall`, where they are not used.

> [!WARNING]
> This is an **unsupervised image-intensity heuristic, not ground-truth impact annotation**. Because the detector later scores images that contain the same kurtogram, held-out recall is partly built into the labelling ([Section 11.2](#112-sources-of-potential-leakage)).

### 8.4 PatchCore workflow

```mermaid
flowchart LR
    A["train/good windows<br/>per sub-activity"] --> B["Resize 456 to 224<br/>ImageNet normalisation"]
    B --> C["Frozen WideResNet-50-2<br/>layer2 + layer3 features"]
    C --> D["3x3 average pooling<br/>upsample layer3, concatenate<br/>784 patches x 1536 dims"]
    D --> E["Random pre-subsample<br/>to 40,000 patches"]
    E --> F["Greedy coreset<br/>2% = 800 points"]
    F --> G["Concatenate sub-activity<br/>mini-banks = memory bank"]
    H["Test window"] --> I["Same feature extraction"]
    I --> J["L2 distance of each patch<br/>to nearest bank entry"]
    G --> J
    J --> K["Anomaly score = max patch distance"]
    K --> L{"Score >= threshold?"}
    L -- yes --> M["Anomalous / fall-like"]
    L -- no --> N["Normal"]
```

1. **Preprocessing.** Each 456 x 456 mosaic is resized to 224 x 224 (`PATCHCORE_IMG_SIZE`) and ImageNet-normalised, which halves the spatial detail.
2. **Frozen backbone.** `wide_resnet50_2` with `IMAGENET1K_V1` weights in eval mode; all parameters `requires_grad = False`. Forward hooks capture `layer2` (512 channels, 28 x 28) and `layer3` (1,024 channels, 14 x 14).
3. **Patch embeddings.** Each map is smoothed with a 3 x 3 average pool (stride 1, padding 1); `layer3` is bilinearly upsampled to 28 x 28; concatenation gives **1,536-dimensional** vectors, **784 per image**.
4. **Pre-subsampling.** Each sub-activity yields between 345,744 and 950,992 raw patches; they are uniformly subsampled without replacement to `RAW_PATCH_SUBSAMPLE_CAP = 40,000`. The code comment records the reason: an earlier setting (150,000 patches, 15,000-point target) was benchmarked at about 2.6 s per greedy iteration on CPU, extrapolated to about 11 hours per activity.
5. **Greedy coreset (farthest-point / k-center).** Starting from the first patch, the algorithm repeatedly adds the patch farthest from the selected set, maintaining running minimum distances with `torch.cdist`. Target = `min(2 % of patches, 2,000)`; after pre-subsampling this is **800 points per sub-activity**, so the 2,000 cap is never reached. The result is a true subset of real patches.
6. **Sub-activity balancing.** One 800-point mini-bank is built per original sub-activity and the banks are concatenated, so each sub-activity is represented equally. This was added to address low specificity; for a single-source group it changes nothing.

| Detector | Sub-activity banks | Final memory-bank size |
|---|---|---|
| Walking | 2 x 800 | 1,600 |
| Jogging | 2 x 800 | 1,600 |
| Sitting | 4 x 800 | 3,200 |
| Standing_GettingUp | 1 x 800 | 800 |

7. **Scoring.** For each test image, every patch's L2 distance to its **nearest** bank entry is computed; the **maximum** over the 784 patches is the image score. This is sensitive to brief, localised events, but a single unusual patch can also trigger a false alarm.
8. **Heatmaps.** The 28 x 28 nearest-neighbour distance map is bilinearly upsampled to 224 x 224 and overlaid with the `jet` colour map (alpha 0.45); the hottest pixel is circled in white and labelled with its mosaic quadrant.

**Differences from the original PatchCore paper.** This is a simplified variant: it omits the paper's random-projection acceleration of the coreset search and its re-weighting of the image-level score, and it adds the 40,000-patch pre-subsampling for tractability.

### 8.5 Threshold calibration and evaluation split

For each detector, `test/good` and `test/anomaly` are **each shuffled and split in half** (`CALIBRATION_FRACTION = 0.5`, seed 42; the calibration half gets `floor(n/2)` and the held-out half the rest):

- **Calibration half:** used only to choose the threshold, set to the **minimum anomaly score among calibration fall windows**. Calibration recall is therefore 100 % by construction.
- **Final held-out half:** used to report recall, specificity and FPR; the threshold never sees it.

| Metric | Definition in the code |
|---|---|
| Recall | Share of held-out fall windows with score ≥ threshold |
| Specificity / FPR | Share of held-out normal windows below / at or above the threshold |
| Trial-level recall | Share of fall trials whose highest held-out window score is ≥ threshold |
| Pre-fall-context specificity | Share of all `prefall_context` windows below the threshold (reported separately) |
| ROC-AUC | Computed on the **pooled** calibration + held-out scores |
| Normalised threshold | Min-max position of the threshold within the calibration score range; for display only (decisions use the raw threshold) |

The design avoids choosing the threshold as the lowest score among *all* test falls, which would guarantee 100 % recall on the reported data. Note, however, that **fall windows are still used to set the threshold**, so the method is one-class only for memory-bank construction, and a minimum-based threshold is set by the single weakest calibration fall.

### 8.6 Heatmap interpretation by quadrant

After resizing to 224 x 224, the quadrant boundary is at pixel 114 in both directions.

| | Left column (scalogram) | Right column (kurtogram) |
|---|---|---|
| **Top row** | `Acc1-Scalogram` | `Acc1-Kurtogram` |
| **Bottom row** | `Gyro-Scalogram` | `Gyro-Kurtogram` |

A correctly flagged fall whose peak lies in a kurtogram quadrant is consistent with the impact signature the kurtogram was designed to expose; a scalogram peak means other content drove the score. All heatmaps for a detector use one **fixed colour scale** (that detector's calibration score range), because per-image auto-scaling makes even calm windows look "hot". Heatmaps are qualitative only, and PatchCore scores are **not** used as a severity measure ([Section 9.6](#96-approaches-considered-and-not-used)).

### 8.7 Design rationale

| Technique | Why it is used here |
|---|---|
| Frozen pretrained extractor | No anomalous training data or training of any kind needed |
| `layer2` + `layer3` features | Combines finer local detail with more semantic structure |
| 3 x 3 local average pooling | Adds neighbourhood context to each patch |
| Greedy coreset | Covers the diversity of normal patches at tractable memory and search cost |
| Per-sub-activity banks | Guarantees balanced representation of every normal sub-type |
| Max nearest-neighbour score | Sensitive to localised anomalies such as an impact region |
| Separate calibration half | Avoids tuning the threshold on the reported data |
| Fall-window refinement | Keeps calm pre- and post-fall windows out of the anomaly labels |

---

## 9. Stage 4: Fall Severity Estimation

> [!IMPORTANT]
> **Status: designed, not yet implemented.** This stage is specified in the design note *Fall Severity Estimation: What, Why and How in the SisFall Pipeline* (30 Nov 2026). No severity code exists yet (the planned script is `severity_index.py`), no severity output has been produced, and there are **no severity results**. Stages 1 to 3 are not changed by this design.

**In one sentence:** for each fall, compute how fast the waist sensor was moving downwards just before impact (the **vertical impact velocity**, in m/s) directly from the raw, unnormalised sensor signals, and report it as a continuous kinematic impact index, with **vertical kinetic energy** as a secondary measure.

### 9.1 What the severity stage produces

| Measure | Definition | Unit | Role |
|---|---|---|---|
| Vertical impact velocity (v_impact) | Downward speed of the waist sensor just before impact, from orientation-corrected vertical acceleration integrated over the descent | m/s | **Primary index** |
| Vertical kinetic energy (KE) | ½ · m · v_impact², with m = the subject's body mass from the SisFall readme | J | Secondary index |
| KE per kg | ½ · v_impact² | J/kg | Mass-free variant |
| Peak SVM | Largest acceleration magnitude, SVM = √(a_x² + a_y² + a_z²), around impact | g | Comparator |
| Peak jerk | Largest rate of change of SVM around impact | g/s | Comparator |
| Peak angular velocity | Largest gyroscope magnitude around impact | °/s | Comparator |

- **One row per fall trial**, computed on the whole 15-s trial (SisFall has 1,798 fall trials).
- **A continuous score.** If Low / Medium / High bands are needed for display, they are tertiles of the index and are labelled as tertiles, not as clinical categories.
- **What is claimed:** a kinematic impact index for simulated falls, **not injury severity**. SisFall falls were simulated using safety landing mats.
- **Fall codes are validation groups, never labels:** standing-height falls (F01 to F07), sit-down and get-up falls (F08 to F12), and seated falls (F13 to F15) (see the table in [Section 3.3](#33-activity-labels)).

### 9.2 Why a separate raw-signal branch

1. **The images cannot carry absolute magnitude.** In Stage 1, `normalize()` zero-means each axis of each recording and divides it by its own peak, so every recording's peak becomes ±1, and the kurtogram is scale-invariant by design. PatchCore scores therefore measure how unusual a window looks, not how hard the impact was.
2. **The detectors are uneven and not yet connected.** Sitting and Standing_GettingUp specificity is 3.56 % and 14.04 %, and the classifier-to-PatchCore routing exists only as a commented example. A raw-signal index needs neither.
3. **There is no ground truth.** SisFall has no severity or injury labels, and its falls were simulated using safety landing mats. A measured, falsifiable index can be defended; a fitted model would have nothing to fit.
4. **Prior SisFall severity work uses scenario labels.** Syed et al. (2022) labelled a fall "soft" when some support was used to soften the impact and "hard" when the subject fell directly (following Gibson et al.), with no physical measurement of the impact. A measured index is the novelty here, and it can test such labels.
5. **Impact velocity is an established biomechanical severity measure.** Sandler & Robinovitch (2001) used the downward velocity of the pelvis and the vertical kinetic energy at impact as measures of impact severity, in inverted-pendulum models of a backward fall, and note evidence that the body's impact velocity and configuration are the most important determinants of hip-fracture risk during a fall. Landing mats change how the body decelerates after contact, not the velocity reached before contact.

### 9.3 Where it plugs into the pipeline

| Aspect | Design |
|---|---|
| Input | The same raw `.txt` fall trials as Stage 1, read with `read_df()` and the `DEVICES` map (Acc1 = columns 0-2, Gyro = columns 3-5); `Acc2` is not used |
| Branch point | **Before `normalize()`**: the severity branch never sees normalised signals or images |
| Effect on Stages 1 to 3 | None: no image is generated and no image model is retrained |
| Unit of analysis | The whole 15-s fall trial, not 5-s windows |
| Research evaluation | On the true fall trials (oracle detection), so the weak detectors cannot distort the index |
| Deployment | Runs after a fall is flagged (step 6 of [Section 5.2](#52-intended-end-to-end-workflow-design-only)). An end-to-end claim first needs the routing, subject-independent (LOSO) evaluation of Stages 2 and 3, and better Sitting and Standing_GettingUp specificity. How a flagged 5-s window is mapped to the raw signal segment that is scored is not yet specified |

### 9.4 Algorithm (planned `severity_index.py`)

1. **Read the raw signals** with `read_df()` and the `DEVICES` map. Do **not** call `normalize()`.
2. **Convert counts to physical units** with *value x 2 · range / 2^bits*, the conversion documented with SisFall:
   - ADXL345 (Acc1): ±16 g, 13 bits, so 2 · 16 / 2¹³ ≈ 0.0039 g (about 3.9 mg) per count.
   - ITG3200 (Gyro): ±2000 °/s, 16 bits, so 2 · 2000 / 2¹⁶ ≈ 0.061 °/s per count.
3. **Estimate orientation** with a complementary or Madgwick filter that fuses Acc1 and Gyro. Initialise the gravity direction from the seconds before the fall, and rely mainly on the gyroscope during the fall.
4. **Get vertical acceleration.** Rotate the acceleration into the earth frame and subtract 1 g, giving a_v(t) in m/s² (upward positive).
5. **Find the impact** t_impact as the time of maximum SVM in the trial. In KFall, the impact moments were labelled by hand from synchronised video and sensor data, where the impact coincides with an obvious acceleration peak, so KFall's labels can be used to check this rule.
6. **Find the onset** t_onset of the descent with a fixed rule, for example a fixed window before impact, trimmed to the last zero crossing of the vertical velocity integrated inside it. Check the rule against KFall's labelled onsets.
7. **Integrate** a_v from onset to impact. v_impact is the largest downward speed reached before the impact peak; then compute KE and KE per kg.
8. **Compute the comparators** (peak SVM, peak jerk, peak angular velocity) in a window around impact: ±0.5 s initially, varied in the robustness check.
9. **Write one output row per trial:** subject, fall code, repetition, onset and impact times, v_impact, KE, KE per kg, the three comparators and a quality flag.

```math
v_{\text{impact}} = \left|\, \min_{t \le t_{\text{impact}}} \int_{t_{\text{onset}}}^{t} a_v(\tau)\, d\tau \,\right|, \qquad KE = \tfrac{1}{2}\, m\, v_{\text{impact}}^{2}, \qquad \frac{KE}{m} = \tfrac{1}{2}\, v_{\text{impact}}^{2}
```

With upward taken as positive, the integral is the vertical velocity, and its minimum before t_impact is the fastest downward velocity reached during the descent. Taking that extreme, rather than the velocity at the acceleration peak itself, captures the peak downward velocity even if the mat has already begun to slow the body by the time the acceleration peaks.

**Planned files:** `severity_index.py` (the script), `subjects.csv` (per-subject body mass copied from the SisFall readme) and `severity_features.csv` (the output).

### 9.5 Validation plan

SisFall has no severity labels, so there is **no accuracy figure to report**. The index is accepted only if it passes construct-validity tests. Tests 1 to 4 decide whether it works; tests 5 to 7 decide which measure leads and what else it can do.

| Test | What is done | Pass criterion |
|---|---|---|
| 1. Known groups | Pre-register the order standing-height (F01 to F07) > sit-down / get-up (F08 to F12) > seated (F13 to F15); fit a linear mixed model with subject as a random effect | Group means follow the predicted order, reported with effect sizes and 95 % confidence intervals |
| 2. Reliability | Intraclass correlation (ICC) across each subject's five repetitions of the same fall type | ICC with 95 % CI, compared across the candidate measures |
| 3. Robustness | Vary the onset rule, impact window, filter gain and jerk cut-off | Group order and ICC stay stable |
| 4. External replication | Recompute on KFall (Yu et al. 2021): 32 participants, one sensor on the low back at 100 Hz, the same 15 fall types as SisFall, and fall onset and impact frames labelled with the help of synchronised 90-fps video | Same group order; onset error against KFall's labels reported |
| 5. Plausibility | Compare standing-height v_impact with van den Kroonenberg et al. (1996): six young healthy athletes falling sideways onto a thick foam mattress, filmed at 60 frames/s, had a mean vertical hip impact velocity of 2.75 m/s (SD 0.42) | Same order of magnitude |
| 6. Choice of primary measure | Run v_impact, KE, peak SVM, peak jerk and peak angular velocity through tests 1 to 4 | Keep the measure with the clearest group separation and highest ICC; report all |
| 7. Optional velocity gate | Use v_impact as a second check on Sitting and Standing_GettingUp alarms. In Bourke et al. (2008), thresholding trunk vertical velocity (from optical motion capture) at −1.3 m/s separated simulated falls from ADLs in five young healthy subjects, and an inertial sensor reproduced the velocity profiles closely | Specificity gain at fixed recall; check fast sitting (D10) and quick lying (D13) |

**Porting to KFall (test 4).** KFall files already give acceleration in g, angular velocity in °/s and Euler angles, at 100 Hz from a low-back sensor, so the unit-conversion step and the sampling rate change. KFall falls were also performed on a mattress (15 cm thick).

**Caution on the velocity gate (test 7).** The KFall paper notes that, on a larger dataset of 25 subjects, a vertical-velocity threshold of this kind reached only 80 % sensitivity, so the gate must be tested, not assumed.

### 9.6 Approaches considered and not used

| Candidate | Why it is not used |
|---|---|
| PatchCore heatmap scores (top-k patch score, anomalous area, excess score) | Distances on peak-normalised images measure atypicality, not impact magnitude; and only the Walking and Jogging detectors are reliable |
| An extra threshold T_high above the PatchCore threshold | Same score problem; for Sitting and Standing_GettingUp, normal and fall scores already overlap (ROC-AUC 0.81 and 0.76) |
| Weighted or fuzzy fusion into Low / Medium / High | No labels exist to set weights, membership functions or cut-offs, and fusion would import the weak detectors. If fusion is required, the PatchCore score is reported beside the index, not inside it |
| A learned severity head trained on proxy labels | Circular: the network would relearn a formula that can be computed directly, from images that have lost amplitude |
| Post-fall inactivity | 15-s trials cannot show a long lie |
| Fall codes as severity labels | Scenario labels, not measured severity; prior SisFall work already did this |

### 9.7 Limitations of the severity index

- **Simulated, cushioned falls.** Volunteers fell onto safety landing mats, and only one elderly participant (`SE06`, a judo expert who always tried to cushion the falls) performed falls. The dataset authors also note that young volunteers tend to simulate falls faster, without trying to avoid the impact. Real-world falls by older adults may differ.
- **No ground truth.** Validity rests on known-groups, reliability and replication tests, not on accuracy against labels.
- **Integration error.** Drift and orientation error grow with the integration window, so it is kept short (onset to impact) and its sensitivity is reported.
- **Onset error.** A wrongly placed onset changes v_impact; the rule is checked against KFall's labelled onsets.
- **Point-mass energy.** KE uses whole-body mass, which overstates the mass that actually strikes the ground, so velocity stays the primary measure.
- **Model-based index.** The velocity and energy measures come from a simulation study of falls (Sandler & Robinovitch 2001); their link to injury is an assumption that this pipeline does not test.
- **Detector dependence.** In deployment, severity would be computed on detector outputs. Today only the Walking and Jogging detectors are reliable, so it would inherit the other detectors' false alarms.

### 9.8 Work plan (all tasks open)

| # | Task | Output |
|---|---|---|
| 1 | Write `severity_index.py` (raw read, unit conversion, orientation filter, onset and impact, v_impact, KE, comparators) | `severity_features.csv` |
| 2 | Copy per-subject body mass from the SisFall readme | `subjects.csv` |
| 3 | Check the signals by eye: velocity traces with onset and impact marked, a few trials per fall group | QA figure |
| 4 | Fit the known-groups mixed model | Results table and v_impact-by-fall-group figure |
| 5 | Compute ICCs across the five repetitions | Reliability table |
| 6 | Run the robustness sweep (onset rule, windows, filter settings) | Sensitivity table |
| 7 | Port the script to KFall (100 Hz, low-back sensor), check the onset rule and replicate the group order | Replication table |
| 8 | Optional: test the velocity gate on Sitting and Standing_GettingUp alarms | Specificity table |
| 9 | Re-run Stages 2 and 3 with LOSO splits | Updated detection results |
| 10 | Write the severity section of the paper (method, validation, limitations) | Paper section |

---

## 10. Experimental Results

All figures are copied from recorded notebook outputs (single run, seed 42, Kaggle CUDA GPU). **They come from window-wise splits ([Section 11](#11-validation-protocol-and-limitations)) and are in-distribution results.** Stage 4 has no results yet ([Section 10.4](#104-stage-4-fall-severity)).

### 10.1 EfficientNetV2-S (test set, 3-crop TTA, 2,477 windows)

| Metric | Value |
|---|---|
| Test accuracy | **96.65 %** |
| Macro-F1 | **0.9562** |
| Macro precision / macro recall | 0.9456 / 0.9684 |
| Weighted-F1 | **0.9666** |
| Top-2 accuracy | **99.64 %** |
| Top-3 accuracy | **99.92 %** |

The notebook's final summary line prints "Macro-F1: 0.9564"; that value is the validation macro-F1 at the last epoch. The test macro-F1 from the classification report is **0.9562**.

**Per-class results**

| Class | Precision | Recall | Specificity | F1 | Support |
|---|---|---|---|---|---|
| Walking_Slow | 0.9911 | 1.0000 | 0.9991 | 0.9955 | 222 |
| Walking_Fast | 1.0000 | 0.9956 | 1.0000 | 0.9978 | 227 |
| Jogging | 1.0000 | 0.9910 | 1.0000 | 0.9955 | 442 |
| Stairs_Slow | 0.9881 | 0.9803 | 0.9987 | 0.9842 | 254 |
| Stairs_Fast | 0.9745 | 0.9745 | 0.9983 | 0.9745 | 157 |
| Sitting | 0.9675 | **0.8817** | 0.9953 | 0.9226 | 338 |
| Collapse_Into_Chair | 0.8750 | 0.9767 | 0.9950 | 0.9231 | 86 |
| Lying_Slow_SitAgain | 0.9529 | 0.9419 | 0.9983 | 0.9474 | 86 |
| Lying_Fast_SitAgain | 0.9138 | 0.9636 | 0.9979 | 0.9381 | 55 |
| Back_Lateral_Change | 0.9348 | 1.0000 | 0.9975 | 0.9663 | 86 |
| Standing_KneeBend | **0.8387** | 0.9070 | 0.9937 | **0.8715** | 86 |
| Standing_NoKneeBend | 0.8646 | 0.9651 | 0.9946 | 0.9121 | 86 |
| Car_InOut | 0.9873 | 0.9669 | 0.9987 | 0.9770 | 242 |
| Stumble_Walking | 0.9649 | 1.0000 | 0.9992 | 0.9821 | 55 |
| Gentle_Jump | 0.9310 | 0.9818 | 0.9983 | 0.9558 | 55 |

**Weak-group confusion (rows = true class, columns = predicted class)**

| True \ Predicted | Sitting | Collapse | Lying_Slow | Lying_Fast | Back_Lat | KneeBend | NoKneeBend | Car |
|---|---|---|---|---|---|---|---|---|
| Sitting | **298** | 10 | 1 | 0 | 2 | 14 | 10 | 0 |
| Collapse_Into_Chair | 2 | **84** | 0 | 0 | 0 | 0 | 0 | 0 |
| Lying_Slow_SitAgain | 0 | 0 | **81** | 4 | 1 | 0 | 0 | 0 |
| Lying_Fast_SitAgain | 0 | 0 | 2 | **53** | 0 | 0 | 0 | 0 |
| Back_Lateral_Change | 0 | 0 | 0 | 0 | **86** | 0 | 0 | 0 |
| Standing_KneeBend | 5 | 0 | 0 | 0 | 0 | **78** | 3 | 0 |
| Standing_NoKneeBend | 3 | 0 | 0 | 0 | 0 | 0 | **83** | 0 |
| Car_InOut | 0 | 0 | 1 | 1 | 3 | 1 | 0 | **234** |

**Interpretation**

- **Locomotion is classified almost perfectly** (Walking, Jogging, Stairs: F1 ≥ 0.9745). Perfect recall was reached by `Walking_Slow`, `Back_Lateral_Change` and `Stumble_Walking`.
- **Errors concentrate in the sit/stand group.** Of the 83 test errors, 40 are `Sitting` windows, mostly predicted as `Standing_KneeBend` (14), `Collapse_Into_Chair` (10) or `Standing_NoKneeBend` (10); this explains the lower precision of those three classes. `Standing_KneeBend` is the weakest class overall (F1 0.8715).
- **Errors are near misses.** The gap between Top-1 (96.65 %) and Top-2 (99.64 %) shows most mistakes are between kinematically similar neighbours rather than unrelated classes.
- **No ablations were run**, so the contribution of individual techniques (focal loss, sampler, TTA, merges) is not measured.

### 10.2 PatchCore (final held-out half)

| Detector | Recall | Specificity | FPR | Trial-level recall | ROC-AUC | Pre-fall-context specificity |
|---|---|---|---|---|---|---|
| Walking | 99.86 % | 91.97 % | 8.03 % | 99.81 % (538/539) | 0.9996 | 12.00 % (n = 650) |
| Jogging | 100.00 % | 90.14 % | 9.86 % | 100.00 % (89/89) | 0.9992 | 19.23 % (n = 26) |
| Sitting | 99.86 % | **3.56 %** | **96.44 %** | 100.00 % (547/547) | 0.8072 | 5.88 % (n = 119) |
| Standing_GettingUp | 100.00 % | **14.04 %** | **85.96 %** | 100.00 % (176/176) | 0.7568 | 22.00 % (n = 50) |

**Operating points and sample sizes**

| Detector | Held-out normal / fall windows | Threshold (raw) | Calibration score range | Normalised threshold | Memory bank |
|---|---|---|---|---|---|
| Walking | 299 / 719 | 2.3569 | 2.090 to 3.461 | 0.195 | 1,600 |
| Jogging | 294 / 120 | 2.3101 | 2.052 to 3.404 | 0.191 | 1,600 |
| Sitting | 225 / 719 | 2.3123 | 2.281 to 2.845 | 0.056 | 3,200 |
| Standing_GettingUp | 57 / 240 | 2.4507 | 2.380 to 3.064 | 0.103 | 800 |

The narrow calibration range and very low normalised threshold for Sitting show that its normal and fall scores are packed together near the bottom of the range.

**Individual 15-image test suite (cell 4; 5 random images per category, correct / 5)**

| Detector | Normal (`good`) | Pre-fall context | Fall (`anomaly`) | Fall peak quadrants (scalogram / kurtogram) |
|---|---|---|---|---|
| Walking | 5 / 5 | 1 / 5 | 5 / 5 | 4 / 1 |
| Jogging | 5 / 5 | 1 / 5 | 5 / 5 | 4 / 1 |
| Sitting | 0 / 5 | 1 / 5 | 5 / 5 | 0 / 5 |
| Standing_GettingUp | 1 / 5 | 0 / 5 | 5 / 5 | 2 / 3 |

This small suite is illustrative only, but it mirrors the aggregate pattern: falls are always caught, normal windows are cleared only for Walking and Jogging, and pre-fall windows are usually flagged. Across all 20 fall images, peaks were split evenly (10 scalogram, 10 kurtogram), so the detectors do not key exclusively on the kurtogram. For Sitting, all five falsely flagged *normal* windows also peaked in a kurtogram quadrant.

**Discussion**

- **Strong detectors: Walking and Jogging.** Near-complete recall with roughly 90 to 92 % specificity and ROC-AUC above 0.999. The Jogging fall set (120 held-out windows, 89 trials) is modest.
- **Weak detectors: Sitting and Standing_GettingUp.** They flag 96.44 % and 85.96 % of normal windows. ROC-AUC values of 0.81 and 0.76 show heavily overlapping score distributions, so no threshold could separate them well. Two targeted fixes documented in the notebook (window-label refinement, then per-sub-activity balanced banks) did not resolve this.
- **Possible reasons (untested).** Normal sit-down and get-up motions may resemble sit-related and get-up falls in this representation; the Standing_GettingUp bank comes from one ADL (455 windows); the minimum-based threshold sits just above the weakest calibration fall; heuristic labels add noise.
- **Why false positives matter.** A detector that alarms on nearly every normal sitting window causes alarm fatigue and is unusable regardless of recall. **High recall is trivially obtainable with a low threshold; the meaningful quantity is recall at an acceptable false-alarm rate.** The optional velocity gate in Stage 4 (test 7 in [Section 9.5](#95-validation-plan)) is one planned way to test whether impact velocity can reduce these false alarms.
- **Pre-fall-context specificity is low for all detectors (5.88 to 22.00 %).** Windows from the start of fall trials, labelled normal by the refiner, are mostly flagged. Possible causes include genuine pre-fall instability, differences between fall-trial and ADL-trial execution, or heuristic labelling noise; the code does not determine which.
- **Recall is likely optimistic**, because anomaly windows are selected by kurtogram intensity and the detector scores images that contain the kurtogram.

### 10.3 Comparative summary

| Feature | Stage 1: Image generation | Stage 2: EfficientNetV2-S | Stage 3: PatchCore | Stage 4: Severity index |
|---|---|---|---|---|
| Status | Implemented | Implemented | Implemented | **Designed only** |
| Purpose | Signal-to-image conversion | Activity classification | Anomaly detection | Kinematic impact severity of a fall |
| Learning approach | None (deterministic transforms) | Supervised transfer learning | Normal-only, memory-based | None (physics-based computation) |
| Backbone | n/a | EfficientNetV2-S (fine-tuned) | WideResNet-50-2 (frozen) | n/a |
| Input | Raw 200 Hz Acc1 + Gyro (normalised per recording) | `Mosaic_ADL_2x2` (384 x 384) | `Mosaic_PatchCore_2x2` (456 x 456, resized to 224 x 224) | Raw, unnormalised Acc1 + Gyro of a whole fall trial |
| Output | Two mosaic datasets | One of 15 classes | Anomaly score, decision, heatmap | v_impact (primary), KE, KE per kg, comparators, quality flag |
| Training data | n/a | 11,499 labelled ADL windows | 455 to 2,387 normal windows per detector | n/a (per-subject body mass only) |
| Evaluation | Visual QA checklist in the script (no metric) | Accuracy, F1, Top-k, per-class metrics | Recall, specificity, FPR, trial-level recall, ROC-AUC | Construct validity: known groups, ICC, robustness, KFall replication, plausibility |

The stages are complementary: EfficientNetV2-S supplies context but cannot judge abnormality; PatchCore judges abnormality but only against one activity's stored normal, and cannot say how hard an impact was; the severity index measures impact magnitude but does not detect falls on its own.

### 10.4 Stage 4: fall severity

No results exist yet: `severity_index.py` has not been written and no `severity_features.csv` has been produced. When implemented, the results to report are those of the validation plan in [Section 9.5](#95-validation-plan) (group means with effect sizes and 95 % confidence intervals, ICCs, robustness and KFall replication tables, and the plausibility comparison), not an accuracy figure.

---

## 11. Validation Protocol and Limitations

### 11.1 Splits actually used

| Model | Split | Granularity | Subjects in each partition |
|---|---|---|---|
| EfficientNetV2-S | 70 / 15 / 15, stratified per class (`window_wise_split`, seed 42) | Individual window | **All 38 in all three** |
| PatchCore normal windows | 80 / 20 `train/good` vs `test/good` (`window_wise_good_split`, seed 42) | Individual window | **All 38 in both** (34 in `test/good` for Standing_GettingUp) |
| PatchCore threshold | 50 / 50 calibration vs held-out, separately for normal and fall windows (`calibration_split`, seed 42) | Individual window | Not subject- or trial-aware |
| Severity index (planned) | No train/test split: nothing is fitted to labels. Validated by construct-validity tests on all fall trials and replicated on KFall ([Section 9.5](#95-validation-plan)) | Fall trial | n/a |

**Stages 2 and 3 use neither Leave-One-Subject-Out (LOSO) nor any other subject-independent protocol.** Some code comments, printed labels and a plot title describe the splits as "subject-wise", but the executed functions are window-wise and the logs confirm it. This document follows the executed code.

### 11.2 Sources of potential leakage

1. **Subject-level leakage.** The same person's gait, posture and sensor-wearing signature appear in training and evaluation. A model can partly learn "this person" rather than "this activity", inflating classifier accuracy and PatchCore specificity (a memory bank may contain near-matches from the very subject being tested).
2. **Overlapping windows.** Adjacent windows share half their signal (5 s window, 2.5 s hop), so near-duplicates from one trial can land in different partitions.
3. **Shared fall trials.** The two kept windows of one fall trial can fall into different halves (calibration and held-out).
4. **Label-selection circularity.** Anomaly windows are chosen by kurtogram intensity, and the detector scores images containing the kurtogram.
5. **Pooled ROC-AUC.** ROC-AUC uses calibration and held-out scores together, unlike recall, specificity and FPR.

Only validation that withholds *entire subjects* (LOSO or grouped k-fold, with trial-aware grouping) can estimate performance on new users. Until then, the reported figures are best read as upper-bound, in-distribution results.

### 11.3 Limitations of the current pipeline

- Very low specificity for the Sitting (3.56 %) and Standing_GettingUp (14.04 %) detectors.
- Simulated falls on safety landing mats, dominated by young adults (one elderly participant performed falls).
- Fall windows labelled by a heuristic, with no ground-truth impact annotation.
- Four detectors for a 15-class classifier; ten classes have no detector and no fallback.
- No executable routing between Stage 2 and Stage 3.
- **Stage 4 (severity) is designed only**: no code, outputs or validation results yet; its own limitations are listed in [Section 9.7](#97-limitations-of-the-severity-index).
- Single run with a single seed (42); no confidence intervals or variance across splits.
- Small held-out sets for some detectors (Standing_GettingUp: 57 normal windows; Jogging: 120 fall windows).
- The 456 x 456 PatchCore mosaic is downsized to 224 x 224 before feature extraction.
- No ablation studies for individual techniques.

---

## 12. References

**Dataset and models (Stages 1 to 3)**

1. **SisFall dataset (official page).** SISTEMIC, Universidad de Antioquia. <http://sistemic.udea.edu.co/en/research/projects/english-falls/>
2. Sucerquia, A.; López, J.D.; Vargas-Bonilla, J.F. *SisFall: A Fall and Movement Dataset.* Sensors **2017**, 17(1), 198. <https://doi.org/10.3390/s17010198>
3. Tan, M.; Le, Q.V. *EfficientNetV2: Smaller Models and Faster Training.* ICML 2021. <https://arxiv.org/abs/2104.00298>
4. Roth, K.; Pemula, L.; Zepeda, J.; Schölkopf, B.; Brox, T.; Gehler, P. *Towards Total Recall in Industrial Anomaly Detection (PatchCore).* CVPR 2022. <https://arxiv.org/abs/2106.08265>
5. Zagoruyko, S.; Komodakis, N. *Wide Residual Networks.* BMVC 2016. <https://arxiv.org/abs/1605.07146>
6. Lin, T.-Y.; Goyal, P.; Girshick, R.; He, K.; Dollár, P. *Focal Loss for Dense Object Detection.* ICCV 2017. <https://arxiv.org/abs/1708.02002>
7. Selvaraju, R.R. et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017. <https://arxiv.org/abs/1610.02391>
8. Izmailov, P. et al. *Averaging Weights Leads to Wider Optima and Better Generalization (SWA).* UAI 2018. <https://arxiv.org/abs/1803.05407>
9. Antoni, J. *Fast computation of the kurtogram for the detection of transient faults.* Mechanical Systems and Signal Processing **21**(1), 108-124, 2007 (background only; not the method implemented here).

**Fall severity (Stage 4)**

10. Sandler, R.; Robinovitch, S. *An analysis of the effect of lower extremity strength on impact severity during a backward fall.* Journal of Biomechanical Engineering **2001**, 123(6), 590-598. <https://doi.org/10.1115/1.1408940>
11. Yu, X.; Jang, J.; Xiong, S. *A Large-Scale Open Motion Dataset (KFall) and Benchmark Algorithms for Detecting Pre-impact Fall of the Elderly Using Wearable Inertial Sensors.* Frontiers in Aging Neuroscience **2021**, 13, 692865. <https://doi.org/10.3389/fnagi.2021.692865>
12. Syed, A.S.; Sierra-Sosa, D.; Kumar, A.; Elmaghraby, A. *A Deep Convolutional Neural Network-XGB for Direction and Severity Aware Fall Detection and Activity Recognition.* Sensors **2022**, 22(7), 2547. <https://doi.org/10.3390/s22072547>
13. van den Kroonenberg, A.J.; Hayes, W.C.; McMahon, T.A. *Hip impact velocities and body configurations for voluntary falls from standing height.* Journal of Biomechanics **1996**, 29(6), 807-811. <https://doi.org/10.1016/0021-9290(95)00134-4>
14. Bourke, A.K.; O'Donovan, K.J.; Ó Laighin, G. *The identification of vertical velocity profiles using an inertial sensor to investigate pre-impact detection of falls.* Medical Engineering & Physics **2008**, 30(7), 937-946. <https://doi.org/10.1016/j.medengphy.2007.12.003>
