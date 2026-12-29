# Sign Language Detector (SLSL Two-Handed Fingerspelling, A–Z)

[![Python Version](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![MediaPipe Version](https://img.shields.io/badge/mediapipe-0.10.14%20to%200.10.21-orange.svg)](https://developers.google.com/mediapipe)
[![GUI](https://img.shields.io/badge/GUI-CustomTkinter-blueviolet.svg)](https://github.com/TomSchimansky/CustomTkinter)
[![License: Educational Use](https://img.shields.io/badge/License-Educational%20%2F%20Research-green.svg)](#dataset-attribution-and-license-information)

A Sri Lankan Sign Language (SLSL) fingerspelling recognition system for the two-handed manual alphabet (A through Z). It comes in two forms:

- **`signdetector`**, a Python library that other programs can import to read letters from photos, video files or a webcam.
- **`app.py`**, a desktop app that turns a webcam feed into an editable text box.

The system runs locally on CPU hardware without sending video frames or landmark data over the network. The core recognition pipeline uses an **instance-based template matcher** operating over normalized, scale- and position-invariant hand landmarks without neural network training. To handle the visual and physical nuances of fingerspelling, static template matching is paired with **Dynamic Time Warping (DTW)** for movement-based letters (**H** and **J**) and **raw-landmark contact geometry** for vowel disambiguation (**I** and **O**).

## Current Status

*Last updated: 29 December 2026*

| Part | Status |
| :--- | :--- |
| Python library (`signdetector`) | Working. All 26 letters were recognised at least once in live webcam tests by one team member. |
| Desktop app (`app.py`) | Unchanged by the library work. It still uses its own copy of the recognition code, not the library. |
| Automated tests | 57 tests for the library. On macOS, 56 pass and 1 is skipped because it needs a sample photo. |
| Logging | The library prints nothing and writes no log files. |
| Accuracy for new signers | **Low.** Only 6 of 24 internet photos of other people were recognised (A, C, G, W, X, Z). |
| Web API | Not started. |

---

## Table of Contents

- [Current Status](#current-status)
- [Using the Python Library](#using-the-python-library)
- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [Technologies Used](#technologies-used)
- [System Architecture](#system-architecture)
- [How the Recognition System Works](#how-the-recognition-system-works)
- [Static Letter Recognition (Template Matching)](#static-letter-recognition-template-matching)
- [Dynamic Letter Recognition (H and J)](#dynamic-letter-recognition-h-and-j)
- [I/O Fingertip Contact Recognition](#io-fingertip-contact-recognition)
- [Feature Extraction and Hand Landmarks](#feature-extraction-and-hand-landmarks)
- [Datasets and Personal Calibration](#datasets-and-personal-calibration)
- [Installation and Setup](#installation-and-setup)
- [Running the Application](#running-the-application)
- [GUI Features and Usage](#gui-features-and-usage)
- [Project File Structure](#project-file-structure)
- [Testing and Evaluation](#testing-and-evaluation)
- [Known Limitations](#known-limitations)
- [Future Improvements](#future-improvements)
- [Dataset Attribution and License Information](#dataset-attribution-and-license-information)
- [Troubleshooting](#troubleshooting)

---

## Using the Python Library

Requires Python 3.9 to 3.12. Install it from a clone of this repository:

```bash
pip install -e .
```

Or install it directly into another project:

```bash
pip install "git+https://github.com/Pirushalini/sign-language-detector.git@fix-letter-recognition-accuracy"
```

Then import it in any Python program:

```python
from signdetector import SignDetector

detector = SignDetector()

# One photo (H and J are movements, so they need video)
result = detector.predict("photo.jpg")
print(result.label, result.confidence)

# Webcam
for result in detector.stream(camera=0):
    if result.new_letter:
        print(result.new_letter, "->", result.text)
```

A webcam demo is in [`examples/use_library.py`](examples/use_library.py). All functions and options are described in the [library README](signdetector/README.md).

> [!NOTE]
> The library has its own copy of the templates in `signdetector/data/`. New recordings made with `calibrate.py` or `record_motion.py` are saved in `data/`, so copy the files across to use them in the library:
> `cp data/templates_user.npz data/motion_templates.npz signdetector/data/`

---

## Project Overview

Sri Lankan Sign Language (SLSL) fingerspelling uses a two-handed manual alphabet where the non-dominant hand typically serves as a reference palm while the dominant hand performs pointing, contact, or sweeping motions (with the exception of letter **C**, which is signed with a single hand).

### Design Principles

1. **Instance-Based Classification:**
   The primary static classifier uses non-parametric $k$-nearest template matching over stored landmark examples. New calibration samples take effect immediately without model retraining.
2. **Local and Privacy-Preserving:**
   Hand tracking and classification run synchronously on the local CPU; video frames and biometric landmarks are processed entirely on-device.
3. **Full Alphabet Architecture (A–Z):**
   Static letters are evaluated through the 132-D template matcher, movement letters (**H** and **J**) are handled by a streaming trajectory recognizer, and ambiguous vowel contacts (**I** and **O**) are evaluated with direct contact geometry.
4. **Decoupled Processing:**
   In the desktop app, camera acquisition and landmark inference execute in a background worker thread (`DetectorWorker`), keeping the CustomTkinter GUI responsive.

---

## Key Features

- **Importable Python Library:** `signdetector` offers the same recognition without a window, for photos, video files, webcams or existing landmarks.
- **Full A–Z Alphabet Support:** Covers all 26 letters of the SLSL manual alphabet chart.
- **132-Dimensional Invariant Features:** Normalizes translation, radial scale, camera distance, and aspect ratio for one- and two-handed poses.
- **Hand-Order Invariance:** Dual-order permutation matching evaluates both hand assignments ($\min(D, D_{\text{swap}})$) to handle MediaPipe hand label swaps and varying hand placement.
- **Dynamic Movement Recognition (H & J):** Trajectory extraction relative to the supporting palm, moving-average smoothing, 30-point arc-length resampling, and Dynamic Time Warping (DTW) matching.
- **Raw-Landmark I/O Contact Detection:** Direct geometric analysis of supporting-palm finger straightness and tip proximity to distinguish middle-finger (**I**) and ring-finger (**O**) contact.
- **Temporal Smoothing and Hold-to-Add:** A 7-frame majority voting buffer reduces transient noise, and a configurable `HoldToAdd` timer (default 1.0 s) prevents repeated-character stutter while a sign is held.
- **Desktop GUI:** Built with CustomTkinter, providing live camera display, optional skeleton overlay, relative confidence gauges, hold progress bars, top-3 candidates, accumulated text editing, and a settings modal.
- **Built-in Recording Tools:** Guided interactive scripts for static templates (`calibrate.py`) and dynamic motion takes (`record_motion.py`).

---

## Technologies Used

| Category | Technology / Library | Version / Requirement | Purpose |
| :--- | :--- | :--- | :--- |
| **Language** | Python | 3.9 – 3.12 (CPython) | Application runtime (the supported MediaPipe versions require Python $\le$ 3.12) |
| **Vision & Pose** | Google MediaPipe | `mediapipe>=0.10.14,<=0.10.21` | 21-point 3D hand landmark tracking |
| **Video & Imaging** | OpenCV | `opencv-contrib-python` (via MediaPipe) | Camera capture, frame transformations, DirectShow support |
| **Numerical Computing** | NumPy | `numpy==1.26.4` | Vectorized distance metrics, DTW, linear algebra |
| **Visualization** | Matplotlib | `matplotlib>=3.7` | Template analysis plots |
| **Desktop GUI** | CustomTkinter & Pillow | `customtkinter>=5.2`, `pillow>=10.0` | Light-theme desktop interface and image rendering |
| **Testing** | pytest | `pytest>=7.0` | Automated test suite execution |

---

## System Architecture

The following diagram illustrates the data flow from camera capture to text display. The library follows the same steps:

```mermaid
flowchart TD
    subgraph Capture ["1. Capture & Hand Tracking"]
        CAM["Webcam Stream (1280x720 BGR)"] --> MP["MediaPipe Hands (max_num_hands=2)"]
        MP --> RAW["Raw Landmarks (21 3D points per hand)"]
    end

    subgraph MotionStream ["2. Dynamic Gesture Processing (motion.py)"]
        RAW --> DYN_CHECK{"Speed > 0.35 palm/s?"}
        DYN_CHECK -- "Yes" --> PALM_FRAME["Compute Supporting Palm Coordinate Frame (u_x, u_y, u_z)"]
        PALM_FRAME --> FEAT_7D["Extract 7-D Trajectory Point [x8, y8, z8, x0, y0, z0, dist_mid]"]
        FEAT_7D --> BUFFER["Accumulate Motion Buffer (Tracking State)"]
        BUFFER --> SETTLE{"Deceleration < 0.20 or Timeout?"}
        SETTLE -- "Yes" --> RESAMP["Arc-Length Resampling to 30 Canonical Points"]
        RESAMP --> DTW["DTW Distance against Motion Templates (H, J, NONE)"]
        DTW --> DYN_RES["Dynamic Classification Result (MotionResult)"]
    end

    subgraph StaticStream ["3. Static Feature Extraction & Matching (utils.py & matcher.py)"]
        RAW --> B132["build_features() (132-D Invariant Vector)"]
        B132 --> DUAL_PERM["Dual-Order Permutation (swap_two_hands)"]
        DUAL_PERM --> K_NN["Weighted Euclidean k-NN Distances (k=3 per class)"]
        K_NN --> SOFTMAX["Boltzmann Softmax Confidence (tau = 0.12)"]
        SOFTMAX --> REJECT_DIST{"Min Distance > 1.5?"}
        REJECT_DIST -- "Yes" --> REJ_STAT["Reject: Distance Exceeded"]
        REJECT_DIST -- "No" --> STAT_PRED["Static Prediction (Prediction)"]
    end

    subgraph ContactBranch ["4. Raw-Landmark Contact Analysis (app.py)"]
        RAW --> IO_CONTACT["detect_io_contact(): Palm-Normalized Tip Proximity"]
        IO_CONTACT --> IO_MATCH{"Fingertip 2 (I) or 3 (O) Contact?"}
        IO_MATCH -- "Yes" --> IO_PRED["Override: I or O (Confidence = 0.86)"]
        IO_MATCH -- "No" --> PASS_THROUGH["No Contact Override"]
    end

    subgraph Arbitration ["5. Priority Arbiter & Temporal Logic (logic.py)"]
        DYN_RES --> ARBITER{"Arbiter Priority"}
        STAT_PRED --> ARBITER
        IO_PRED --> ARBITER
        ARBITER --> FINAL_FRAME["Frame Prediction"]
        FINAL_FRAME --> SMOOTHER["Smoother: 7-Frame Majority Vote"]
        SMOOTHER --> HOLD["HoldToAdd: Hold Duration >= 1.0s"]
        HOLD --> COMMIT["Append Letter to Detected Text Box"]
    end
```

---

## How the Recognition System Works

In the desktop app, inference runs in a dedicated `DetectorWorker` background thread. The library runs the same steps inside `SignDetector.process_frame()`:

1. **Frame Capture and Pose Tracking:**
   Webcam frames are acquired at $1280 \times 720$ and processed via MediaPipe Hands (`static_image_mode=False`, `max_num_hands=2`). MediaPipe outputs up to two hand skeletons with 21 normalized 3D landmarks each.
2. **Dynamic Motion Evaluation:**
   `MotionRecognizer.process_frame()` computes dominant fingertip velocity relative to the supporting palm. If velocity exceeds $0.35\text{ palm-lengths/s}$, it enters `TRACKING` mode.
3. **Static Prediction Suppression:**
   While `MotionRecognizer.is_tracking` is true, static template evaluation is bypassed to prevent intermediate motion frames from triggering spurious static predictions.
4. **Static Matching & Contact Detection:**
   When dynamic tracking is inactive, landmarks are transformed into the 132-D representation via `build_features()`. Concurrently, `detect_io_contact()` evaluates raw landmark geometry for tight vowel contacts.
5. **Arbitration and Single-Hand Enforcement:**
   - If `detect_io_contact()` identifies an unambiguous middle- or ring-finger contact, it overrides the template prediction with **I** or **O**.
   - If only one hand is visible, the prediction is checked against `ONE_HAND_LETTERS` (`{"C"}`). Two-handed letters presented with a single hand are rejected immediately.
6. **Temporal Filtering and Hold-to-Add:**
   - `Smoother` accumulates frame predictions in a 7-frame sliding window. A letter is accepted only if it holds a strict majority ($> 50\%$).
   - `HoldToAdd` monitors candidate stability. If the candidate remains above the confidence threshold (default 80%) for the configured duration (default 1.0 s), the letter is appended to the text buffer, and a release lock prevents duplicate typing.

---

## Static Letter Recognition (Template Matching)

Static recognition in `matcher.py` is instance-based and uses stored reference landmark vectors without offline model fitting.

### Weighted Euclidean Distance

Given a query vector $\mathbf{q} \in \mathbb{R}^{132}$ and stored template $\mathbf{x} \in \mathbb{R}^{132}$, distance is computed with per-feature-type weighting:

$$D(\mathbf{q}, \mathbf{x}) = \sqrt{\sum_{i=1}^{132} w_i \, (q_i - x_i)^2}$$

- **Feature Weights:**
  - Per-hand landmarks (`[0:126]`): $w = 1.0$
  - Inter-wrist spatial relationship (`[126:130]`): $w_{\text{inter}} = 2.0$
  - Hand presence flags (`[130:132]`): $w_{\text{flags}} = 3.0$
- **Personal Template Prioritization:**
  Templates recorded via personal calibration (`src == SRC_USER`) have distances multiplied by `user_weight = 0.85`, prioritizing personal samples over generic dataset entries.

### Hand-Order Invariance (`dual_order = True`)

To prevent misclassification caused by hand swapping or MediaPipe tracking label flips, the matcher evaluates both permutations:

1. Direct distance $D$ is computed between query $\mathbf{q}$ and all templates.
2. If two hands are present, a swapped vector $\mathbf{q}_{\text{swap}}$ is constructed using `swap_two_hands()`:
   - Hand 1 (`[0:63]`) and Hand 2 (`[63:126]`) slots are exchanged.
   - The inter-wrist displacement vector $\Delta \mathbf{w}$ (`[126:129]`) is negated ($-\Delta \mathbf{w}$).
   - Presence flags (`[130:132]`) are exchanged.
3. Swapped distance $D_{\text{swap}}$ is computed against all templates.
4. The final distance for each template is the elementwise minimum:

$$D_{\text{final}} = \min(D, D_{\text{swap}})$$

### $k$-Nearest Template Averaging & Confidence Scoring

For each candidate letter class $c$, the matcher averages the $k$ smallest distances ($k=3$ by default):

$$s_c = \frac{1}{k} \sum_{j=1}^{k} D_{(j)}^{(c)}$$

Distances are converted into relative heuristic confidence scores via Boltzmann temperature scaling ($\tau = 0.12$):

$$p_c = \frac{\exp\left(-\frac{s_c - s_{\min}}{\tau}\right)}{\sum_{m} \exp\left(-\frac{s_m - s_{\min}}{\tau}\right)}$$

> [!NOTE]
> These confidence values represent relative softmax scores scaled by temperature, not empirically calibrated posterior probabilities.

### Rejection Thresholds

- **Distance Threshold:** If the lowest class distance $s_{\min} > \text{reject\_distance}$ (default 1.5), the prediction is rejected (`rejection_reason="Distance X.XX > max 1.50"`).
- **Single-Hand Guard:** Single-hand inputs matching two-handed letters are rejected. For letter **C**, matches with distance $> 1.1$ are rejected.
- **Two-Hand 'C' Exclusion:** When two hands are present, class **C** is assigned infinite distance ($s_C = \infty$).

---

## Dynamic Letter Recognition (H and J)

In SLSL, letters **H** and **J** require movement across the non-dominant palm:
- **H:** Flat dominant hand sweeps forward across the supporting palm from wrist toward fingertips.
- **J:** Dominant index tip contacts the supporting middle fingertip, traces downward into the palm, and hooks toward the thumb.

### Supporting Palm Normalization

To ensure trajectory invariance to camera position, moving-hand landmarks are projected into a local 3D orthogonal coordinate system defined by the supporting hand:

- **Origin ($\mathbf{o}$):** Supporting wrist (Landmark 0).
- **Longitudinal Axis ($\mathbf{u}_y$):** Unit vector from wrist to middle MCP joint (Landmark 9).
- **Scale ($s$):** Euclidean distance $\|\mathbf{p}_9 - \mathbf{p}_0\|_2$ (palm length).
- **Transverse Axis ($\mathbf{u}_x$):** Vector across palm from index MCP (5) to pinky MCP (17), orthogonalized against $\mathbf{u}_y$.
- **Normal Axis ($\mathbf{u}_z$):** Cross product $\mathbf{u}_x \times \mathbf{u}_y$.

A 3D landmark $\mathbf{p}$ is transformed via:

$$\mathbf{p}_{\text{palm}} = \frac{1}{s} \begin{bmatrix} (\mathbf{p} - \mathbf{o}) \cdot \mathbf{u}_x \\ (\mathbf{p} - \mathbf{o}) \cdot \mathbf{u}_y \\ (\mathbf{p} - \mathbf{o}) \cdot \mathbf{u}_z \end{bmatrix}$$

### 7-Dimensional Motion Features

Per frame, the recognizer computes:

$$\mathbf{f}_{\text{motion}} = \left[ x_8, y_8, z_8, \; x_0, y_0, z_0, \; d_{\text{mid\_tip}} \right]$$

- $[x_8, y_8, z_8]$: Normalized moving index fingertip position.
- $[x_0, y_0, z_0]$: Normalized moving wrist position.
- $d_{\text{mid\_tip}}$: 2D distance from moving index tip to supporting middle fingertip (Landmark 12), normalized by palm scale.

### State Flow and Dynamic Time Warping

1. **Triggering:** Moves from `IDLE` to `TRACKING` when fingertip velocity exceeds $0.35\text{ palm-lengths/s}$.
2. **Early Abort:** If net displacement after 0.5 s is $< 0.12$ palm-lengths, tracking aborts quietly (filters micro-jitter).
3. **Completion:** Concludes when 3-frame mean velocity drops below $0.20\text{ palm-lengths/s}$ (after at least 0.25 s and 6 frames) or duration exceeds 1.8 s.
4. **Resampling:** Trajectories are smoothed (5-frame window) and resampled along cumulative arc length to exactly **30 points** (`N_RESAMPLE_POINTS = 30`).
5. **DTW Matching:** Compared against reference templates in `data/motion_templates.npz` using DTW with a Sakoe-Chiba band. Weights: tip $(1.0)$, wrist $(0.5)$, middle-tip distance $(1.2)$.
6. **Rejection:** Rejected if total path length $< 0.35$, DTW distance $> 0.65$, runner-up distance $< 1.5 \times \text{best\_distance}$, or transition class `NONE` wins.

---

## I/O Fingertip Contact Recognition

In SLSL, vowels **A**, **E**, **I**, **O**, **U** touch the five digits of the open non-dominant hand (Thumb = A, Index = E, Middle = I, Ring = O, Pinky = U). Because global hand silhouettes for **I** and **O** are nearly identical, the application applies direct contact analysis (`detect_io_contact` in `app.py` and `signdetector/contact.py`).

### Verification Steps

1. **Finger Straightness:**
   Evaluates MCP-to-tip distance divided by cumulative joint path length for both hands:
   - **Pointing Hand:** Index straightness $\ge 0.83$; at least 2 of the other 3 fingers curled ($< 0.75$).
   - **Supporting Hand:** At least 3 fingers extended ($> 0.80$).
2. **Palm-Normalized Tip Proximity:**
   Measures distance from pointing index tip (Landmark 8) to the five supporting fingertips (4, 8, 12, 16, 20), normalized by palm width (distance between knuckle 5 and knuckle 17).
3. **Discrimination Criteria:**
   - Nearest tip must be index 2 (middle finger $\rightarrow$ **I**) or index 3 (ring finger $\rightarrow$ **O**).
   - Nearest normalized distance $\le 0.35$.
   - Margin: Second-nearest distance minus nearest distance $\ge 0.14$.
4. **Override:**
   When met, overrides the static prediction with label **I** or **O**, a fixed confidence of $0.86$, and the measured physical contact distance.

`matcher.py` also contains `_rerank_eo()`, an experimental heuristic that adjusts D/E and U/O ranking based on 25-D approximate fingertip distance matrices.

---

## Feature Extraction and Hand Landmarks

### The 132-Dimensional Production Feature Vector

Static matching in `app.py`, `matcher.py`, `calibrate.py`, and `import_dataset.py` uses the 132-D representation from `build_features()`:

| Index Range | Dimension | Sub-Vector Description | Formulation |
| :--- | :---: | :--- | :--- |
| `[0:63]` | 63 | **Hand 1:** 21 landmarks $(x, y, z)$, wrist-relative, radial scale normalized | $(\mathbf{p}_i^{(1)} - \mathbf{w}_1) / s_1$, with $x, z$ scaled by aspect $w/h$ |
| `[63:126]` | 63 | **Hand 2:** 21 landmarks $(x, y, z)$, wrist-relative, radial scale normalized | $(\mathbf{p}_i^{(2)} - \mathbf{w}_2) / s_2$ (zeros if absent) |
| `[126:129]` | 3 | **Inter-Wrist Vector:** Displacement between Hand 1 and Hand 2 wrists | $\Delta \mathbf{w} = (\mathbf{w}_2 - \mathbf{w}_1) / \overline{s}$ |
| `[129]` | 1 | **Inter-Wrist Distance:** Euclidean distance between wrists | $\|\Delta \mathbf{w}\|_2$ |
| `[130:132]` | 2 | **Presence Flags:** Binary visibility flags $[h_1, h_2]$ | $1.0$ if present, $0.0$ if absent |

- **Aspect Ratio Normalization:** Camera aspect ratio ($w / h$) multiplies $x$ and $z$ coordinates so horizontal and vertical metrics share physical units.
- **Radial Scale Factor:** Per-hand scale $s = \max_i \|\mathbf{p}_i^{(x,y)} - \mathbf{w}^{(x,y)}\|_2$.
- **Left-to-Right Sorting:** Hands are ordered by wrist $x$-coordinate prior to normalization to standardize hand slots.

### Experimental 152-D and 157-D Representations

- **Production (132-D):** Used by the live application.
- **Experimental (152-D & 157-D):** Defined in `geometric_features.py` for offline research:
  - **152-D:** Adds 10 tip-to-palm distances and 10 inter-phalangeal joint angles.
  - **157-D:** Adds 5 approximate cross-hand contact distances.
- **Why 157-D is not in the live application:** Reconstructing cross-hand distances from 132-D features is approximate because individual per-hand scale ratios are not preserved. The live application instead computes raw contact geometry (`detect_io_contact`) directly from un-normalized camera landmarks.

---

## Datasets and Personal Calibration

### Tracked Files vs. External Data

| File Path | Status in Git | Description |
| :--- | :---: | :--- |
| `data/templates_user.npz` | **Tracked** | 1,162 static templates across letters A–Z (excluding H and J). |
| `data/motion_templates.npz` | **Tracked** | 92 movement templates: 25 for **H**, 27 for **J** and 40 for the transition class **NONE**. |
| `signdetector/data/` | **Tracked** | Copies of the two files above, installed with the library. |
| `data/templates_external.npz` | **Untracked (`.gitignore`)** | Preprocessed external dataset templates from `import_dataset.py`. |
| `data/external/` | **Untracked (`.gitignore`)** | Target folder for raw Kaggle CSV files. |

> [!WARNING]
> **Initial Accuracy on a Fresh Clone:**
> - `templates_external.npz` is excluded from Git due to licensing restrictions.
> - The tracked `data/templates_user.npz` file contains **only 1 sample each** for letters **I** and **O** (other static letters have 40–100 samples). In practice, **I** and **O** rely on the fingertip contact check.
> - All recordings come from the project team, so results are weaker for other signers.
> - As a result, immediate high-accuracy A–Z recognition is not guaranteed out-of-the-box on a fresh clone. Users should run `calibrate.py` and `record_motion.py` to populate representative samples for their hand physiology and camera setup.

### Generating External Templates (`import_dataset.py`)

If you have access to the Kaggle landmark dataset described under [Dataset Attribution](#dataset-attribution-and-license-information):

1. Download `two_hand_dataset.csv` and `one_hand_dataset.csv`.
2. Place both files in `data/external/`.
3. Run the importer:

```bash
python import_dataset.py --per-class 400 --mirror
```

### Guided Calibration (`calibrate.py`)

Record personal static templates. If `assets/alphabet_chart.png` exists, it is shown as a reference; the chart is not included in the repository.

```bash
# Record all 26 letters
python calibrate.py

# Add samples for specific letters and keep the old ones
python calibrate.py --letters I O --append

# Advanced options
python calibrate.py --letters A B C --samples 60 --camera 0 --append
```

**Controls:**
- `SPACE`: Start countdown and record 40 samples (change with `--samples`). They are saved as soon as the letter is finished.
- `N` / `P`: Next / Previous letter.
- `Q` or `ESC`: Exit. Templates are stored in `data/templates_user.npz`.

> [!WARNING]
> Without `--append`, `calibrate.py` and `record_motion.py` **replace** the existing recordings of every letter you record.

### Dynamic Motion Recording (`record_motion.py`)

Record trajectories for dynamic letters:

```bash
# Launch interactive recorder
python record_motion.py

# Add takes for letter H and keep the old ones
python record_motion.py --letters H --append
```

**Controls:**
- `SPACE`: Start countdown / finish recording take.
- `A` / `D`: Accept / Discard take.
- `N` / `P`: Next / Previous letter. `Q` or `ESC`: Exit.
- Saved to `data/motion_templates.npz`. Use `python analyze_motion_templates.py` to plot and check the recorded takes.

---

## Installation and Setup

### Prerequisites

- **Python:** **3.9, 3.10, 3.11, or 3.12** (the supported MediaPipe versions have no pre-built wheels for Python 3.13+).
- **Webcam:** Internal or external USB camera.

### Setup Steps

#### macOS

```bash
git clone https://github.com/Pirushalini/sign-language-detector.git
cd sign-language-detector
git checkout fix-letter-recognition-accuracy

python3.11 -m venv .venv      # or python3.9, python3.10, python3.12
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **macOS Permissions:** Ensure Terminal or your IDE has camera access under **System Settings $\rightarrow$ Privacy & Security $\rightarrow$ Camera**.

#### Windows (PowerShell)

```powershell
git clone https://github.com/Pirushalini/sign-language-detector.git
cd sign-language-detector
git checkout fix-letter-recognition-accuracy

py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

#### Linux (Debian / Ubuntu)

```bash
git clone https://github.com/Pirushalini/sign-language-detector.git
cd sign-language-detector
git checkout fix-letter-recognition-accuracy

sudo apt update && sudo apt install -y python3-tk
python3.11 -m venv .venv      # or python3.9, python3.10, python3.12
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Running the Application

Activate your virtual environment and start the application:

```bash
python app.py
```

### Full Setup Workflow

```bash
# 1. (Optional) Convert external Kaggle CSVs if present
python import_dataset.py

# 2. Record or supplement personal static templates
python calibrate.py --letters I O --append

# 3. Record or supplement motion letters
python record_motion.py --letters H J --append

# 4. Launch the detector
python app.py
```

---

## GUI Features and Usage

```
+--------------------------------------------------------------------------+
|  Sign Language Detector                                      [Settings]  |
+------------------------------------+-------------------------------------+
|  CAMERA PREVIEW                    |  DETECTED LETTER    [Mode: Static]  |
|  +------------------------------+  |                                     |
|  |                              |  |                  A                  |
|  |    Live Video (1280x720)     |  |                                     |
|  |    Skeleton Landmark Mesh    |  |  Confidence: [=======---] 85%       |
|  |                              |  |  Hold:       [==========] Done      |
|  +------------------------------+  |  Top 3:  A (85%), E (8%), S (3%)    |
|  [●] Camera running      FPS: --   |  Motion: Ready                      |
|                                    +-------------------------------------+
|  [Start/Stop] [Pause] [Camera 0 v] |  DETECTED TEXT                      |
|  [Record Motion]                   |  +-------------------------------+  |
|                                    |  | HELLO WORLD                   |  |
|                                    |  +-------------------------------+  |
|                                    |  [Erase]  [Space]  [Reset]  [Copy]  |
|                                    |  Shortcuts: Backspace, Space, Esc   |
+------------------------------------+-------------------------------------+
```

### Interface Elements

- **Left Card:** Video feed (`cam_box`), status indicator (`dot`, `status_label`), FPS indicator, "Start"/"Stop" toggle, "Pause"/"Resume" toggle, camera selection dropdown, and "Record Motion" button.
- **Top Right Card:** Large 56pt letter readout, Mode badge (`Mode: Static` or `Mode: Dynamic`), confidence bar, hold progress bar, Top 3 candidates, and motion recognizer status.
- **Bottom Right Card:** Accumulated text box (28pt font), action buttons (**Erase**, **Space**, **Reset**, which asks first when there are more than 15 characters, **Copy** to clipboard), and shortcut reminder note.

### Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `Backspace` | Erase the last character in the text box |
| `Space` | Append a space character |
| `Escape` | Reset the accumulated text box |
| `F4` | Toggle dynamic motion recognition (H and J) ON / OFF |

### Repeated Letters

To type repeated letters (e.g., the two Ls in "HELLO"): sign the letter, hold until it commits, relax or drop hands for ~0.6 seconds (release timer), then form the letter again.

### Settings Parameters

Values saved in `settings.json` override the defaults in `logic.py`:

| Parameter | Default (`logic.py`) | Range | Description |
| :--- | :---: | :---: | :--- |
| `hold_time` | `1.0 s` | 0.3 – 2.5 s | Continuous hold time required to commit a letter. |
| `threshold` | `0.80` | 0.50 – 0.99 | Minimum confidence required for hold progress. |
| `smoothing` | `7` | 1 – 15 | Majority-voting window size (frames). |
| `max_distance` | `1.50` | 0.5 – 3.0 | Maximum allowed distance before template rejection. |
| `show_landmarks` | `True` | Boolean | Toggles rendering of skeleton landmarks on video. |
| `mirror` | `True` | Boolean | Mirrors display video feed horizontally. |
| `auto_space` | `False` | Boolean | Appends a space when hands leave the frame. |
| `auto_space_delay` | `2.0 s` | 1.0 – 5.0 s | Delay without hands before automatic space is added. |
| `camera_index` | `0` | 0 – 9 | Video capture device index. |
| `backend` | `"template"` | `"template"`, `"ml"` | Recognition backend. Keep `"template"`: the ML code is no longer in the repository, so `"ml"` falls back to template matching. |
| `ml_model` | `"svm_ext"` | String | Model name for the removed ML backend. Not used at present. |

---

## Project File Structure

```
sign-language-detector/
├── signdetector/               # The Python library
│   ├── __init__.py             # Public names: SignDetector, FrameResult, Prediction, predict
│   ├── detector.py             # SignDetector: predict(), stream(), process_frame()
│   ├── matcher.py              # Static template matching
│   ├── motion.py               # Moving letters (H and J)
│   ├── contact.py              # I / O fingertip contact check
│   ├── logic.py                # Smoothing and hold-to-add
│   ├── utils.py                # Hand tracking, 132-D features, camera
│   ├── _quiet.py               # Hides MediaPipe and OpenCV start-up messages
│   ├── py.typed                # Tells editors that type hints are included
│   ├── data/                   # Templates installed with the library
│   └── README.md               # Library documentation
├── examples/
│   └── use_library.py          # Webcam and photo demo of the library
├── tests/
│   ├── test_library.py         # Basic library tests
│   └── test_rigorous.py        # Silence, bad input, long runs, threads, video files
├── pyproject.toml              # Makes the library installable with pip
│
├── app.py                      # Desktop app (CustomTkinter, background worker)
├── matcher.py                  # Template matching used by the app
├── motion.py                   # Moving letters used by the app
├── logic.py                    # Settings, smoothing and hold-to-add used by the app
├── utils.py                    # Hand tracking, features, paths and camera used by the app
├── calibrate.py                # Records static templates
├── record_motion.py            # Records movement templates
├── import_dataset.py           # Converts the external Kaggle CSV files into templates
├── geometric_features.py       # Experimental 152-D and 157-D features
├── inspect_templates.py        # Plots and compares static templates
├── analyze_motion_templates.py # Plots and checks movement templates
├── requirements.txt            # Packages for the desktop app and tools
├── settings.json               # Local app settings (not tracked in Git)
│
├── data/
│   ├── templates_user.npz      # Tracked: 1,162 static templates (A-Z without H and J)
│   ├── motion_templates.npz    # Tracked: 92 movement templates (H, J, NONE)
│   ├── templates_external.npz  # Untracked: created by import_dataset.py
│   └── external/               # Untracked: raw Kaggle CSV files
└── template_analysis/          # Plots created by the two analysis scripts
```

---

## Testing and Evaluation

### Automated Tests

The tests cover the `signdetector` library and need no webcam:

```bash
pip install -e .
pip install pytest
python -m pytest tests
```

Expected result: `56 passed, 1 skipped`. The skipped test needs a photo with visible hands. To run it too:

```bash
SIGN_PHOTO=/path/to/photo.jpg python -m pytest tests
```

The tests check that:

- the library prints nothing and writes no log files, while real errors stay visible;
- it does not change the logging settings of the program that uses it;
- wrong pictures, landmarks, options and files give clear errors;
- stored examples are recognised, whatever the hand position, size or order;
- long runs, several detectors, threads and video files work.

They passed on macOS (Python 3.11) and Linux (Python 3.9 to 3.12). Windows has not been tested. The desktop app has no automated tests in this branch.

### Recognition Results So Far

- **Live webcam test (December 2026):** One team member signed A to Z with the library. Every letter was recognised at least once. **R** was missed on the first try, and an extra **H** appeared between **V** and **W**. This is a check that it works, not an accuracy measurement.
- **Other signers (December 2026):** With the built-in templates, 6 of 24 internet photos of other people were recognised.

The next two results come from an earlier benchmark script that is no longer in the repository:

- **Held-Out Dataset Scores (~99.8%):** Measured on randomly split frames from the Kaggle dataset. Because consecutive frames from single-signer recordings are highly correlated, this number is an optimistic offline benchmark.
- **Cross-Signer Zero-Shot Drop (~41.8%):** Evaluating external templates against personal calibration recordings from an uncalibrated signer yields a steep performance drop, demonstrating that personal calibration is necessary.
- **Controlled vs. In-the-Wild Recognition:** An A–Z alphabet demonstration under good lighting does not guarantee 100% recognition accuracy across different users, varying hand morphology, or cluttered backgrounds.

---

## Known Limitations

1. **Hand Overlap & Occlusion:**
   When hands cross deeply or fingers interlock, MediaPipe Hands may lose landmark tracking on the occluded hand.
2. **Signer Morphological Differences:**
   The templates come only from the project team. People with other hands, camera angles or ways of signing get much weaker results (6 of 24 test photos) until they record their own templates.
3. **Visually Similar Static Signs:**
   Pairs with similar hand configurations (such as **M** vs. **N**, where three fingers vs. two fingers rest on the palm, or **T** vs. **N**) require deliberate, clear finger placement.
4. **Lighting Dependency:**
   Dim lighting or uneven backlighting can degrade landmark tracking precision.
5. **Alphabet Scope:**
   The system recognizes the 26 static and dynamic letters of the SLSL manual alphabet. It does not recognize full SLSL vocabulary signs, facial expressions, or numbers.

---

## Future Improvements

- **More Signers:** Recording templates from more people, then measuring accuracy on people who are not in the templates.
- **One Copy of the Recognition Code:** Making `app.py` use the `signdetector` library.
- **Web API:** Adding a small web service on top of the library, if the project needs one.
- **3D Spatial Contact Modeling:** Integrating depth sensors to directly measure finger-to-palm surface contact.
- **Language Model Integration:** Adding an $n$-gram or beam-search language model for automatic word-level error correction.
- **Fingerspelled Numerals:** Expanding the motion and static recognizers to cover SLSL numerals (1–10).
- **WebAssembly / Browser Port:** Porting the MediaPipe and NumPy pipeline to WebAssembly / ONNX Runtime Web for browser execution.

---

## Dataset Attribution and License Information

1. **Landmark Dataset:**
   - Source: "BSL Numbers and Alphabet Hand Position for MediaPipe" on Kaggle, uploaded by erentatepe.
   - Origin: Final-year project repository `bsl_numbers_and_alphabet_recognition` at Brunel University by datMaul.
   - License Status: Listed as "Unknown" on Kaggle; no license file in the source repository.
   - **Usage Restriction:** The raw CSV files and generated `templates_external.npz` are used solely for educational study and research. They are excluded from version control (`.gitignore`) and are not redistributed.
2. **Alphabet Reference Chart:**
   - Image: `assets/alphabet_chart.png` (not included in the repository).
   - Source: "British Sign Language Fingerspelling Chart" from [british-sign.co.uk](https://www.british-sign.co.uk/).
   - Copyright: &copy; british-sign.co.uk (marked "Free to print"). Used strictly as an on-screen visual reference.
3. **Codebase License:**
   - Application code, feature extractors (`utils.py`), template matcher (`matcher.py`), motion recognizer (`motion.py`), contact detection (`app.py`), the `signdetector` library, and calibration tools were developed independently from scratch.

---

## Troubleshooting

| Problem | Potential Cause | Recommended Action |
| :--- | :--- | :--- |
| **"Cannot open camera" or black screen** | Camera in use by another app or OS permission blocked. | Close conflicting apps (Zoom, Teams, FaceTime). On macOS, verify camera access in **System Settings $\rightarrow$ Privacy & Security $\rightarrow$ Camera**. On Windows, DirectShow (`cv2.CAP_DSHOW`) is used automatically. |
| **"No camera found" in dropdown** | Hardware disconnected or index mismatch. | Reconnect the webcam or select **Camera 1** / **Camera 2** from the dropdown menu. |
| **"No templates found" banner** | No template files detected in `data/`. | Pull the `fix-letter-recognition-accuracy` branch (includes `templates_user.npz` and `motion_templates.npz`) or run `python calibrate.py`. |
| **`pip install` fails on `mediapipe`** | Unsupported Python version ($\ge 3.13$). | The supported MediaPipe versions (0.10.14 to 0.10.21) work with Python 3.9 through 3.12. Check `python --version` and recreate your virtual environment with a supported Python version. |
| **`No module named 'signdetector'` or `'cv2'`** | Another Python environment is active. | Run `which python` (Windows: `where python`), activate the environment where you installed the library, then try again. |
| **`_tkinter.TclError` on Linux** | Missing system Tkinter package. | Install Tkinter via `sudo apt install -y python3-tk`. |
| **Low confidence or misclassified letters** | Lighting issues, hand size differences, or missing templates. | Ensure even front lighting. Position both hands centrally. Run `python calibrate.py --append` to add personal samples; personal templates receive prioritized distance weighting (`0.85x`). |
| **Vowels I and O confused** | Unclear fingertip contact point. | Hold the non-dominant palm flat facing the camera. Touch the tip of the middle finger clearly for **I**, or the ring finger clearly for **O**. |
| **Dynamic letters H and J not recognized** | Motion too quick/slow or motion recognizer toggled off. | Press `F4` to verify motion recognition is ON (`Motion letters: ON`). Ensure the supporting hand remains steady as a base palm while the dominant hand sweeps forward (**H**) or hooks down from the middle fingertip (**J**). |
| **Low video frame rate** | High camera resolution or background CPU load. | Frames are resized to a maximum width of 960 px for display. Close competing high-CPU background tasks. Ensure adequate room lighting so the camera sensor does not drop frame rates to compensate for exposure. |
