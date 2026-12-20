# AI Object Detection and Direction Tracking System

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.1%20%7C%20FP16-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics YOLO](https://img.shields.io/badge/YOLO-YOLO11n%20%2F%20YOLOv8n-06B6D4)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit%20%2B%20Plotly-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-118%20Passed-10B981)
![License](https://img.shields.io/badge/License-MIT-blue)

An offline-ready, GPU-accelerated computer vision system that detects multiple objects from live webcams or uploaded videos, maintains persistent identities with **ByteTrack**, classifies **8-way movement direction + stationary state**, counts **virtual line crossings** with duplicate prevention, and delivers real-time analytics in a dark **Streamlit + Plotly** dashboard.

---

## Live Demo

![AI Object Detection and Direction Tracking Demo](assets/demo.gif)

*Captured directly from the working pipeline running YOLO11n (FP16) + ByteTrack + Movement Direction + Virtual Counting Lines on an NVIDIA GeForce RTX 4050 Laptop GPU.*

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Project Objectives](#2-project-objectives)
3. [Main Features](#3-main-features)
4. [Screenshots](#4-screenshots)
5. [Technology Stack](#5-technology-stack)
6. [System Architecture](#6-system-architecture)
7. [AI Model Explanation](#7-ai-model-explanation)
8. [Object Detection Methodology](#8-object-detection-methodology)
9. [Tracking Methodology](#9-tracking-methodology)
10. [Direction Calculation Methodology](#10-direction-calculation-methodology)
11. [Installation Instructions](#11-installation-instructions)
12. [Windows Setup Instructions](#12-windows-setup-instructions)
13. [GPU Configuration](#13-gpu-configuration)
14. [How to Run the Application](#14-how-to-run-the-application)
15. [Testing Instructions](#15-testing-instructions)
16. [Performance Benchmarks](#16-performance-benchmarks)
17. [Known Limitations](#17-known-limitations)
18. [Future Development](#18-future-development)
19. [License and Acknowledgements](#19-license-and-acknowledgements)

---

## 1. Project Overview

**AI Object Detection and Direction Tracking System** is a complete, modular computer vision application engineered to run locally and offline on Windows 11 consumer laptops equipped with NVIDIA GPUs (specifically tuned for the **NVIDIA GeForce RTX 4050 Laptop GPU with 6 GB VRAM** and **Intel Core i7-13620H**), while seamlessly falling back to CPU execution when CUDA is unavailable or VRAM is constrained.

Once dependencies and pretrained YOLO weights (`models/yolo11n.pt`) are downloaded, the entire application runs **100% offline** with zero cloud API calls.

---

## 2. Project Objectives

- Detect multiple object categories (people, cars, buses, trucks, motorcycles, bicycles, traffic infrastructure, and all 80 COCO classes) in real time.
- Maintain consistent multi-object tracking IDs across occlusions and confidence dips using **ByteTrack**.
- Accurately classify **movement direction** into **8 directional sectors + Stationary** with noise suppression, hysteresis, and temporal smoothing — explicitly distinguishing **movement trajectory** from **object facing orientation**.
- Provide configurable **virtual counting lines** with directional filtering (`A->B`, `B->A`, `any`) and strict per-track duplicate crossing prevention.
- Deliver a clean, dark-mode multi-page analytics dashboard with live webcam monitoring, pause/resume/replay video analysis, interactive Plotly charts, and CSV/MP4 export.

---

## 3. Main Features

- **Multi-Class YOLO Object Detection**: Displays bounding boxes, class labels, confidence percentages, unique tracking IDs, and `(cx, cy)` center coordinates with interactive COCO class filtering and category presets.
- **ByteTrack Multi-Object Tracking**: Constant-velocity 8-state Kalman filter + two-stage high/low-confidence IoU linear assignment (`scipy.optimize.linear_sum_assignment`) with configurable occlusion persistence and fading trajectory trails.
- **Noise-Resistant 8-Way Movement Direction**: Classifies `Moving Left`, `Moving Right`, `Moving Up`, `Moving Down`, `Moving Upper-Left`, `Moving Upper-Right`, `Moving Lower-Left`, `Moving Lower-Right`, and `Stationary`, rendering crisp directional velocity arrows on every moving object.
- **Virtual Counting Lines**: Resolution-independent normalized line definitions with exact 2D segment intersection tests and deduplication keys `(line_id, track_id, crossing_direction)`.
- **5-Page Professional Dark Dashboard**:
  - **Overview**: Real-time KPI cards, GPU/CPU/VRAM status pills, direction breakdown chart, and recent activity feed.
  - **Live Detection**: DirectShow webcam discovery, Start/Stop camera, live overlay toggles, and real-time telemetry.
  - **Video Analysis**: Upload `.mp4/.avi/.mov/.mkv/.webm` or load the built-in offline demo video; supports **Process, Pause, Resume, Replay**, processed H.264 MP4 download, and CSV export.
  - **Analytics**: Object classification distribution, 12-o'clock-Up 8-way direction compass rose, object count over time, moving vs. stationary activity trends, virtual line tallies, filterable movement history table, and CSV exports.
  - **Settings**: Full tuning for model weights, thresholds, inference resolution, COCO categories, direction sensitivity, ByteTrack parameters, counting lines, GPU/FP16 selection, and camera resolution.

---

## 4. Screenshots

### Live Tracking Overlay (Bounding Boxes, IDs, Center Coordinates, Trajectories, Arrows & Counting Lines)
![Tracking Overlay](assets/screenshots/tracking_overlay_frame.png)

### Page 1 — Mission Control Overview
![Overview Page](assets/screenshots/overview.png)

### Page 3 — Video Analysis & Export Studio
![Video Analysis Page](assets/screenshots/video_analysis.png)

### Page 4 — Real-Time Analytics & 8-Way Compass Distribution
![Analytics Page](assets/screenshots/analytics.png)

### Page 5 — System Configuration & Tuning
![Settings Page](assets/screenshots/settings.png)

---

## 5. Technology Stack

| Layer | Technology | Role |
| --- | --- | --- |
| Deep Learning & Detection | **PyTorch (CUDA 12.1)**, **Ultralytics YOLO (`yolo11n.pt`)** | Real-time FP16/FP32 object detection with CPU fallback |
| Multi-Object Tracking | **Custom ByteTrack (`tracker.py`)**, **NumPy**, **SciPy** | 8-state Kalman filter + 2-stage Hungarian IoU association |
| Computer Vision & Video | **OpenCV (`cv2`)**, **imageio-ffmpeg**, **Pillow** | Webcam DirectShow capture, HUD overlays, H.264 MP4 encoding |
| Dashboard & Charts | **Streamlit**, **Plotly**, **Pandas** | Multi-page dark dashboard, interactive charts, CSV exports |
| Diagnostics & Testing | **psutil**, **python-dotenv**, **pytest** | VRAM/RAM/FPS telemetry, `.env` config, 118 automated tests |

---

## 6. System Architecture

![System Architecture Diagram](assets/diagrams/system_architecture.png)

### Repository Structure

```text
AI-Object-Detection-and-Direction-Tracking/
├── app.py                     # 5-page dark Streamlit dashboard UI
├── config.py                  # Dataclass config, 80 COCO classes, .env overrides
├── detector.py                # YOLO detector with auto CUDA, FP16 & OOM CPU fallback
├── tracker.py                 # ByteTrack multi-object tracker (Kalman + 2-stage IoU)
├── direction.py               # EMA + windowed 8-way movement direction classifier
├── counting.py                # Normalized virtual counting lines & deduplication
├── analytics.py               # Real-time metrics, movement history & CSV export
├── video_processor.py         # Unified live/file pipeline & H.264 MP4 writer
├── utils/
│   ├── camera.py              # Windows DirectShow webcam discovery & stream wrapper
│   ├── performance.py         # CUDA diagnostics, VRAM/RAM monitor, rolling FPS meter
│   ├── sample_generator.py    # Offline demo video generator for verification
│   ├── security.py            # Upload filename sanitization, safe cleanup & HTML escaping
│   ├── session.py             # Live session state & shutdown resource cleanup registry
│   ├── ui_html.py             # Escaped HTML card/header/activity builders
│   └── visualization.py       # OpenCV HUD boxes, trails, arrows & line badges
├── models/                    # Local offline YOLO weights (*.pt gitignored)
├── sample_videos/             # Optional user test videos (gitignored)
├── outputs/                   # Processed MP4 & CSV outputs (gitignored)
├── assets/
│   ├── diagrams/              # Architecture & workflow PNG diagrams
│   ├── screenshots/           # Real application screenshots
│   └── demo.gif               # Real animated demonstration from pipeline
├── tests/                     # Automated pytest suite (118 tests)
│   ├── test_config_and_analytics.py
│   ├── test_counting.py
│   ├── test_counting_regression.py
│   ├── test_detection.py
│   ├── test_direction.py
│   ├── test_performance.py
│   ├── test_phase1b_regressions.py
│   ├── test_security.py
│   └── test_tracker.py
├── .streamlit/config.toml     # Dark theme & server settings
├── requirements.txt
├── .env.example
├── .gitignore
└── LICENSE
```

---

## 7. AI Model Explanation

The system defaults to **YOLO11 Nano (`yolo11n.pt`)**, pretrained on the 80-class **MS COCO** dataset (~2.6M parameters, ~5.35 MB on disk).

- **Why YOLO11n?** It offers strong small-object accuracy while consuming **~54 MB of peak VRAM** in FP16 mode on the RTX 4050 (under 1% of its 6 GB VRAM budget), leaving abundant headroom for HD video buffers and other desktop applications.
- **Model Flexibility**: Users can switch at runtime in **Settings** between `yolo11n.pt`, `yolov8n.pt`, `yolo11s.pt`, and `yolov8s.pt`. Weights are saved locally in `models/` for offline reuse.

---

## 8. Object Detection Methodology

![Object Detection & ByteTrack Workflow](assets/diagrams/detection_workflow.png)

1. Each BGR frame is passed directly to `ObjectDetector.detect()` without redundant memory copies.
2. Inference runs inside `torch.inference_mode()` on CUDA with FP16 quantization (`quantize="fp16"` on Ultralytics 8.4+, `half=True` on older 8.3 releases) when supported by the GPU's compute capability (`>= 7.0`, including Ada Lovelace SM 8.9 on RTX 4050).
3. To support ByteTrack's low-confidence occlusion recovery, YOLO runs with a confidence floor equal to `min(detection.confidence, tracking.track_low_thresh, tracking.track_high_thresh)`, while user-selected COCO class IDs are filtered natively inside YOLO.
4. If a `torch.cuda.OutOfMemoryError` ever occurs, the detector automatically clears CUDA cache and migrates cleanly to CPU fallback without crashing.

---

## 9. Tracking Methodology

`tracker.py` implements **ByteTrack** (Zhang et al., ECCV 2022) decoupled from the detector so it can be unit-tested deterministically and tuned independently:

1. **Kalman Prediction**: Every active and temporarily lost track maintains an 8-state linear constant-velocity Kalman filter `[cx, cy, w, h, vx, vy, vw, vh]` that predicts the object's expected location on the next frame.
2. **Stage 1 (High-Confidence Matching)**: High-score detections (`conf >= track_high_thresh`) are matched to confirmed active and lost tracks using IoU cost (`1 - IoU`) plus a class-mismatch affinity penalty (`+0.15`, applied only to pairs meeting `min_iou`; ineligible pairs receive a sentinel cost so zero-overlap same-class detections cannot displace overlapping candidates) solved via `scipy.optimize.linear_sum_assignment`.
3. **Stage 2 (Low-Confidence Recovery)**: Remaining unmatched active tracks are matched against low-score detections (`track_low_thresh <= conf < track_high_thresh`). This preserves track IDs during partial occlusions or motion blur instead of dropping tracks and minting duplicate IDs.
4. **Track Lifecycle**: Unmatched tracks enter `lost` state and survive for `track_buffer` frames (default 30) via Kalman propagation before retirement. Confirmed tracks keep a bounded `deque(maxlen=max_history)` of center coordinates for smooth trajectory rendering.

---

## 10. Direction Calculation Methodology

![Direction Calculation Workflow](assets/diagrams/direction_workflow.png)

> **Important Distinction — Movement Direction vs. Facing Orientation:**  
> This system measures **movement direction** from how an object's center coordinates translate over time across frames. It does **not** assume or infer which direction an object is physically facing (e.g., a reversing vehicle or a person walking backward is accurately classified by its actual trajectory vector, and a parked car facing right is classified as **Stationary**).

For every tracked object `track_id`:
1. **EMA Smoothing**: Raw center coordinates `(cx, cy)` are filtered via Exponential Moving Average:
   $$s_t = \alpha \cdot c_t + (1 - \alpha) \cdot s_{t-1}$$
   suppressing single-frame bounding-box corner jitter.
2. **Windowed Displacement**: Net displacement `(dx, dy)` is computed across a configurable sliding window of `W` frames (default `5`), giving total displacement `d = hypot(dx, dy)` and speed `d / W`.
3. **Hysteresis Motion Gate**: Entering motion requires `d >= min_displacement_px`; remaining in motion requires `d >= stationary_hysteresis_px` (`< min_displacement_px`), eliminating rapid `Stationary <-> Moving` flickering.
4. **8-Sector Angular Mapping** (image coordinates: `+x` right, `+y` down, `angle = atan2(dy, dx)`):
   - `[-22.5°, +22.5°)` → **Moving Right**
   - `[+22.5°, +67.5°)` → **Moving Lower-Right**
   - `[+67.5°, +112.5°)` → **Moving Down**
   - `[+112.5°, +157.5°)` → **Moving Lower-Left**
   - `[+157.5°, 180°]` or `[-180°, -157.5°)` → **Moving Left**
   - `[-157.5°, -112.5°)` → **Moving Upper-Left**
   - `[-112.5°, -67.5°)` → **Moving Up**
   - `[-67.5°, -22.5°)` → **Moving Upper-Right**
5. **Temporal Consistency Voting**: A new direction label is committed only after `smoothing_frames` consecutive matching votes (default `3`), rejecting isolated 1-frame detection spikes.

---

## 11. Installation Instructions

### Prerequisites
- **Python 3.11** (recommended for native PyTorch CUDA 12.1 wheels on Windows)
- **Git**
- Optional (recommended): **NVIDIA GPU** with drivers supporting CUDA 12.1+

### Clone & Install

```bash
git clone https://github.com/jubayeris/AI-Object-Detection-and-Direction-Tracking.git
cd AI-Object-Detection-and-Direction-Tracking
```

Create a virtual environment and install dependencies (see Section 12 for exact Windows PowerShell commands).

---

## 12. Windows Setup Instructions

Open **PowerShell** in the project directory:

### Option A — Using Conda (Recommended if Anaconda/Miniconda is installed)

```powershell
conda create -p .\.venv python=3.11 pip -y
.\.venv\python.exe -m pip install --upgrade pip

# 1. Install PyTorch with NVIDIA CUDA 12.1 support (compatible with CUDA 12.1 - 12.3+ drivers)
.\.venv\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# 2. Install computer vision, dashboard, and testing packages
.\.venv\python.exe -m pip install -r requirements.txt
```

### Option B — Using Standard Python 3.11 `venv`

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

> **Windows Python Path Note:** This project's existing Conda-based `.venv` places the interpreter directly at `.\.venv\python.exe` (not `.\.venv\Scripts\python.exe`). If typing `python` opens or errors on the Microsoft Store alias (`WindowsApps\python.exe`), invoke `.\.venv\python.exe` directly — no global `PATH` edits are required. (If you instead create a standard `venv` using Option B above, use `.\.venv\Scripts\Activate.ps1` or `.\.venv\Scripts\python.exe`.) Always install the CUDA PyTorch wheels **before** `requirements.txt`.

### Pre-Download Weights for Offline Use (Optional, One-Time)

```powershell
.\.venv\python.exe -c "from detector import ensure_model_downloaded; print(ensure_model_downloaded('yolo11n.pt'))"
```

After this step, `models/yolo11n.pt` (~5.35 MB) is cached locally and the application runs completely offline.

---

## 13. GPU Configuration

Verify NVIDIA CUDA detection on Windows:

```powershell
nvidia-smi
.\.venv\python.exe -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Expected output on an RTX 4050 Laptop GPU:
```text
PyTorch: 2.5.1+cu121 | CUDA: True | GPU: NVIDIA GeForce RTX 4050 Laptop GPU
```

- **Driver Note**: NVIDIA Driver `546.18` supports up to CUDA `12.3`, making PyTorch `cu121` the optimal wheel (if you update drivers to `550+`, `cu124` wheels also work).
- **CPU-Only Systems**: If no NVIDIA GPU is present, install standard PyTorch (`pip install torch torchvision`) and the system will automatically select `CPU` mode with FP16 disabled.
- **Environment Overrides**: Copy `.env.example` to `.env` to set default device (`auto`, `cuda`, `cpu`), model name, confidence, or resolution.

---

## 14. How to Run the Application

Launch the interactive dashboard from PowerShell:

```powershell
.\.venv\python.exe -m streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

- To test immediately without external videos, navigate to **Video Analysis** and click **Load Offline Demo Video** followed by **Process Video**.
- To run live camera tracking, navigate to **Live Detection**, select your webcam, and click **Start Camera**.

---

## 15. Testing Instructions

Run the full automated test suite (118 unit & integration tests):

```powershell
.\.venv\python.exe -m pytest -v tests/
```

*Note: Run the full suite from a standard PowerShell terminal (outside restricted sandboxes) so PyTorch/CUDA threads shut down cleanly after `test_detector_cuda_gpu_fp16_execution` (verified: `118 passed in 5.78s`).*

What is validated automatically:
- **`tests/test_config_and_analytics.py`**: `DetectionConfig.selected_class_ids` filtering/deduplication, `.env` parsing helpers with invalid fallbacks, `AppConfig.to_dict()` serialization, `TrackSummary` speed & 35% dominant-direction threshold, and `AnalyticsEngine` distributions, DataFrames, and CSV exports.
- **`tests/test_counting_regression.py`**: Line-touch bounce-back (`A -> line -> A`), delayed completion on genuine crossings (`A -> line -> B`, `B -> line -> A`), diagonal crossings, endpoint bounds, collinear sliding, repeated touch attempts, and direction filtering.
- **`tests/test_performance.py`**: Device resolution (`auto`/`cuda`/`cpu`), hardware capabilities consistency, runtime memory stats, safe GPU cache clear, and `FPSCounter` lifecycle.
- **`tests/test_phase1b_regressions.py`**: Counting-line geometry update invalidation, resolution resets & track pruning, `ManagedVideoReader` frame-accurate seeking & cleanup, `_SafeVideoWriter` error guards, live-session state stability across overlay toggles, resource cleanup registry, direction label/arrow consistency & `diagonal_sector_deg`, frame-based stale pruning & short/long gap handling, `TrackingConfig` validation & respected `track_high_thresh`, bounded analytics memory, class voting, tentative track grace, Joseph-form Kalman stability, and model filename traversal guard.
- **`tests/test_security.py`**: Upload extension allowlist validation (including `None` vs explicitly empty allowlists and unexpected inputs), UUID-based path confinement against traversal attacks, collision-resistant upload identity, safe temporary-directory cleanup guards, display-name sanitization, and HTML escaping across header, KPI card, and activity-item builders.
- **`tests/test_direction.py`**: All 8 movement directions (`Right`, `Left`, `Up`, `Down`, `Upper-Left`, `Upper-Right`, `Lower-Left`, `Lower-Right`) on synthetic coordinate sequences, stationary classification under bounding-box jitter, single-frame spike rejection, and moving-to-stationary transitions.
- **`tests/test_tracker.py`**: Simultaneous multi-object tracking, tracking ID stability, multi-frame temporary occlusion recovery, ByteTrack Stage-2 low-confidence association, and bounded trajectory history.
- **`tests/test_counting.py`**: Horizontal & vertical line crossings (`A->B` and `B->A`), directional filtering, and duplicate counting prevention during line-boundary oscillation.
- **`tests/test_detection.py`**: Real YOLO11n inference on CPU fallback and NVIDIA CUDA FP16 GPU, COCO class filtering, full video file processing to MP4, and CSV analytics export validation.

---

## 16. Performance Benchmarks

Measured directly on the target laptop (**Windows 11 Home · Intel Core i7-13620H · NVIDIA GeForce RTX 4050 Laptop GPU 6 GB VRAM · Driver 546.18 / CUDA 12.3 · 16 GB RAM**) running the **complete end-to-end pipeline** (video decode + YOLO11n inference + ByteTrack + Direction Engine + Virtual Counting Lines + OpenCV HUD annotation) over 120 frames at `960×540`:

| Compute Mode | Resolution | End-to-End FPS | Avg Frame Latency | Peak GPU VRAM |
| --- | --- | --- | --- | --- |
| **RTX 4050 CUDA (FP16)** | `480 px` | **40.7 FPS** | **18.15 ms** | **53.6 MB** |
| **RTX 4050 CUDA (FP16)** | `640 px` | **38.8 FPS** | **19.57 ms** | **54.3 MB** |
| **RTX 4050 CUDA (FP32)** | `640 px` | **40.4 FPS** | **16.98 ms** | **77.2 MB** |
| **Intel i7-13620H (CPU Fallback)** | `640 px` | **20.1 FPS** | **45.88 ms** | **0.0 MB** |

*Notes: FP16 reduces peak VRAM allocation by ~30% vs. FP32 (54.3 MB vs. 77.2 MB). Inside the Streamlit browser UI, interactive JPEG frame rendering and MP4 disk encoding add display overhead (~19–22 FPS observed during live browser video analysis preview), while the underlying inference pipeline sustains ~39–41 FPS.*

---

## 17. Known Limitations

- **2D Image-Plane Movement**: Direction is calculated in 2D image coordinates (`+x` right, `+y` down) without camera calibration or 3D homography; perspective distortion on steep overhead or roadside cameras can curve apparent trajectories.
- **Severe Prolonged Occlusions**: Objects fully occluded longer than `track_buffer` frames (default 30 frames) are retired and receive a new track ID upon reappearance, since pure motion-based ByteTrack does not use deep Re-ID appearance embeddings.
- **Camera Motion**: Direction classification assumes a mostly stationary camera. Panning or handheld shaky cameras introduce global background motion into object displacement vectors.
- **Streamlit Live Loop**: Live webcam rendering in Streamlit refreshes frames through server-to-browser image updates rather than WebRTC, which limits browser display smoothness compared to native OpenCV windows on high-FPS cameras.

---

## 18. Future Development

- **Camera Homography & Speed Estimation**: Real-world speed (km/h or m/s) via 4-point ground-plane perspective calibration.
- **Optional Deep Appearance Re-ID**: Lightweight OSNet embeddings for re-identifying objects after long-duration occlusions.
- **Polygon ROI Zones & Dwell Time**: Multi-point polygonal regions of interest for queue/loitering analytics.
- **TensorRT / ONNX Export**: One-click TensorRT engine export for RTX GPUs to push inference latency below 5 ms.
- **WebRTC Live Streaming**: Low-latency browser video streaming via `streamlit-webrtc` for multi-camera deployments.

---

## 19. License and Acknowledgements

This project is released under the **MIT License** — see [LICENSE](LICENSE) for full details.

### Acknowledgements
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) for pretrained YOLO11 / YOLOv8 models.
- [ByteTrack](https://arxiv.org/abs/2110.06864) (Zhang et al., ECCV 2022) for the two-stage multi-object association methodology.
- [PyTorch](https://pytorch.org/), [OpenCV](https://opencv.org/), [Streamlit](https://streamlit.io/), and [Plotly](https://plotly.com/python/) open-source communities.
