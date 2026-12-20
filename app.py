"""AI Object Detection & Direction Tracking System — Professional Streamlit Dashboard."""

from __future__ import annotations

import copy
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import (
    AVAILABLE_MODELS,
    CATEGORY_PRESETS,
    COCO_CLASSES,
    OUTPUTS_DIR,
    SAMPLE_VIDEOS_DIR,
    SUPPORTED_IMAGE_SIZES,
    AppConfig,
    CountingLineConfig,
    ensure_directories,
)
from direction import ALL_DIRECTIONS, SHORT_DIRECTION_LABELS
from utils.camera import CameraStream, list_available_cameras
from utils.performance import (
    clear_gpu_memory,
    get_runtime_memory_stats,
    get_system_capabilities,
)
from utils.sample_generator import generate_demo_video
from video_processor import VideoPipeline, _SafeVideoWriter

# ---------------------------------------------------------------------------
# Page Setup & Custom Dark Dashboard Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Object Detection & Direction Tracking",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at top right, #111c33 0%, #0b1120 48%, #070b14 100%);
        color: #f8fafc;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #0b1120 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.14);
        min-width: 240px !important;
        max-width: 260px !important;
    }

    .block-container {
        padding-top: 1.4rem !important;
        padding-left: 1.75rem !important;
        padding-right: 1.75rem !important;
        max-width: 100% !important;
    }

    .brand-card {
        background: linear-gradient(135deg, rgba(6, 182, 212, 0.16), rgba(16, 185, 129, 0.08));
        border: 1px solid rgba(6, 182, 212, 0.30);
        border-radius: 14px;
        padding: 16px 14px;
        margin-bottom: 18px;
    }
    .brand-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #f8fafc;
        letter-spacing: -0.01em;
        margin: 0;
    }
    .brand-sub {
        font-size: 0.78rem;
        color: #94a3b8;
        margin-top: 4px;
    }

    .hero-header {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(17, 24, 39, 0.85));
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-desc {
        font-size: 0.88rem;
        color: #94a3b8;
        margin-top: 4px;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
    }
    .pill-gpu {
        background: rgba(16, 185, 129, 0.16);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.38);
    }
    .pill-cpu {
        background: rgba(245, 158, 11, 0.16);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.38);
    }
    .pill-active {
        background: rgba(6, 182, 212, 0.16);
        color: #22d3ee;
        border: 1px solid rgba(6, 182, 212, 0.38);
    }

    .kpi-card {
        background: rgba(15, 23, 42, 0.82);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 14px;
        padding: 16px 18px;
        margin-bottom: 12px;
        transition: border-color 0.2s ease;
    }
    .kpi-card:hover {
        border-color: rgba(6, 182, 212, 0.45);
    }
    .kpi-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #f8fafc;
        font-family: 'JetBrains Mono', monospace;
        margin-top: 6px;
    }
    .kpi-sub {
        font-size: 0.76rem;
        color: #64748b;
        margin-top: 4px;
    }

    .section-card {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 16px;
    }

    .activity-item {
        background: rgba(30, 41, 59, 0.55);
        border-left: 3px solid #06b6d4;
        border-radius: 6px;
        padding: 8px 12px;
        margin-bottom: 8px;
        font-size: 0.84rem;
    }
    .activity-crossing {
        border-left-color: #10b981;
    }
    .activity-meta {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        color: #94a3b8;
    }

    div[data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_TEMPLATE = "plotly_dark"
PLOTLY_LAYOUT_BASE = dict(
    paper_bgcolor="rgba(15, 23, 42, 0.0)",
    plot_bgcolor="rgba(15, 23, 42, 0.45)",
    font=dict(family="Inter, sans-serif", color="#e2e8f0", size=12),
    margin=dict(l=28, r=20, t=38, b=32),
)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def _init_session_state() -> None:
    ensure_directories()
    if "config" not in st.session_state:
        st.session_state.config = AppConfig()
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = None
    if "status_text" not in st.session_state:
        st.session_state.status_text = "Standby — Ready"
    if "live_running" not in st.session_state:
        st.session_state.live_running = False
    if "cameras_cache" not in st.session_state:
        st.session_state.cameras_cache = None

    # Video Analysis stateful controls (supports genuine Pause / Resume / Replay)
    video_defaults = {
        "video_input_path": None,
        "video_output_path": None,
        "video_source_fps": 24.0,
        "video_total_frames": 0,
        "video_width": 0,
        "video_height": 0,
        "video_cursor": 0,
        "video_state": "idle",  # "idle" | "running" | "paused" | "completed"
        "video_last_frame_rgb": None,
        "video_replay_key": 0,
        "video_temp_dir": None,
        "video_writer": None,
        "video_source_name": None,
    }
    for key, val in video_defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def get_pipeline() -> VideoPipeline:
    """Lazy-initialize and cache the AI VideoPipeline inside session state."""
    if st.session_state.pipeline is None:
        with st.spinner("Loading YOLO AI engine and initializing compute device..."):
            st.session_state.pipeline = VideoPipeline(st.session_state.config)
    return st.session_state.pipeline


def _kpi_html(label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def _render_header(title: str, subtitle: str) -> None:
    caps = get_system_capabilities()
    pipeline: Optional[VideoPipeline] = st.session_state.pipeline
    if pipeline is not None:
        dev_label = pipeline.detector.device_label
        is_gpu = pipeline.detector.device.startswith("cuda")
    else:
        is_gpu = caps.cuda_available
        dev_label = (
            f"GPU Ready: {caps.cuda_device_name}"
            if caps.cuda_available
            else "CPU Mode"
        )

    pill_cls = "pill-gpu" if is_gpu else "pill-cpu"
    st.markdown(
        f"""
        <div class="hero-header">
            <div>
                <div class="hero-title">{title}</div>
                <div class="hero-desc">{subtitle}</div>
            </div>
            <div style="display:flex; gap:10px; flex-wrap:wrap;">
                <span class="status-pill {pill_cls}">● {dev_label}</span>
                <span class="status-pill pill-active">◉ {st.session_state.status_text}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _close_video_writer() -> None:
    writer = st.session_state.get("video_writer")
    if writer is not None:
        try:
            writer.close()
        finally:
            st.session_state.video_writer = None


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
def render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-card">
                <div class="brand-title">🎯 VisionTrack AI</div>
                <div class="brand-sub">Object Detection & Movement Direction System</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=[
                "Overview",
                "Live Detection",
                "Video Analysis",
                "Analytics",
                "Settings",
            ],
            index=0,
            label_visibility="collapsed",
        )

        st.markdown("---")
        caps = get_system_capabilities()
        mem = get_runtime_memory_stats()
        cfg: AppConfig = st.session_state.config

        st.caption("SYSTEM TELEMETRY")
        st.markdown(f"**Model:** `{cfg.detection.model_name}`")
        st.markdown(f"**Resolution:** `{cfg.detection.image_size}px` | **Conf:** `{cfg.detection.confidence:.2f}`")
        if caps.cuda_available:
            st.markdown(
                f"**GPU:** `{caps.cuda_device_name}`  \n"
                f"**VRAM:** `{mem['vram_allocated_mb']:.0f} / {caps.cuda_vram_total_mb:.0f} MB` (CUDA {caps.cuda_version})"
            )
        else:
            st.markdown("**Compute:** `CPU Fallback`")
        st.markdown(f"**RAM:** `{mem['ram_used_gb']:.1f} / {mem['ram_total_gb']:.1f} GB` ({mem['ram_percent']:.0f}%)")

        st.markdown("---")
        if st.button("Reset Session Analytics", use_container_width=True):
            if st.session_state.pipeline is not None:
                st.session_state.pipeline.reset_session()
            st.session_state.status_text = "Session Reset"
            st.toast("Tracking and analytics session reset.")
            st.rerun()

    return page


# ---------------------------------------------------------------------------
# PAGE 1: OVERVIEW
# ---------------------------------------------------------------------------
def page_overview() -> None:
    _render_header(
        "Mission Control Overview",
        "Real-time multi-object detection, ByteTrack ID tracking, 8-way movement direction & virtual line analytics.",
    )

    pipeline: Optional[VideoPipeline] = st.session_state.pipeline
    caps = get_system_capabilities()
    snap = pipeline.analytics.latest_snapshot if pipeline else None

    unique_total = snap.unique_objects if snap else 0
    active_total = snap.active_objects if snap else 0
    total_dets = pipeline.analytics.total_detections if pipeline else 0
    fps_val = f"{snap.fps:.1f}" if snap else "0.0"
    people_val = f"{snap.active_people} / {snap.unique_people}" if snap else "0 / 0"
    vehicle_val = f"{snap.active_vehicles} / {snap.unique_vehicles}" if snap else "0 / 0"
    dev_short = (
        "RTX CUDA" if (pipeline and pipeline.detector.device.startswith("cuda")) or caps.cuda_available else "CPU"
    )
    dev_sub = pipeline.detector.device_label if pipeline else (
        f"{caps.cuda_device_name} (CUDA {caps.cuda_version})" if caps.cuda_available else "CPU Fallback"
    )

    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        st.markdown(_kpi_html("Unique Tracked", str(unique_total), f"{active_total} active now"), unsafe_allow_html=True)
    with r1c2:
        st.markdown(_kpi_html("Total Detections", str(total_dets), "Cumulative box hits"), unsafe_allow_html=True)
    with r1c3:
        st.markdown(_kpi_html("Processing FPS", fps_val, "Real-time throughput"), unsafe_allow_html=True)

    r2c1, r2c2, r2c3 = st.columns(3)
    with r2c1:
        st.markdown(_kpi_html("People", people_val, "Active / Unique"), unsafe_allow_html=True)
    with r2c2:
        st.markdown(_kpi_html("Vehicles", vehicle_val, "Active / Unique"), unsafe_allow_html=True)
    with r2c3:
        st.markdown(_kpi_html("Compute Engine", dev_short, dev_sub[:38]), unsafe_allow_html=True)

    st.markdown("### Movement Direction Summary")
    d1, d2, d3, d4, d5 = st.columns(5)
    with d1:
        st.metric("⬅ Moving Left", snap.moving_left if snap else 0)
    with d2:
        st.metric("➡ Moving Right", snap.moving_right if snap else 0)
    with d3:
        st.metric("⬆ Moving Up", snap.moving_up if snap else 0)
    with d4:
        st.metric("⬇ Moving Down", snap.moving_down if snap else 0)
    with d5:
        st.metric("● Stationary", snap.stationary if snap else 0)

    left_col, right_col = st.columns([1.45, 1.0])
    with left_col:
        st.markdown("### Cumulative Direction Breakdown")
        if pipeline and sum(pipeline.analytics.get_direction_distribution(True).values()) > 0:
            dir_dist = pipeline.analytics.get_direction_distribution(cumulative=True)
            df_dir = pd.DataFrame(
                {
                    "Direction": [SHORT_DIRECTION_LABELS[k] for k in ALL_DIRECTIONS],
                    "Observations": [dir_dist[k] for k in ALL_DIRECTIONS],
                }
            )
            fig = px.bar(
                df_dir,
                x="Direction",
                y="Observations",
                color="Observations",
                color_continuous_scale=["#0e7490", "#06b6d4", "#10b981"],
                template=PLOTLY_TEMPLATE,
            )
            fig.update_layout(**PLOTLY_LAYOUT_BASE, height=310, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(
                "No tracking telemetry recorded yet. Start a webcam session on **Live Detection** or "
                "analyze a clip on **Video Analysis** (you can also load the built-in offline demo video)."
            )

    with right_col:
        st.markdown("### Recent Activity")
        events = pipeline.analytics.recent_activity[:10] if pipeline else []
        if events:
            for item in events:
                cls_extra = "activity-crossing" if item.event_type == "LINE_CROSSING" else ""
                st.markdown(
                    f'<div class="activity-item {cls_extra}">'
                    f'<div class="activity-meta">Frame {item.frame_index} · {item.timestamp_sec:.2f}s · {item.event_type}</div>'
                    f'<div>{item.message}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                '<div class="section-card" style="color:#94a3b8;">'
                "Activity feed will populate automatically as tracked objects enter the scene "
                "or cross virtual counting lines."
                "</div>",
                unsafe_allow_html=True,
            )

    # Quick launch callout
    if pipeline is None:
        if st.button("Initialize AI Engine Now", type="primary"):
            get_pipeline()
            st.session_state.status_text = "AI Engine Loaded"
            st.rerun()


# ---------------------------------------------------------------------------
# PAGE 2: LIVE DETECTION
# ---------------------------------------------------------------------------
def page_live_detection() -> None:
    _render_header(
        "Live Webcam Detection & Direction Tracking",
        "Real-time GPU-accelerated YOLO detection, ByteTrack IDs, movement trajectories, and directional vectors.",
    )

    cfg: AppConfig = st.session_state.config

    ctrl_col, feed_col = st.columns([1, 2.4])
    with ctrl_col:
        st.markdown("#### Camera Controls")
        if st.button("Scan Webcams", use_container_width=True):
            with st.spinner("Probing local cameras..."):
                st.session_state.cameras_cache = list_available_cameras(max_index=4)

        cameras = st.session_state.cameras_cache
        if cameras is None:
            cameras = list_available_cameras(max_index=3)
            st.session_state.cameras_cache = cameras

        if cameras:
            cam_options = {c.label: c.index for c in cameras}
            selected_label = st.selectbox("Select Camera", list(cam_options.keys()))
            cfg.camera.camera_index = cam_options[selected_label]
        else:
            st.warning("No active webcam detected. You can specify an index manually or use Video Analysis.")
            cfg.camera.camera_index = int(
                st.number_input("Camera Index", min_value=0, max_value=8, value=cfg.camera.camera_index)
            )

        b1, b2 = st.columns(2)
        with b1:
            start_btn = st.button("▶ Start Camera", type="primary", use_container_width=True)
        with b2:
            stop_btn = st.button("■ Stop Camera", use_container_width=True)

        if start_btn:
            st.session_state.live_running = True
            st.session_state.status_text = "Live Webcam Active"
        if stop_btn:
            st.session_state.live_running = False
            st.session_state.status_text = "Camera Stopped"

        st.markdown("#### Overlay Options")
        cfg.visualization.show_boxes = st.checkbox("Bounding Boxes & IDs", value=cfg.visualization.show_boxes)
        cfg.visualization.show_trajectories = st.checkbox(
            "Movement Trajectories", value=cfg.visualization.show_trajectories
        )
        cfg.visualization.show_direction_arrows = st.checkbox(
            "Direction Arrows", value=cfg.visualization.show_direction_arrows
        )
        cfg.visualization.show_center_coords = st.checkbox(
            "Center Coordinates", value=cfg.visualization.show_center_coords
        )
        cfg.visualization.show_counting_lines = st.checkbox(
            "Virtual Counting Lines", value=cfg.visualization.show_counting_lines
        )

        metrics_placeholder = st.empty()

    with feed_col:
        frame_placeholder = st.empty()
        if not st.session_state.live_running:
            frame_placeholder.info(
                "Click **Start Camera** to begin real-time detection and movement direction tracking."
            )
            return

    pipeline = get_pipeline()
    pipeline.apply_config(cfg)
    pipeline.reset_session()

    stream = CameraStream(
        camera_index=cfg.camera.camera_index,
        width=cfg.camera.width,
        height=cfg.camera.height,
        fps=cfg.camera.fps,
    )
    if not stream.open():
        st.session_state.live_running = False
        st.session_state.status_text = "Camera Error"
        frame_placeholder.error(
            f"Unable to open camera index {cfg.camera.camera_index}. "
            "Verify that your webcam is connected and not in use by another application."
        )
        return

    try:
        t_start = time.perf_counter()
        frame_idx = 0
        while st.session_state.live_running:
            ok, frame = stream.read()
            if not ok or frame is None:
                frame_placeholder.warning("Camera stream ended or returned an empty frame.")
                break

            frame_idx += 1
            elapsed = time.perf_counter() - t_start
            result = pipeline.process_frame(
                frame=frame,
                frame_index=frame_idx,
                timestamp_sec=elapsed,
                annotate=True,
                annotate_in_place=True,
            )

            rgb = cv2.cvtColor(result.annotated_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb, channels="RGB", use_container_width=True)

            snap = result.snapshot
            with metrics_placeholder.container():
                st.markdown("#### Live Telemetry")
                m1, m2 = st.columns(2)
                m1.metric("FPS", f"{snap.fps:.1f}")
                m2.metric("Active / Unique", f"{snap.active_objects} / {snap.unique_objects}")
                m3, m4 = st.columns(2)
                m3.metric("People / Vehicles", f"{snap.active_people} / {snap.active_vehicles}")
                m4.metric("Line Crossings", pipeline.counting.total_crossings)
                st.caption(
                    f"L:{snap.moving_left} · R:{snap.moving_right} · "
                    f"U:{snap.moving_up} · D:{snap.moving_down} · Static:{snap.stationary}"
                )
    finally:
        stream.release()


# ---------------------------------------------------------------------------
# PAGE 3: VIDEO ANALYSIS
# ---------------------------------------------------------------------------
def _load_video_source(video_path: Path, source_name: str) -> None:
    _close_video_writer()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        st.error(f"Could not open video file: {source_name}")
        return
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 24.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    ok, first_frame = cap.read()
    cap.release()

    st.session_state.video_input_path = str(video_path)
    st.session_state.video_source_name = source_name
    st.session_state.video_source_fps = fps
    st.session_state.video_total_frames = total
    st.session_state.video_width = w
    st.session_state.video_height = h
    st.session_state.video_cursor = 0
    st.session_state.video_state = "idle"
    st.session_state.video_output_path = None
    st.session_state.video_last_frame_rgb = (
        cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB) if ok and first_frame is not None else None
    )
    st.session_state.status_text = f"Loaded {source_name}"


def page_video_analysis() -> None:
    _render_header(
        "Video Analysis & Export Studio",
        "Upload videos, run frame-by-frame tracking with pause/resume/replay, and export annotated MP4 & CSV analytics.",
    )

    cfg: AppConfig = st.session_state.config

    up_col, demo_col = st.columns([2.2, 1.0])
    with up_col:
        uploaded = st.file_uploader(
            "Upload Video (MP4, AVI, MOV, MKV, WEBM)",
            type=["mp4", "avi", "mov", "mkv", "webm"],
        )
        if uploaded is not None and uploaded.name != st.session_state.video_source_name:
            tmp_dir = Path(tempfile.mkdtemp(prefix="visiontrack_"))
            in_path = tmp_dir / uploaded.name
            in_path.write_bytes(uploaded.getbuffer())
            st.session_state.video_temp_dir = str(tmp_dir)
            _load_video_source(in_path, uploaded.name)

    with demo_col:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        if st.button("🎬 Load Offline Demo Video", use_container_width=True):
            with st.spinner("Generating offline demo video..."):
                demo_path = generate_demo_video(SAMPLE_VIDEOS_DIR / "demo_traffic.mp4")
            _load_video_source(demo_path, demo_path.name)
            st.rerun()

    if not st.session_state.video_input_path:
        st.info("Upload a video file above or click **Load Offline Demo Video** to test the full pipeline.")
        return

    # Metadata bar
    st.caption(
        f"Source: `{st.session_state.video_source_name}` | "
        f"Resolution: `{st.session_state.video_width}x{st.session_state.video_height}` | "
        f"Source FPS: `{st.session_state.video_source_fps:.1f}` | "
        f"Frames: `{st.session_state.video_total_frames}` | "
        f"State: `{st.session_state.video_state.upper()}`"
    )

    # Action Controls: Process / Pause / Resume / Reset / Replay
    b1, b2, b3, b4, b5 = st.columns(5)
    state = st.session_state.video_state
    with b1:
        start_clicked = st.button(
            "▶ Process Video",
            type="primary",
            disabled=(state == "running"),
            use_container_width=True,
        )
    with b2:
        pause_clicked = st.button(
            "⏸ Pause",
            disabled=(state != "running"),
            use_container_width=True,
        )
    with b3:
        resume_clicked = st.button(
            "⏯ Resume",
            disabled=(state != "paused"),
            use_container_width=True,
        )
    with b4:
        replay_clicked = st.button(
            "🔁 Replay Video",
            disabled=(not st.session_state.video_output_path),
            use_container_width=True,
        )
    with b5:
        reset_clicked = st.button("↺ Reset", use_container_width=True)

    if start_clicked:
        _close_video_writer()
        pipeline = get_pipeline()
        pipeline.apply_config(cfg)
        pipeline.reset_session()
        ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = OUTPUTS_DIR / f"processed_{ts_tag}.mp4"
        st.session_state.video_output_path = str(out_path)
        st.session_state.video_writer = _SafeVideoWriter(
            out_path,
            st.session_state.video_source_fps,
            st.session_state.video_width,
            st.session_state.video_height,
        )
        st.session_state.video_cursor = 0
        st.session_state.video_state = "running"
        st.session_state.status_text = "Processing Video..."
        st.rerun()

    if pause_clicked:
        st.session_state.video_state = "paused"
        st.session_state.status_text = f"Paused at frame {st.session_state.video_cursor}"
        st.rerun()

    if resume_clicked:
        st.session_state.video_state = "running"
        st.session_state.status_text = "Resuming Video..."
        st.rerun()

    if replay_clicked:
        st.session_state.video_replay_key += 1

    if reset_clicked:
        _close_video_writer()
        if st.session_state.pipeline is not None:
            st.session_state.pipeline.reset_session()
        _load_video_source(Path(st.session_state.video_input_path), st.session_state.video_source_name)
        st.rerun()

    # Progress & Preview layout
    total_frames = max(1, int(st.session_state.video_total_frames))
    progress_bar = st.progress(min(1.0, st.session_state.video_cursor / total_frames))

    vis_col, side_col = st.columns([2.2, 1.0])
    preview_box = vis_col.empty()
    stats_box = side_col.empty()

    # Incremental chunk processing so Pause button remains responsive and exact
    if st.session_state.video_state == "running":
        pipeline = get_pipeline()
        pipeline.apply_config(cfg)
        cap = cv2.VideoCapture(st.session_state.video_input_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(st.session_state.video_cursor))
        writer: Optional[_SafeVideoWriter] = st.session_state.video_writer

        chunk_size = 15  # Process 15 frames per UI cycle for snappy pause/resume responsiveness
        finished = False
        frames_done_in_chunk = 0

        try:
            while frames_done_in_chunk < chunk_size:
                ok, frame = cap.read()
                if not ok or frame is None:
                    finished = True
                    break

                st.session_state.video_cursor += 1
                idx = st.session_state.video_cursor
                ts = idx / max(1.0, float(st.session_state.video_source_fps))

                result = pipeline.process_frame(
                    frame=frame,
                    frame_index=idx,
                    timestamp_sec=ts,
                    annotate=True,
                    annotate_in_place=True,
                )
                if writer is not None:
                    writer.write_bgr(result.annotated_frame)

                rgb = cv2.cvtColor(result.annotated_frame, cv2.COLOR_BGR2RGB)
                st.session_state.video_last_frame_rgb = rgb
                preview_box.image(rgb, channels="RGB", use_container_width=True)
                progress_bar.progress(min(1.0, idx / total_frames))

                snap = result.snapshot
                with stats_box.container():
                    st.markdown("#### Live Video Telemetry")
                    st.metric("Frame Progress", f"{idx} / {total_frames}")
                    st.metric("Processing FPS", f"{snap.fps:.1f}")
                    st.metric("Active / Unique Tracks", f"{snap.active_objects} / {snap.unique_objects}")
                    st.metric("Line Crossings", pipeline.counting.total_crossings)
                    st.markdown(
                        f"**Directions (Active)**  \n"
                        f"Left: `{snap.moving_left}` · Right: `{snap.moving_right}`  \n"
                        f"Up: `{snap.moving_up}` · Down: `{snap.moving_down}`  \n"
                        f"Stationary: `{snap.stationary}`"
                    )

                frames_done_in_chunk += 1
        finally:
            cap.release()

        if finished or st.session_state.video_cursor >= total_frames:
            _close_video_writer()
            st.session_state.video_state = "completed"
            st.session_state.status_text = "Video Analysis Completed"
        st.rerun()

    else:
        # Display paused frame or completed replayable MP4
        if st.session_state.video_state == "completed" and st.session_state.video_output_path:
            out_file = Path(st.session_state.video_output_path)
            if out_file.exists():
                with vis_col:
                    st.markdown("#### Processed Video Player (Replay Enabled)")
                    st.video(str(out_file), start_time=0)
            elif st.session_state.video_last_frame_rgb is not None:
                preview_box.image(st.session_state.video_last_frame_rgb, use_container_width=True)
        elif st.session_state.video_last_frame_rgb is not None:
            preview_box.image(st.session_state.video_last_frame_rgb, use_container_width=True)

        pipeline = st.session_state.pipeline
        with stats_box.container():
            st.markdown("#### Analysis Summary")
            if pipeline and pipeline.analytics.latest_snapshot:
                snap = pipeline.analytics.latest_snapshot
                st.metric("Unique Tracked Objects", snap.unique_objects)
                st.metric("Avg / Last FPS", f"{snap.fps:.1f}")
                st.metric("People / Vehicles (Unique)", f"{snap.unique_people} / {snap.unique_vehicles}")
                st.metric("Virtual Line Crossings", pipeline.counting.total_crossings)
                st.caption(f"Device: {snap.device_label}")
            else:
                st.info("Click **Process Video** to start AI detection and direction tracking.")

        # Downloads section when processed video or analytics exist
        if st.session_state.video_state in ("completed", "paused") and st.session_state.pipeline:
            st.markdown("---")
            st.markdown("#### Export Results")
            dl1, dl2, dl3 = st.columns(3)
            out_path_str = st.session_state.video_output_path
            with dl1:
                if (
                    st.session_state.video_state == "completed"
                    and out_path_str
                    and Path(out_path_str).exists()
                ):
                    st.download_button(
                        label="⬇ Processed Video (.mp4)",
                        data=Path(out_path_str).read_bytes(),
                        file_name=Path(out_path_str).name,
                        mime="video/mp4",
                        use_container_width=True,
                    )
                else:
                    st.button(
                        "Finish to Download Video",
                        disabled=True,
                        use_container_width=True,
                    )
            with dl2:
                tracks_df = st.session_state.pipeline.analytics.get_tracks_dataframe()
                st.download_button(
                    label="⬇ Tracked Objects (.csv)",
                    data=tracks_df.to_csv(index=False).encode("utf-8"),
                    file_name="tracked_objects_summary.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with dl3:
                timeline_df = st.session_state.pipeline.analytics.get_timeline_dataframe()
                st.download_button(
                    label="⬇ Frame Timeline (.csv)",
                    data=timeline_df.to_csv(index=False).encode("utf-8"),
                    file_name="frame_analytics_timeline.csv",
                    mime="text/csv",
                    use_container_width=True,
                )


# ---------------------------------------------------------------------------
# PAGE 4: ANALYTICS
# ---------------------------------------------------------------------------
def page_analytics() -> None:
    _render_header(
        "Real-Time Analytics & Movement Intelligence",
        "Interactive charts for object distributions, 8-way movement directions, virtual line counts, and CSV exports.",
    )

    pipeline: Optional[VideoPipeline] = st.session_state.pipeline
    if pipeline is None or pipeline.analytics.latest_snapshot is None:
        st.info(
            "No analytics data recorded yet. Run **Live Detection** or **Video Analysis** "
            "(including the one-click offline demo video) to populate charts and exportable tables."
        )
        return

    analytics = pipeline.analytics
    snap = analytics.latest_snapshot
    tracks_df = analytics.get_tracks_dataframe()
    timeline_df = analytics.get_timeline_dataframe()
    crossings_df = analytics.get_crossings_dataframe()

    # Top KPI row (spacious 4-column card layout to prevent label truncation)
    peak_active = int(timeline_df["active_objects"].max()) if not timeline_df.empty else 0
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(_kpi_html("Unique Tracked", str(snap.unique_objects), f"Peak concurrent: {peak_active}"), unsafe_allow_html=True)
    with k2:
        st.markdown(_kpi_html("Total Detections", str(analytics.total_detections), "Across processed frames"), unsafe_allow_html=True)
    with k3:
        st.markdown(_kpi_html("People / Vehicles", f"{snap.unique_people} / {snap.unique_vehicles}", "Unique classified IDs"), unsafe_allow_html=True)
    with k4:
        st.markdown(_kpi_html("Line Crossings", str(len(crossings_df)), "Deduplicated events"), unsafe_allow_html=True)

    # Row 1: Class distribution & 8-way Direction distribution
    r1_left, r1_right = st.columns(2)
    with r1_left:
        st.markdown("#### Object Classification Distribution")
        class_dist = analytics.get_class_distribution()
        if class_dist:
            df_cls = pd.DataFrame(
                {"Class": [k.title() for k in class_dist.keys()], "Unique Objects": list(class_dist.values())}
            )
            fig_cls = px.bar(
                df_cls,
                x="Unique Objects",
                y="Class",
                orientation="h",
                color="Unique Objects",
                color_continuous_scale=["#0284c7", "#06b6d4", "#10b981"],
                template=PLOTLY_TEMPLATE,
            )
            fig_cls.update_layout(**PLOTLY_LAYOUT_BASE, height=340, coloraxis_showscale=False)
            st.plotly_chart(fig_cls, use_container_width=True)

    with r1_right:
        st.markdown("#### 8-Way Movement Direction Distribution")
        dir_dist = analytics.get_direction_distribution(cumulative=True)
        # Compass polar chart ordered clockwise from 12 o'clock (Up -> Upper-Right -> Right -> ...)
        compass_order = [
            ("Moving Up", "Up"),
            ("Moving Upper-Right", "U-Right"),
            ("Moving Right", "Right"),
            ("Moving Lower-Right", "L-Right"),
            ("Moving Down", "Down"),
            ("Moving Lower-Left", "L-Left"),
            ("Moving Left", "Left"),
            ("Moving Upper-Left", "U-Left"),
        ]
        fig_polar = go.Figure(
            data=[
                go.Barpolar(
                    r=[dir_dist.get(label, 0) for label, _ in compass_order],
                    theta=[short for _, short in compass_order],
                    marker_color="#06b6d4",
                    marker_line_color="#0f172a",
                    marker_line_width=1.5,
                    opacity=0.88,
                )
            ]
        )
        polar_layout = dict(PLOTLY_LAYOUT_BASE)
        polar_layout["margin"] = dict(l=56, r=56, t=40, b=40)
        fig_polar.update_layout(
            **polar_layout,
            height=340,
            polar=dict(
                bgcolor="rgba(15, 23, 42, 0.55)",
                radialaxis=dict(gridcolor="rgba(148,163,184,0.18)"),
                angularaxis=dict(
                    direction="clockwise",
                    rotation=90,
                    gridcolor="rgba(148,163,184,0.18)",
                ),
            ),
        )
        st.plotly_chart(fig_polar, use_container_width=True)
        st.caption(f"Stationary frame observations: {dir_dist.get('Stationary', 0)}")

    # Row 2: Object count over time & Movement activity
    r2_left, r2_right = st.columns(2)
    with r2_left:
        st.markdown("#### Object Count Over Time")
        if not timeline_df.empty:
            fig_time = go.Figure()
            fig_time.add_trace(
                go.Scatter(
                    x=timeline_df["timestamp_sec"],
                    y=timeline_df["active_objects"],
                    name="Active Objects",
                    mode="lines",
                    line=dict(color="#22d3ee", width=2.5),
                    fill="tozeroy",
                    fillcolor="rgba(34, 211, 238, 0.14)",
                )
            )
            fig_time.add_trace(
                go.Scatter(
                    x=timeline_df["timestamp_sec"],
                    y=timeline_df["active_people"],
                    name="People",
                    mode="lines",
                    line=dict(color="#10b981", width=2),
                )
            )
            fig_time.add_trace(
                go.Scatter(
                    x=timeline_df["timestamp_sec"],
                    y=timeline_df["active_vehicles"],
                    name="Vehicles",
                    mode="lines",
                    line=dict(color="#fbbf24", width=2),
                )
            )
            fig_time.update_layout(
                **PLOTLY_LAYOUT_BASE,
                height=320,
                xaxis_title="Time (s)",
                yaxis_title="Count",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_time, use_container_width=True)

    with r2_right:
        st.markdown("#### Movement Activity (Moving vs Stationary)")
        if not timeline_df.empty:
            fig_act = go.Figure()
            fig_act.add_trace(
                go.Scatter(
                    x=timeline_df["timestamp_sec"],
                    y=timeline_df["moving_total"],
                    name="Moving Objects",
                    stackgroup="one",
                    line=dict(color="#10b981", width=2),
                )
            )
            fig_act.add_trace(
                go.Scatter(
                    x=timeline_df["timestamp_sec"],
                    y=timeline_df["stationary"],
                    name="Stationary Objects",
                    stackgroup="one",
                    line=dict(color="#64748b", width=2),
                )
            )
            fig_act.update_layout(
                **PLOTLY_LAYOUT_BASE,
                height=320,
                xaxis_title="Time (s)",
                yaxis_title="Objects",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_act, use_container_width=True)

    # Virtual Counting Line Statistics
    st.markdown("#### Virtual Counting Line Statistics")
    line_stats = analytics.line_stats
    if line_stats:
        cols = st.columns(max(1, len(line_stats)))
        for idx, stat in enumerate(line_stats.values()):
            with cols[idx]:
                st.markdown(
                    _kpi_html(
                        stat.name,
                        str(stat.total),
                        f"A→B: {stat.a_to_b} | B→A: {stat.b_to_a}",
                    ),
                    unsafe_allow_html=True,
                )
    if not crossings_df.empty:
        st.dataframe(crossings_df, use_container_width=True, height=190)

    # Movement History Table
    st.markdown("#### Tracked Object Movement History")
    if not tracks_df.empty:
        f1, f2 = st.columns(2)
        with f1:
            cls_filter = st.multiselect(
                "Filter by Class",
                options=sorted(tracks_df["class_name"].unique().tolist()),
                default=sorted(tracks_df["class_name"].unique().tolist()),
            )
        with f2:
            dir_filter = st.multiselect(
                "Filter by Dominant Direction",
                options=sorted(tracks_df["dominant_direction"].unique().tolist()),
                default=sorted(tracks_df["dominant_direction"].unique().tolist()),
            )
        filtered_df = tracks_df[
            tracks_df["class_name"].isin(cls_filter) & tracks_df["dominant_direction"].isin(dir_filter)
        ]
        st.dataframe(filtered_df, use_container_width=True, height=260)

    # CSV Exports
    st.markdown("#### Export Analytics (CSV)")
    e1, e2, e3 = st.columns(3)
    with e1:
        st.download_button(
            "⬇ Tracked Objects Summary CSV",
            data=tracks_df.to_csv(index=False).encode("utf-8"),
            file_name="tracked_objects.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with e2:
        st.download_button(
            "⬇ Time-Series Frame Metrics CSV",
            data=timeline_df.to_csv(index=False).encode("utf-8"),
            file_name="timeline_analytics.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with e3:
        st.download_button(
            "⬇ Counting Line Crossings CSV",
            data=crossings_df.to_csv(index=False).encode("utf-8"),
            file_name="counting_line_crossings.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# PAGE 5: SETTINGS
# ---------------------------------------------------------------------------
def page_settings() -> None:
    _render_header(
        "System Configuration & Tuning",
        "Tune YOLO detection, ByteTrack tracking, movement direction sensitivity, counting lines, and GPU optimization.",
    )

    cfg: AppConfig = copy.deepcopy(st.session_state.config)
    caps = get_system_capabilities()

    tab_det, tab_dir, tab_trk, tab_lines, tab_hw = st.tabs(
        [
            "AI Detection",
            "Direction Engine",
            "ByteTrack",
            "Counting Lines",
            "Hardware & Camera",
        ]
    )

    with tab_det:
        st.markdown("#### YOLO Model & Class Filtering")
        model_keys = list(AVAILABLE_MODELS.keys())
        cur_idx = model_keys.index(cfg.detection.model_name) if cfg.detection.model_name in model_keys else 0
        cfg.detection.model_name = st.selectbox(
            "Pretrained YOLO Model",
            options=model_keys,
            index=cur_idx,
            format_func=lambda k: f"{k} — {AVAILABLE_MODELS[k]}",
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            cfg.detection.confidence = st.slider(
                "Confidence Threshold", 0.10, 0.90, float(cfg.detection.confidence), 0.05
            )
        with c2:
            cfg.detection.iou_threshold = st.slider(
                "NMS IoU Threshold", 0.20, 0.85, float(cfg.detection.iou_threshold), 0.05
            )
        with c3:
            size_idx = (
                SUPPORTED_IMAGE_SIZES.index(cfg.detection.image_size)
                if cfg.detection.image_size in SUPPORTED_IMAGE_SIZES
                else 2
            )
            cfg.detection.image_size = st.select_slider(
                "Inference Resolution (px)", options=list(SUPPORTED_IMAGE_SIZES), value=SUPPORTED_IMAGE_SIZES[size_idx]
            )

        preset = st.selectbox("Quick Category Preset", ["Custom"] + list(CATEGORY_PRESETS.keys()))
        if preset != "Custom":
            cfg.detection.selected_classes = list(CATEGORY_PRESETS[preset])

        cfg.detection.selected_classes = st.multiselect(
            "Active Object Categories (COCO)",
            options=list(COCO_CLASSES.values()),
            default=cfg.detection.selected_classes,
        )

    with tab_dir:
        st.markdown("#### Movement Direction Sensitivity")
        st.info(
            "Direction is computed from smoothed center-coordinate trajectory displacement across consecutive "
            "frames — strictly distinguishing movement direction from object facing orientation."
        )
        d1, d2 = st.columns(2)
        with d1:
            cfg.direction.min_displacement_px = st.slider(
                "Movement Threshold (px / window)", 2.0, 30.0, float(cfg.direction.min_displacement_px), 0.5
            )
            cfg.direction.stationary_hysteresis_px = st.slider(
                "Stationary Hysteresis (px / window)", 1.0, 20.0, float(cfg.direction.stationary_hysteresis_px), 0.5
            )
            cfg.direction.ema_alpha = st.slider(
                "EMA Position Smoothing (alpha)", 0.10, 0.95, float(cfg.direction.ema_alpha), 0.05
            )
        with d2:
            cfg.direction.window_size = st.slider(
                "Displacement Window (frames)", 2, 15, int(cfg.direction.window_size), 1
            )
            cfg.direction.smoothing_frames = st.slider(
                "Direction Stability Votes (frames)", 1, 8, int(cfg.direction.smoothing_frames), 1
            )

    with tab_trk:
        st.markdown("#### ByteTrack Multi-Object Tracker")
        t1, t2 = st.columns(2)
        with t1:
            cfg.tracking.track_high_thresh = st.slider(
                "High-Confidence Threshold", 0.15, 0.85, float(cfg.tracking.track_high_thresh), 0.05
            )
            cfg.tracking.track_low_thresh = st.slider(
                "Low-Confidence Recovery Threshold", 0.05, 0.40, float(cfg.tracking.track_low_thresh), 0.02
            )
            cfg.tracking.match_thresh = st.slider(
                "Primary IoU Match Threshold", 0.10, 0.75, float(cfg.tracking.match_thresh), 0.05
            )
        with t2:
            cfg.tracking.track_buffer = st.slider(
                "Occlusion Persistence Buffer (frames)", 5, 90, int(cfg.tracking.track_buffer), 5
            )
            cfg.tracking.min_hits = st.slider(
                "Min Hits to Confirm ID", 1, 5, int(cfg.tracking.min_hits), 1
            )
            cfg.tracking.max_history = st.slider(
                "Trajectory Trail Length (points)", 10, 120, int(cfg.tracking.max_history), 5
            )

    with tab_lines:
        st.markdown("#### Virtual Counting Lines (Normalized Coordinates 0.0 – 1.0)")
        updated_lines: List[CountingLineConfig] = []
        for idx, line in enumerate(cfg.counting_lines):
            with st.expander(f"{line.name} ({'Enabled' if line.enabled else 'Disabled'})", expanded=(idx == 0)):
                lc1, lc2, lc3 = st.columns([1.2, 1.0, 1.0])
                enabled = lc1.checkbox("Enabled", value=line.enabled, key=f"line_en_{idx}")
                name = lc2.text_input("Line Name", value=line.name, key=f"line_name_{idx}")
                dir_filter = lc3.selectbox(
                    "Count Direction",
                    options=["any", "A->B", "B->A"],
                    index=["any", "A->B", "B->A"].index(line.direction_filter),
                    key=f"line_dir_{idx}",
                )
                p1, p2, p3, p4 = st.columns(4)
                sx = p1.slider("Start X", 0.0, 1.0, float(line.start_norm[0]), 0.02, key=f"sx_{idx}")
                sy = p2.slider("Start Y", 0.0, 1.0, float(line.start_norm[1]), 0.02, key=f"sy_{idx}")
                ex = p3.slider("End X", 0.0, 1.0, float(line.end_norm[0]), 0.02, key=f"ex_{idx}")
                ey = p4.slider("End Y", 0.0, 1.0, float(line.end_norm[1]), 0.02, key=f"ey_{idx}")
                updated_lines.append(
                    CountingLineConfig(
                        line_id=line.line_id,
                        name=name,
                        start_norm=(sx, sy),
                        end_norm=(ex, ey),
                        direction_filter=dir_filter,
                        enabled=enabled,
                        color_bgr=line.color_bgr,
                    )
                )
        cfg.counting_lines = updated_lines

    with tab_hw:
        st.markdown("#### GPU / CPU Acceleration & Camera")
        h1, h2 = st.columns(2)
        with h1:
            dev_opts = ["auto", "cuda", "cpu"]
            dev_idx = dev_opts.index(cfg.detection.device_preference) if cfg.detection.device_preference in dev_opts else 0
            cfg.detection.device_preference = st.selectbox(
                "Compute Device Selection",
                options=dev_opts,
                index=dev_idx,
                format_func=lambda x: {
                    "auto": "Auto (Prefer NVIDIA CUDA GPU)",
                    "cuda": "Force CUDA GPU (with safe CPU fallback)",
                    "cpu": "CPU Only",
                }[x],
            )
            cfg.detection.use_fp16 = st.checkbox(
                "Enable FP16 Half-Precision Inference (RTX Tensor Cores)",
                value=cfg.detection.use_fp16,
                disabled=not caps.fp16_supported,
            )
            if st.button("Clear GPU VRAM Cache"):
                clear_gpu_memory()
                st.success("CUDA memory cache released.")

        with h2:
            res_map = {"640x480": (640, 480), "1280x720 (HD)": (1280, 720), "1920x1080 (Full HD)": (1920, 1080)}
            cur_res = f"{cfg.camera.width}x{cfg.camera.height}"
            res_labels = list(res_map.keys())
            res_idx = next((i for i, k in enumerate(res_labels) if k.startswith(cur_res)), 1)
            picked = st.selectbox("Webcam Capture Resolution", res_labels, index=res_idx)
            cfg.camera.width, cfg.camera.height = res_map[picked]
            cfg.camera.fps = st.slider("Target Camera FPS", 15, 60, int(cfg.camera.fps), 5)

        st.markdown("#### Detected Host Hardware")
        st.json(
            {
                "os": caps.os_name,
                "logical_cpu_cores": caps.cpu_count,
                "system_ram_gb": caps.ram_total_gb,
                "cuda_available": caps.cuda_available,
                "gpu_name": caps.cuda_device_name,
                "vram_total_mb": caps.cuda_vram_total_mb,
                "cuda_runtime_version": caps.cuda_version,
                "fp16_tensor_core_support": caps.fp16_supported,
            }
        )

    st.markdown("---")
    a1, a2 = st.columns([1, 1])
    with a1:
        if st.button("💾 Apply & Save Settings", type="primary", use_container_width=True):
            st.session_state.config = cfg
            if st.session_state.pipeline is not None:
                with st.spinner("Applying updated AI configuration..."):
                    st.session_state.pipeline.apply_config(cfg)
            st.session_state.status_text = "Settings Applied"
            st.success("Configuration applied to all active engines.")
            st.rerun()
    with a2:
        if st.button("↺ Restore Default Settings", use_container_width=True):
            st.session_state.config = AppConfig()
            if st.session_state.pipeline is not None:
                st.session_state.pipeline.apply_config(st.session_state.config)
            st.success("Default settings restored.")
            st.rerun()


# ---------------------------------------------------------------------------
# Application Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    _init_session_state()
    selected_page = render_sidebar()

    if selected_page == "Overview":
        page_overview()
    elif selected_page == "Live Detection":
        page_live_detection()
    elif selected_page == "Video Analysis":
        page_video_analysis()
    elif selected_page == "Analytics":
        page_analytics()
    elif selected_page == "Settings":
        page_settings()


if __name__ == "__main__":
    main()
