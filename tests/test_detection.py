"""Integration tests for YOLO detection (GPU + CPU), video pipeline, and CSV analytics export."""

from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd
import pytest
import torch

from config import AppConfig, DetectionConfig
from detector import ObjectDetector
from utils.sample_generator import _find_ultralytics_asset, generate_demo_video
from video_processor import VideoPipeline


def _load_real_test_frame():
    bus_path = _find_ultralytics_asset("bus.jpg")
    assert bus_path is not None and bus_path.exists(), "Ultralytics bundled bus.jpg asset missing"
    frame = cv2.imread(str(bus_path))
    assert frame is not None
    return frame


def test_detector_cpu_inference_and_class_filtering() -> None:
    """Verify YOLO detection works cleanly on CPU fallback and respects class filters."""
    frame = _load_real_test_frame()

    det_cfg = DetectionConfig(
        model_name="yolo11n.pt",
        confidence=0.30,
        image_size=480,
        device_preference="cpu",
        use_fp16=False,
        selected_classes=["person", "bus"],
    )
    detector = ObjectDetector(det_cfg)
    assert detector.device == "cpu"

    detections = detector.detect(frame)
    classes_found = {d.class_name for d in detections}
    assert "person" in classes_found
    assert "bus" in classes_found
    assert all(d.class_name in {"person", "bus"} for d in detections)

    # Filter strictly to 'person' and confirm 'bus' is excluded
    det_cfg.selected_classes = ["person"]
    detector.update_config(det_cfg)
    person_only = detector.detect(frame)
    assert len(person_only) >= 1
    assert all(d.class_name == "person" for d in person_only)
    detector.release()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available on this host")
def test_detector_cuda_gpu_fp16_execution() -> None:
    """Verify automatic NVIDIA CUDA GPU acceleration with FP16 half-precision inference."""
    frame = _load_real_test_frame()

    det_cfg = DetectionConfig(
        model_name="yolo11n.pt",
        confidence=0.30,
        image_size=640,
        device_preference="auto",
        use_fp16=True,
        selected_classes=["person", "bus"],
    )
    detector = ObjectDetector(det_cfg)
    assert detector.device.startswith("cuda")
    assert detector.use_fp16 is True

    detections = detector.detect(frame)
    assert len(detections) >= 2
    detector.release()


def test_end_to_end_video_processing_and_csv_export(tmp_path: Path) -> None:
    """Run the full detection -> ByteTrack -> direction -> counting -> CSV export video pipeline."""
    demo_video = generate_demo_video(
        output_path=tmp_path / "test_demo.mp4",
        width=640,
        height=360,
        fps=20,
        num_frames=40,
    )
    assert demo_video.exists()

    cfg = AppConfig()
    cfg.detection.image_size = 480
    cfg.detection.confidence = 0.25
    cfg.counting_lines[0].enabled = True
    cfg.counting_lines[1].enabled = True

    pipeline = VideoPipeline(cfg)
    out_video = tmp_path / "annotated_out.mp4"
    summary = pipeline.process_video_file(demo_video, output_video_path=out_video)

    assert summary.completed is True
    assert summary.total_frames_processed == 40
    assert summary.unique_objects >= 2
    assert out_video.exists() and out_video.stat().st_size > 10_000

    # Verify CSV exports
    tracks_csv = pipeline.analytics.export_csv(tmp_path / "tracks.csv", kind="tracks")
    timeline_csv = pipeline.analytics.export_csv(tmp_path / "timeline.csv", kind="timeline")
    crossings_csv = pipeline.analytics.export_csv(tmp_path / "crossings.csv", kind="crossings")

    df_tracks = pd.read_csv(tracks_csv)
    df_timeline = pd.read_csv(timeline_csv)
    assert len(df_tracks) >= 2
    assert len(df_timeline) == 40
    assert {"track_id", "class_name", "dominant_direction"}.issubset(df_tracks.columns)
    assert {"frame_index", "active_objects", "fps"}.issubset(df_timeline.columns)
    assert crossings_csv.exists()

    pipeline.detector.release()
