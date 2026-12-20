"""Unified video & live-stream processing pipeline connecting detection, tracking, direction, counting, and analytics."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from analytics import AnalyticsEngine, FrameAnalyticsSnapshot
from config import AppConfig
from counting import CountingEngine, CrossingEvent
from detector import Detection, ObjectDetector
from direction import DirectionEstimator, DirectionState
from tracker import ByteTracker, TrackedObject
from utils.performance import FPSCounter
from utils.visualization import FrameVisualizer

logger = logging.getLogger(__name__)


@dataclass
class FrameResult:
    """Complete output of processing a single video or webcam frame."""

    frame_index: int
    timestamp_sec: float
    annotated_frame: np.ndarray
    detections: List[Detection]
    tracks: List[TrackedObject]
    directions: Dict[int, DirectionState]
    new_crossings: List[CrossingEvent]
    snapshot: FrameAnalyticsSnapshot


@dataclass
class VideoProcessSummary:
    """Summary metadata produced after finishing a video file analysis run."""

    input_path: Path
    output_video_path: Optional[Path]
    total_frames_processed: int
    source_fps: float
    avg_processing_fps: float
    unique_objects: int
    total_crossings: int
    device_label: str
    completed: bool


class _SafeVideoWriter:
    """Writes browser-playable H.264 MP4 via imageio-ffmpeg when available, with OpenCV fallback."""

    def __init__(self, output_path: Path, fps: float, width: int, height: int) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = max(1.0, float(fps))
        self.width = int(width)
        self.height = int(height)
        self._imageio_writer = None
        self._cv_writer = None

        try:
            import imageio.v2 as imageio

            self._imageio_writer = imageio.get_writer(
                str(self.output_path),
                fps=self.fps,
                codec="libx264",
                quality=7,
                pixelformat="yuv420p",
                macro_block_size=1,
            )
        except Exception as exc:
            logger.info("Falling back to OpenCV VideoWriter (%s).", exc)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(
                str(self.output_path), fourcc, self.fps, (self.width, self.height)
            )

    def write_bgr(self, frame_bgr: np.ndarray) -> None:
        if self._imageio_writer is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            self._imageio_writer.append_data(rgb)
        elif self._cv_writer is not None:
            self._cv_writer.write(frame_bgr)

    def close(self) -> None:
        if self._imageio_writer is not None:
            try:
                self._imageio_writer.close()
            finally:
                self._imageio_writer = None
        if self._cv_writer is not None:
            try:
                self._cv_writer.release()
            finally:
                self._cv_writer = None


class VideoPipeline:
    """End-to-end computer vision pipeline for both live camera streams and uploaded videos."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        detector: Optional[ObjectDetector] = None,
    ) -> None:
        self.config = config or AppConfig()
        self.detector = detector or ObjectDetector(self.config.detection)
        self.tracker = ByteTracker(self.config.tracking)
        self.direction = DirectionEstimator(self.config.direction)
        self.counting = CountingEngine(self.config.counting_lines)
        self.analytics = AnalyticsEngine()
        self.visualizer = FrameVisualizer(self.config.visualization)
        self.fps_counter = FPSCounter(window_size=30)
        self._frame_index = 0

    def reset_session(self) -> None:
        """Reset tracking, direction history, counting tallies, analytics, and FPS meter."""
        self.tracker.reset()
        self.direction.reset()
        self.counting.reset()
        self.analytics.reset()
        self.fps_counter.reset()
        self._frame_index = 0

    def apply_config(self, config: AppConfig) -> None:
        """Apply updated configuration to all sub-engines without dropping loaded weights needlessly."""
        self.config = config
        self.detector.update_config(config.detection)
        self.tracker.update_config(config.tracking)
        self.direction.update_config(config.direction)
        self.counting.update_lines(config.counting_lines)
        self.visualizer.update_config(config.visualization)

    def process_frame(
        self,
        frame: np.ndarray,
        frame_index: Optional[int] = None,
        timestamp_sec: Optional[float] = None,
        annotate: bool = True,
        annotate_in_place: bool = True,
    ) -> FrameResult:
        """Run detection -> ByteTrack -> direction -> counting -> analytics -> visualization."""
        t0 = self.fps_counter.start_frame()
        if frame_index is None:
            self._frame_index += 1
            frame_index = self._frame_index
        else:
            self._frame_index = frame_index

        if timestamp_sec is None:
            timestamp_sec = frame_index / max(1.0, float(self.config.camera.fps))

        h, w = frame.shape[:2]

        # Run YOLO with the lower of detection conf and ByteTrack low-score threshold so
        # Stage-2 low-confidence occlusion recovery receives candidates cleanly.
        yolo_conf = min(self.config.detection.confidence, self.config.tracking.track_low_thresh)
        raw_detections = self.detector.detect(frame, conf_override=yolo_conf)

        # Keep ByteTrack's high threshold aligned with the user's configured confidence threshold
        self.tracker.config.track_high_thresh = max(
            self.config.tracking.track_low_thresh + 0.05,
            self.config.detection.confidence,
        )
        tracks = self.tracker.update(raw_detections)

        directions: Dict[int, DirectionState] = {}
        new_crossings: List[CrossingEvent] = []

        for trk in tracks:
            d_state = self.direction.update(trk.track_id, trk.center)
            directions[trk.track_id] = d_state
            events = self.counting.update(
                track_id=trk.track_id,
                center=trk.center,
                class_name=trk.class_name,
                movement_direction=d_state.label,
                frame_width=w,
                frame_height=h,
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
            )
            if events:
                new_crossings.extend(events)

        if frame_index % 60 == 0:
            self.direction.prune_stale(t.track_id for t in tracks)

        current_fps = self.fps_counter.end_frame(t0)
        high_conf_count = sum(
            1 for d in raw_detections if d.confidence >= self.config.detection.confidence
        )
        snapshot = self.analytics.update(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            tracks=tracks,
            directions=directions,
            new_crossings=new_crossings,
            line_stats=self.counting.stats,
            fps=current_fps,
            device_label=self.detector.device_label,
            raw_detection_count=high_conf_count,
        )

        if annotate:
            annotated = self.visualizer.draw(
                frame=frame,
                tracks=tracks,
                directions=directions,
                counting_lines=self.counting.lines,
                line_stats=self.counting.stats,
                fps=current_fps,
                device_label=self.detector.device_label,
                in_place=annotate_in_place,
            )
        else:
            annotated = frame

        return FrameResult(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            annotated_frame=annotated,
            detections=raw_detections,
            tracks=tracks,
            directions=directions,
            new_crossings=new_crossings,
            snapshot=snapshot,
        )

    def process_video_file(
        self,
        input_path: Path,
        output_video_path: Optional[Path] = None,
        max_frames: Optional[int] = None,
        on_frame: Optional[Callable[[FrameResult, int, int], bool]] = None,
        reset: bool = True,
    ) -> VideoProcessSummary:
        """Process a video file frame-by-frame, optionally saving an annotated MP4.

        `on_frame(result, processed_count, total_frames)` may return False to stop early.
        """
        input_path = Path(input_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Video file not found: {input_path}")

        if reset:
            self.reset_session()

        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video file: {input_path}")

        source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if source_fps <= 1.0 or source_fps > 240.0:
            source_fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        writer: Optional[_SafeVideoWriter] = None
        if output_video_path is not None and width > 0 and height > 0:
            writer = _SafeVideoWriter(Path(output_video_path), source_fps, width, height)

        processed = 0
        completed = True
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                processed += 1
                timestamp_sec = processed / source_fps
                result = self.process_frame(
                    frame=frame,
                    frame_index=processed,
                    timestamp_sec=timestamp_sec,
                    annotate=True,
                    annotate_in_place=True,
                )
                if writer is not None:
                    writer.write_bgr(result.annotated_frame)

                if on_frame is not None:
                    should_continue = on_frame(result, processed, total_frames)
                    if should_continue is False:
                        completed = False
                        break

                if max_frames is not None and processed >= max_frames:
                    break
        finally:
            cap.release()
            if writer is not None:
                writer.close()

        return VideoProcessSummary(
            input_path=input_path,
            output_video_path=Path(output_video_path) if output_video_path else None,
            total_frames_processed=processed,
            source_fps=round(source_fps, 2),
            avg_processing_fps=round(self.fps_counter.fps, 2),
            unique_objects=self.analytics.unique_object_count,
            total_crossings=self.counting.total_crossings,
            device_label=self.detector.device_label,
            completed=completed,
        )
