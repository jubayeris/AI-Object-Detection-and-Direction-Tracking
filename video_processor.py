"""Unified video & live-stream processing pipeline connecting detection, tracking, direction, counting, and analytics."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from analytics import AnalyticsEngine, FrameAnalyticsSnapshot
from config import AppConfig
from counting import CountingEngine, CrossingEvent
from detector import Detection, ObjectDetector
from direction import DirectionEstimator, DirectionState
from tracker import ByteTracker, TrackedObject
from utils.performance import FPSCounter
from utils.session import register_resource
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


def _normalize_fps(raw_fps: float, fallback: float = 30.0) -> float:
    """Use fallback only for missing, non-finite, or non-positive FPS values."""
    if raw_fps is None or not math.isfinite(raw_fps) or raw_fps <= 0.0:
        return float(fallback)
    return float(raw_fps)


class ManagedVideoReader:
    """Persistent OpenCV video reader with frame-accurate seeking and reliable cleanup.

    Eliminates H.264/MP4 keyframe seek drift by keeping a single ``cv2.VideoCapture`` open
    across sequential chunk reads. When jumping to a different frame position, ``seek()``
    verifies the landed position and falls back to sequential ``grab()`` advancement if
    the codec snapped to an earlier keyframe.
    """

    def __init__(self, video_path: Path | str, default_fps: float = 30.0) -> None:
        self.video_path = Path(video_path)
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")

        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Unable to open video file: {self.video_path}")

        self._cap: Optional[cv2.VideoCapture] = cap
        self.source_fps: float = _normalize_fps(
            float(cap.get(cv2.CAP_PROP_FPS) or 0.0), fallback=default_fps
        )
        self.total_frames: int = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        self.width: int = max(0, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
        self.height: int = max(0, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
        self._cursor: int = 0  # 0-based index of the next frame to decode
        self._eof: bool = False
        register_resource(self)

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def eof(self) -> bool:
        return self._eof

    def timestamp_for_frame(self, frame_index: int) -> float:
        """Return consistent timestamp in seconds for a 1-based frame index."""
        return float(max(0, int(frame_index))) / self.source_fps

    def _reopen_at_zero(self) -> bool:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            cap.release()
            self._cap = None
            return False
        self._cap = cap
        self._cursor = 0
        self._eof = False
        return True

    def seek(self, target_frame: int) -> int:
        """Seek accurately to 0-based ``target_frame`` and return the achieved cursor index.

        When ``target_frame == self.cursor``, no codec seek is issued.
        """
        if not self.is_opened or self._cap is None:
            raise RuntimeError("Cannot seek on a closed ManagedVideoReader.")

        target = max(0, int(target_frame))
        if self.total_frames > 0:
            target = min(target, self.total_frames)

        if target == self._cursor and not (self._eof and target < self.total_frames):
            return self._cursor

        self._eof = False
        if target == 0:
            if not self._reopen_at_zero():
                raise RuntimeError(f"Failed to reopen video file: {self.video_path}")
            return 0

        # Backward seeks or unreliable GOP codecs often snap incorrectly; verify landed index.
        if target < self._cursor:
            if not self._reopen_at_zero():
                raise RuntimeError(f"Failed to reopen video file for backward seek: {self.video_path}")
            current = 0
        else:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(target))
            reported = int(round(self._cap.get(cv2.CAP_PROP_POS_FRAMES) or -1))
            if reported == target:
                self._cursor = target
                return target
            if reported < 0 or reported > target:
                if not self._reopen_at_zero():
                    raise RuntimeError(f"Failed to reopen video file during seek: {self.video_path}")
                current = 0
            else:
                current = reported

        # Advance frame-by-frame with grab() to guarantee exact landing on non-keyframes.
        while current < target:
            ok = self._cap.grab()
            if not ok:
                self._eof = True
                break
            current += 1

        self._cursor = current
        return self._cursor

    def read_next(self) -> Tuple[bool, Optional[np.ndarray], int, float]:
        """Read the next frame sequentially and return ``(ok, frame, frame_index_1based, timestamp_sec)``."""
        if not self.is_opened or self._cap is None or self._eof:
            return False, None, self._cursor, self.timestamp_for_frame(self._cursor)

        try:
            ok, frame = self._cap.read()
        except cv2.error as exc:
            logger.warning("OpenCV read error at frame %d: %s", self._cursor + 1, exc)
            self._eof = True
            raise RuntimeError(f"Video decode error at frame {self._cursor + 1}: {exc}") from exc

        if not ok or frame is None or frame.size == 0:
            self._eof = True
            return False, None, self._cursor, self.timestamp_for_frame(self._cursor)

        self._cursor += 1
        return True, frame, self._cursor, self.timestamp_for_frame(self._cursor)

    def read_frame_at(self, frame_pos_0based: int) -> Tuple[bool, Optional[np.ndarray]]:
        """Seek accurately to ``frame_pos_0based`` and decode that frame."""
        landed = self.seek(frame_pos_0based)
        if landed != max(0, int(frame_pos_0based)):
            return False, None
        ok, frame, _, _ = self.read_next()
        return ok, frame

    def close(self) -> None:
        """Idempotently release the underlying OpenCV capture handle."""
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None
                self._eof = True

    def __enter__(self) -> "ManagedVideoReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class _SafeVideoWriter:
    """Writes browser-playable H.264 MP4 via imageio-ffmpeg when available, with OpenCV fallback."""

    def __init__(self, output_path: Path, fps: float, width: int, height: int) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = _normalize_fps(float(fps), fallback=30.0)
        self.width = int(width)
        self.height = int(height)
        self._imageio_writer = None
        self._cv_writer = None

        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Invalid video dimensions: {self.width}x{self.height}")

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
            cv_writer = cv2.VideoWriter(
                str(self.output_path), fourcc, self.fps, (self.width, self.height)
            )
            if not cv_writer.isOpened():
                cv_writer.release()
                raise RuntimeError(
                    f"Unable to open video writer (imageio and OpenCV fallback failed): {self.output_path}"
                ) from exc
            self._cv_writer = cv_writer

        register_resource(self)

    @property
    def is_opened(self) -> bool:
        return self._imageio_writer is not None or (
            self._cv_writer is not None and self._cv_writer.isOpened()
        )

    def write_bgr(self, frame_bgr: np.ndarray) -> None:
        if not self.is_opened:
            raise RuntimeError(f"Cannot write to closed video writer: {self.output_path}")
        if frame_bgr is None or frame_bgr.size == 0:
            return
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

    def __enter__(self) -> "_SafeVideoWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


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
        config.tracking.validate()
        self.config = config
        self.detector.update_config(config.detection)
        self.tracker.update_config(config.tracking)
        self.direction.update_config(config.direction)
        self.counting.update_lines(config.counting_lines)
        self.visualizer.update_config(config.visualization)

    def release(self) -> None:
        """Release model weights and clear GPU VRAM cache."""
        if self.detector is not None:
            self.detector.release()

    def __enter__(self) -> "VideoPipeline":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()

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

        # Run YOLO with the lowest threshold across detection & ByteTrack tiers so Stage-1
        # and Stage-2 association receive the exact candidates required without mutating
        # the user's configured track_high_thresh.
        yolo_conf = min(
            self.config.detection.confidence,
            self.config.tracking.track_low_thresh,
            self.config.tracking.track_high_thresh,
        )
        raw_detections = self.detector.detect(frame, conf_override=yolo_conf)
        tracks = self.tracker.update(raw_detections)

        directions: Dict[int, DirectionState] = {}
        new_crossings: List[CrossingEvent] = []

        for trk in tracks:
            d_state = self.direction.update(trk.track_id, trk.center, frame_index=frame_index)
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
            # Keep memory for lost ByteTrack tracks still inside track_buffer; drop only expired IDs
            retained_ids = self.tracker.retained_track_ids
            self.direction.prune_stale(
                retained_ids,
                max_idle_frames=max(self.config.tracking.track_buffer * 2, 120),
                current_frame=frame_index,
            )
            self.counting.prune_tracks(retained_ids)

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
            retained_track_ids=self.tracker.retained_track_ids,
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
        if reset:
            self.reset_session()

        processed = 0
        completed = True
        with ManagedVideoReader(input_path, default_fps=30.0) as reader:
            source_fps = reader.source_fps
            total_frames = reader.total_frames
            writer: Optional[_SafeVideoWriter] = None
            if output_video_path is not None and reader.width > 0 and reader.height > 0:
                writer = _SafeVideoWriter(
                    Path(output_video_path), source_fps, reader.width, reader.height
                )

            try:
                while True:
                    try:
                        ok, frame, frame_idx, timestamp_sec = reader.read_next()
                    except RuntimeError as exc:
                        logger.warning("Stopping video processing after decode error: %s", exc)
                        completed = False
                        break
                    if not ok or frame is None:
                        break

                    processed = frame_idx
                    result = self.process_frame(
                        frame=frame,
                        frame_index=frame_idx,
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
