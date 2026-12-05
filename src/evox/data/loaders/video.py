"""Video modality loader for EVOX-AI."""

from dataclasses import dataclass
from pathlib import Path

import torch


class VideoLoadError(RuntimeError):
    """Raised when a video file cannot be opened or decoded."""


class VideoBackendError(RuntimeError):
    """Raised when no compatible video decoding backend is available."""


@dataclass(frozen=True)
class VideoMetadata:
    """Lightweight metadata for a video file."""

    num_frames: int
    fps: float
    duration_sec: float


@dataclass(frozen=True)
class VideoClip:
    """Extracted video frames with preserved order and timestamps."""

    frames: torch.Tensor
    timestamps_sec: list[float]
    fps: float


def _get_cv2():
    """Lazily import OpenCV if available."""
    try:
        import cv2  # type: ignore[import-not-found]

        return cv2
    except ImportError:
        return None


def inspect_video_metadata(path: str | Path) -> VideoMetadata:
    """Inspect video metadata without loading all frames into memory.

    Raises:
        VideoLoadError: If the file does not exist or cannot be opened.
        VideoBackendError: If no compatible video backend (e.g., OpenCV) is installed.
    """
    video_path = Path(path)
    if not video_path.is_file():
        raise VideoLoadError(f"Video file not found: '{video_path}'.")

    cv2 = _get_cv2()
    if cv2 is None:
        raise VideoBackendError(
            "No compatible video backend is installed (cv2 not found). "
            "Install the video extra (opencv-python-headless) to enable metadata inspection and frame sampling."
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise VideoLoadError(f"Failed to open video file: '{video_path}'.")

    try:
        num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        duration_sec = (num_frames / fps) if fps > 0 else 0.0
        return VideoMetadata(num_frames=num_frames, fps=fps, duration_sec=duration_sec)
    finally:
        cap.release()


def load_video_frames(
    path: str | Path,
    num_frames: int = 16,
) -> VideoClip:
    """Sample ordered RGB frames and timestamps from a video file.

    Reads only the sampled frame indices rather than loading an entire long
    video into memory.

    Args:
        path: Path to the video file.
        num_frames: Number of frames to sample uniformly.

    Returns:
        ``VideoClip`` with ``frames`` of shape ``(N, 3, H, W)`` (``uint8``)
        and ``timestamps_sec`` in ascending order.

    Raises:
        VideoLoadError: If the file is missing, unreadable, or ``num_frames <= 0``.
        VideoBackendError: If no compatible video backend is installed.
    """
    if num_frames <= 0:
        raise VideoLoadError(f"num_frames must be positive, got {num_frames}.")

    video_path = Path(path)
    if not video_path.is_file():
        raise VideoLoadError(f"Video file not found: '{video_path}'.")

    cv2 = _get_cv2()
    if cv2 is None:
        raise VideoBackendError(
            "No compatible video backend is installed (cv2 not found). "
            "Install the video extra (opencv-python-headless) to enable video frame sampling."
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise VideoLoadError(f"Failed to open video file: '{video_path}'.")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if total_frames <= 0:
            raise VideoLoadError(f"Video '{video_path}' contains no readable frames.")

        sample_count = min(num_frames, total_frames)
        indices = torch.linspace(0, total_frames - 1, steps=sample_count).long().tolist()

        frames_list: list[torch.Tensor] = []
        timestamps: list[float] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                raise VideoLoadError(
                    f"Failed to decode sampled frame {idx} of {sample_count} from '{video_path}'."
                )
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).contiguous()
            frames_list.append(tensor)
            timestamps.append(idx / fps if fps > 0 else 0.0)

        if not frames_list:
            raise VideoLoadError(f"Failed to decode any frames from '{video_path}'.")

        return VideoClip(
            frames=torch.stack(frames_list, dim=0),
            timestamps_sec=timestamps,
            fps=fps,
        )
    finally:
        cap.release()
