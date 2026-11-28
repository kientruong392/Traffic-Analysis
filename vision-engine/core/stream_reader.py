"""Mở video / RTSP, xử lý từng nhóm frame và quản lý vòng đời phiên."""

import asyncio
import gc
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO
from urllib.parse import urlparse
from uuid import uuid4

# Import config trước cv2 để OPENCV_FFMPEG_CAPTURE_OPTIONS có hiệu lực.
from config import CHUNK_FRAMES, MAX_SESSIONS, MAX_UPLOAD, SESSION_TTL, UPLOAD_DIR
import cv2
import numpy as np
from core import ProcessingError
from core.detector import analyze_frames, encode_frame, get_model_info, processing_lock, resize_frame
from core.tracker import AnalysisOptions, VehicleTracker, empty_counts


class CameraGrabber:
    """Đọc luồng RTSP liên tục trên luồng nền và luôn giữ đúng frame mới nhất.

    Cách này xả bỏ toàn bộ frame cũ trong bộ đệm FFmpeg/OpenCV nên kể cả khi AI
    chạy chậm hơn FPS camera hoặc tạm dừng vẽ ROI lâu, độ trễ vẫn ở mức tối thiểu.
    """

    def __init__(self, url: str):
        self.url = url
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._condition = threading.Condition()
        self._latest_frame: np.ndarray | None = None
        self._frame_seq: int = 0
        self._source_fps: float = 0.0
        self._error: str | None = None
        self._disconnected: bool = False
        self._thread = threading.Thread(
            target=self._run, name="rtsp-grabber", daemon=True
        )

    def start(self):
        self._thread.start()

    def _run(self):
        capture = None
        try:
            capture = cv2.VideoCapture(
                self.url,
                cv2.CAP_FFMPEG,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    5000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                    5000,
                ],
            )
            if not capture.isOpened():
                self._error = "Không mở được nguồn RTSP. Kiểm tra URL và mạng."
                self._ready_event.set()
                return

            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            fps = capture.get(cv2.CAP_PROP_FPS)
            self._source_fps = fps if math.isfinite(fps) and fps > 0 else 0.0

            ok, frame = capture.read()
            if not ok or frame is None:
                self._error = "Không đọc được khung hình đầu tiên từ camera RTSP."
                self._ready_event.set()
                return

            with self._condition:
                self._latest_frame = frame
                self._frame_seq = 1
                self._condition.notify_all()
            self._ready_event.set()

            while not self._stop_event.is_set():
                ok, frame = capture.read()
                if not ok or frame is None:
                    with self._condition:
                        self._disconnected = True
                        self._condition.notify_all()
                    break
                with self._condition:
                    self._latest_frame = frame
                    self._frame_seq += 1
                    self._condition.notify_all()
        except Exception:
            self._error = "Lỗi kết nối camera RTSP."
            with self._condition:
                self._disconnected = True
                self._condition.notify_all()
            self._ready_event.set()
        finally:
            if capture is not None:
                capture.release()

    def wait_first_frame(self, timeout: float = 7.0) -> tuple[np.ndarray, float, int]:
        if not self._ready_event.wait(timeout):
            self.stop()
            raise ProcessingError("Hết thời gian kết nối camera RTSP (timeout).", 504)
        if self._error or self._latest_frame is None:
            error = self._error or "Không mở được camera RTSP."
            self.stop()
            raise ProcessingError(error)
        with self._condition:
            return self._latest_frame.copy(), self._source_fps, self._frame_seq

    def get_latest(self, last_seq: int, timeout: float = 5.0) -> tuple[np.ndarray, int]:
        deadline = time.monotonic() + timeout
        with self._condition:
            while (
                self._frame_seq <= last_seq
                and not self._disconnected
                and not self._stop_event.is_set()
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ProcessingError(
                        "Camera RTSP không gửi khung hình mới. Hãy thử kết nối lại.",
                        504,
                    )
                self._condition.wait(timeout=remaining)

            if self._disconnected or self._stop_event.is_set() or self._latest_frame is None:
                raise ProcessingError("Mất kết nối camera. Hãy kết nối lại.", 502)

            return self._latest_frame.copy(), self._frame_seq

    def stop(self):
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()


@dataclass
class VideoSession:
    options: AnalysisOptions
    capture: cv2.VideoCapture | None = None
    camera_grabber: CameraGrabber | None = None
    camera: bool = False
    temp_path: Path | None = None
    tracker: VehicleTracker = field(default_factory=VehicleTracker)
    frame_index: int = 0
    total_frames: int = 0
    max_frames: int = 0
    source_fps: float = 0
    last_camera_seq: int = 0
    pending_frame: np.ndarray | None = None
    last_access: float = field(default_factory=time.monotonic)


sessions: dict[str, VideoSession] = {}
# Lưu các file đang trong quá trình ghi upload để tránh bị dọn nhầm bởi cleanup nền.
uploading_paths: set[Path] = set()
uploading_lock = threading.Lock()


def _unlink_temp(path: Path | None):
    """Xóa file tạm an toàn trên Windows (thử lại ngắn nếu OpenCV vừa nhả handle)."""
    if path is None:
        return
    for attempt in range(3):
        try:
            path.unlink(missing_ok=True)
            return
        except OSError:
            if attempt == 0:
                gc.collect()
            time.sleep(0.05)


def close_session(session_id: str):
    """Gọi bên trong processing_lock để không đóng nguồn đang được đọc."""
    session = sessions.pop(session_id, None)
    if session:
        if session.camera_grabber is not None:
            session.camera_grabber.stop()
            session.camera_grabber = None
        if session.capture is not None:
            session.capture.release()
            session.capture = None
        temp_path = session.temp_path
        session.temp_path = None
        _unlink_temp(temp_path)


def stop_session(session_id: str):
    with processing_lock:
        close_session(session_id)
    return {"stopped": True}


def close_all_sessions():
    with processing_lock:
        for session_id in list(sessions):
            close_session(session_id)
        _sweep_orphaned_uploads_locked()


def _sweep_orphaned_uploads_locked():
    """Xóa mọi file mồ côi trong temp_uploads không thuộc phiên nào (gọi trong processing_lock)."""
    if not UPLOAD_DIR.exists():
        return
    active_paths = {
        session.temp_path.resolve()
        for session in sessions.values()
        if session.temp_path is not None
    }
    with uploading_lock:
        in_progress = {path.resolve() for path in uploading_paths}
    protected = active_paths | in_progress
    for entry in UPLOAD_DIR.iterdir():
        if entry.is_file() and entry.resolve() not in protected:
            _unlink_temp(entry)


def cleanup_orphaned_uploads():
    with processing_lock:
        _sweep_orphaned_uploads_locked()


def cleanup_expired_sessions():
    with processing_lock:
        for session_id, session in list(sessions.items()):
            if time.monotonic() - session.last_access > SESSION_TTL:
                close_session(session_id)
        _sweep_orphaned_uploads_locked()


async def cleanup_loop():
    while True:
        await asyncio.sleep(30)
        await asyncio.to_thread(cleanup_expired_sessions)


def open_session(
    capture,
    options: AnalysisOptions,
    temp_path=None,
    camera=False,
    max_duration_sec: float | None = None,
):
    """Tạo phiên video và trả ảnh xem trước; gọi khi đã giữ processing_lock."""
    try:
        if len(sessions) >= MAX_SESSIONS:
            raise ProcessingError("Đã có 4 phiên đang mở. Hãy kết thúc một phiên rồi thử lại.", 503)
        ok, frame = capture.read() if capture.isOpened() else (False, None)
        if not ok:
            raise ProcessingError("Không mở được nguồn hoặc không đọc được frame đầu tiên.")

        fps = capture.get(cv2.CAP_PROP_FPS)
        total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        source_fps = fps if math.isfinite(fps) and fps > 0 else 0
        raw_total = int(total) if not camera and math.isfinite(total) and total > 0 else 0

        max_frames = 0
        if not camera and max_duration_sec is not None and max_duration_sec > 0 and source_fps > 0:
            max_frames = max(1, round(max_duration_sec * source_fps))

        if raw_total > 0 and max_frames > 0:
            effective_total = min(raw_total, max_frames)
        else:
            effective_total = max_frames or raw_total

        session = VideoSession(
            capture=capture, options=options, camera=camera, temp_path=temp_path,
            source_fps=source_fps,
            total_frames=effective_total,
            max_frames=max_frames,
            pending_frame=frame,
        )
        session_id = uuid4().hex
        preview = resize_frame(frame)
        preview_result = {
            "session_id": session_id, "image": encode_frame(preview), "counts": empty_counts(),
            "count_mode": "unique" if options.tracking else "snapshot", "tracking": options.tracking,
            "done": False, "frame_index": 0, "total_frames": session.total_frames,
            "source_fps": session.source_fps, "width": preview.shape[1], "height": preview.shape[0],
            "detections": 0, "inference_ms": 0, "processing_fps": 0, "model": get_model_info(),
        }
        sessions[session_id] = session
        return preview_result
    except Exception:
        # Kể cả lỗi lúc tạo ảnh xem trước, phải giải phóng capture / video tạm.
        capture.release()
        capture = None
        _unlink_temp(temp_path)
        raise


def open_video(
    source: BinaryIO,
    filename: str,
    options: AnalysisOptions,
    max_duration_sec: float | None = None,
):
    suffix = Path(filename).suffix.lower()
    if suffix not in {".mp4", ".webm", ".mov", ".avi"}:
        raise ProcessingError("Chỉ hỗ trợ video MP4, WebM, MOV hoặc AVI.")
    if max_duration_sec is not None and (not math.isfinite(max_duration_sec) or max_duration_sec < 0):
        raise ProcessingError("Thời gian chạy video không hợp lệ.")
    UPLOAD_DIR.mkdir(exist_ok=True)
    temp_path = None
    try:
        # Ghi từng MB để không giữ toàn bộ video upload trong RAM.
        with NamedTemporaryFile(dir=UPLOAD_DIR, suffix=suffix, delete=False) as destination:
            temp_path = Path(destination.name)
            with uploading_lock:
                uploading_paths.add(temp_path)
            size = 0
            while chunk := source.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise ProcessingError("Video vượt quá 50 MB.", 413)
                destination.write(chunk)
        with processing_lock:
            return open_session(
                cv2.VideoCapture(str(temp_path)),
                options,
                temp_path=temp_path,
                max_duration_sec=max_duration_sec,
            )
    except Exception:
        _unlink_temp(temp_path)
        raise
    finally:
        if temp_path is not None:
            with uploading_lock:
                uploading_paths.discard(temp_path)


def open_camera(url: str, options: AnalysisOptions):
    try:
        parsed = urlparse(url)
        if parsed.scheme not in {"rtsp", "rtsps"} or not parsed.hostname:
            raise ValueError()
    except ValueError:
        raise ProcessingError("URL camera phải bắt đầu bằng rtsp:// hoặc rtsps://.")

    with processing_lock:
        if len(sessions) >= MAX_SESSIONS:
            raise ProcessingError("Đã có 4 phiên đang mở. Hãy kết thúc một phiên rồi thử lại.", 503)

    # Mở và đọc frame đầu bên ngoài processing_lock để không chặn phiên khác.
    grabber = CameraGrabber(url)
    grabber.start()
    frame, source_fps, seq = grabber.wait_first_frame()

    with processing_lock:
        if len(sessions) >= MAX_SESSIONS:
            grabber.stop()
            raise ProcessingError("Đã có 4 phiên đang mở. Hãy kết thúc một phiên rồi thử lại.", 503)
        session = VideoSession(
            options=options,
            camera=True,
            camera_grabber=grabber,
            source_fps=source_fps,
            last_camera_seq=seq,
        )
        session_id = uuid4().hex
        preview = resize_frame(frame)
        sessions[session_id] = session
        return {
            "session_id": session_id, "image": encode_frame(preview), "counts": empty_counts(),
            "count_mode": "unique" if options.tracking else "snapshot", "tracking": options.tracking,
            "done": False, "frame_index": 0, "total_frames": 0,
            "source_fps": session.source_fps, "width": preview.shape[1], "height": preview.shape[0],
            "detections": 0, "inference_ms": 0, "processing_fps": 0, "model": get_model_info(),
        }


def next_frames(session_id: str, options: AnalysisOptions):
    with processing_lock:
        session = sessions.get(session_id)
        if session is None:
            raise ProcessingError("Phiên đã kết thúc hoặc hết hạn. Vui lòng mở lại nguồn.", 404)
        session.last_access = time.monotonic()
        if session.options != options:
            # Đổi ROI / tracking: tạo bộ đếm mới nhưng giữ vị trí nguồn hiện tại.
            session.options = options
            session.tracker = VehicleTracker()
        try:
            frames = []
            if session.camera:
                if session.camera_grabber is None:
                    raise ProcessingError("Mất kết nối camera. Hãy kết nối lại.", 502)
                # Luôn lấy frame mới nhất đang có từ luồng nền, bỏ qua toàn bộ frame cũ.
                frame, seq = session.camera_grabber.get_latest(session.last_camera_seq)
                session.last_camera_seq = seq
                frames.append(frame)
                done = False
            else:
                if session.capture is None:
                    raise ProcessingError("Phiên video không hợp lệ.", 500)
                limit = CHUNK_FRAMES
                if session.max_frames > 0:
                    remaining = max(0, session.max_frames - session.frame_index)
                    limit = min(limit, remaining)

                while len(frames) < limit:
                    frame = session.pending_frame
                    session.pending_frame = None
                    if frame is None:
                        ok, frame = session.capture.read()
                        if not ok:
                            break
                    frames.append(frame)

                if not frames:
                    close_session(session_id)
                    raise ProcessingError("Video đã kết thúc.", 410)

                reached_limit = (
                    session.max_frames > 0
                    and (session.frame_index + len(frames)) >= session.max_frames
                )
                # Đọc trước một frame để nhận ra EOF kể cả khi nhóm cuối vừa đủ 4 frame.
                done = reached_limit or len(frames) < limit
                if not done:
                    ok, session.pending_frame = session.capture.read()
                    done = not ok

            results = analyze_frames(frames, options, session.tracker)
            for result in results:
                session.frame_index += 1
                result.update({
                    "session_id": session_id, "done": False,
                    "frame_index": session.frame_index, "total_frames": session.total_frames,
                    "source_fps": session.source_fps,
                })
            # Giữ frame cuối ở vị trí cũ trong JSON và gửi kèm các frame trước đó.
            if done:
                close_session(session_id)
            return {**results[-1], "done": done, "earlier_frames": results[:-1]}
        except Exception:
            close_session(session_id)
            raise
