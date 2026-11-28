"""Nạp YOLO, chuyển đổi mô hình, nhận diện phương tiện và mã hóa ảnh Base64."""

import base64
import gc
import time
from threading import Lock

import cv2
import numpy as np
import torch

from config import (
    AVAILABLE_MODELS,
    COCO_VEHICLE_CLASSES,
    CONFIDENCE,
    DEFAULT_MODEL_ID,
    INPUT_SIZE,
    JPEG_QUALITY,
    MAX_FRAME_SIZE,
    MAX_UPLOAD,
    VEHICLE_COLORS,
    VIDEO_JPEG_QUALITY,
    resolve_model_path,
)
from core import ProcessingError
from core.tracker import AnalysisOptions, ROI, VehicleTracker, track_and_count
from ultralytics import YOLO

device = "cuda:0" if torch.cuda.is_available() else "cpu"

# Ảnh, video và thao tác đổi model cùng dùng khóa này để không xung đột trên GPU/CPU.
processing_lock = Lock()
current_model_id = DEFAULT_MODEL_ID
model: YOLO | None = None
active_class_map: dict[int, str] = COCO_VEHICLE_CLASSES
model_info: dict = {}


def get_model_info() -> dict:
    return {
        **model_info,
        "available_models": [
            {"id": spec["id"], "name": spec["name"]}
            for spec in AVAILABLE_MODELS.values()
        ],
    }


def _load_model(model_id: str) -> dict:
    global model, active_class_map, current_model_id
    if model_id not in AVAILABLE_MODELS:
        raise ProcessingError(
            f"Mô hình '{model_id}' chưa được hỗ trợ.", 400
        )

    spec = AVAILABLE_MODELS[model_id]
    weight_path = resolve_model_path(model_id)
    if spec["extra"] and not weight_path.exists():
        raise ProcessingError(
            f"Chưa tìm thấy file trọng số {spec['filename']} trong thư mục weights/.",
            404,
        )

    try:
        loaded = YOLO(str(weight_path))
        loaded.to(device)
        # Warm-up 1 frame rỗng để lần suy luận đầu tiên không bị trễ bất thường.
        dummy = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
        loaded.predict(dummy, imgsz=INPUT_SIZE, device=device, verbose=False)
    except Exception as cause:
        raise ProcessingError(
            f"Không thể nạp mô hình {spec['name']}: {cause}", 500
        ) from cause

    model = loaded
    active_class_map = spec["classes"]
    current_model_id = model_id
    model_info.clear()
    model_info.update(
        {
            "id": spec["id"],
            "name": spec["name"],
            "parameters": sum(
                parameter.numel() for parameter in loaded.model.parameters()
            ),
            "device": device,
            "input_size": INPUT_SIZE,
            "confidence": CONFIDENCE,
            "classes": list(spec["classes"].keys()),
            "vehicle_keys": list(spec["classes"].values()),
            "extra": spec["extra"],
            "available_models": [
                {"id": item["id"], "name": item["name"]}
                for item in AVAILABLE_MODELS.values()
            ],
        }
    )
    return get_model_info()


def switch_model(model_id: str) -> dict:
    global model
    with processing_lock:
        if model_id == current_model_id and model is not None:
            return get_model_info()
        old_model = model
        model = None
        del old_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            return _load_model(model_id)
        except Exception:
            # Nếu đổi sang model mới thất bại, nạp lại model cũ để service không trống.
            if model is None:
                _load_model(current_model_id)
            raise


# Nạp trọng số mặc định một lần khi service khởi động.
_load_model(DEFAULT_MODEL_ID)


def encode_frame(frame, quality=JPEG_QUALITY):
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ProcessingError("Không mã hóa được khung hình.", 500)
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("ascii")


def resize_frame(frame):
    # Giữ nguyên tỷ lệ ảnh, giới hạn cạnh dài để Base64 không quá lớn.
    height, width = frame.shape[:2]
    scale = min(1, MAX_FRAME_SIZE / max(width, height))
    if scale < 1:
        frame = cv2.resize(
            frame, (max(1, round(width * scale)), max(1, round(height * scale)))
        )
    return frame


def _rects_overlap(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def _place_label_rect(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    label_w: int,
    label_h: int,
    frame_w: int,
    frame_h: int,
    placed: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    """Chọn vị trí nhãn không đè lên nhãn của phương tiện khác."""
    lx1 = max(0, min(x1, frame_w - label_w))
    candidates = [
        (lx1, max(0, y1 - label_h)),
        (lx1, min(frame_h - label_h, y1 + 2)),
        (lx1, min(frame_h - label_h, y2 - label_h - 2)),
        (lx1, min(frame_h - label_h, y2 + 2)),
    ]
    for cx, cy in candidates:
        rect = (cx, cy, cx + label_w, cy + label_h)
        if not any(_rects_overlap(rect, other) for other in placed):
            placed.append(rect)
            return rect

    cx, cy = candidates[0]
    for step in range(1, 6):
        ny = max(0, cy - step * (label_h + 2))
        rect = (cx, ny, cx + label_w, ny + label_h)
        if not any(_rects_overlap(rect, other) for other in placed):
            placed.append(rect)
            return rect

    fallback = (cx, cy, cx + label_w, cy + label_h)
    placed.append(fallback)
    return fallback


def _draw_label(
    frame,
    label: str,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    placed: list[tuple[int, int, int, int]],
):
    frame_h, frame_w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.52
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, thickness)
    pad_x, pad_y = 5, 4
    label_w = text_w + pad_x * 2
    label_h = text_h + baseline + pad_y * 2

    x1, y1, x2, y2 = box
    rx1, ry1, rx2, ry2 = _place_label_rect(
        x1, y1, x2, y2, label_w, label_h, frame_w, frame_h, placed
    )
    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), color, -1)
    luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    text_color = (15, 15, 15) if luminance > 155 else (255, 255, 255)
    cv2.putText(
        frame,
        label,
        (rx1 + pad_x, ry2 - baseline - pad_y),
        font,
        scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def annotate_frame(frame, prediction, options, tracker):
    height, width = frame.shape[:2]
    boxes = prediction.boxes.cpu().numpy()
    vehicles, counts = track_and_count(
        boxes, frame, options, tracker, class_map=active_class_map
    )
    use_tracking = tracker is not None and options.tracking

    placed_labels: list[tuple[int, int, int, int]] = []
    for vehicle in vehicles:
        x1, y1, x2, y2 = vehicle["box"]
        class_name = vehicle["class_name"]
        color = VEHICLE_COLORS[class_name]
        label = f"{class_name} {vehicle['score']:.0%}"
        if vehicle["track_id"] is not None:
            label = f"#{vehicle['track_id']} {label}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        center_color = (0, 255, 180) if vehicle["in_roi"] else color
        cv2.circle(frame, vehicle["center"], 4, center_color, -1)
        _draw_label(frame, label, (x1, y1, x2, y2), color, placed_labels)

    # ROI do canvas vẽ để có thể xóa / thay đổi khi tạm dừng.
    return {
        "image": encode_frame(frame, VIDEO_JPEG_QUALITY if tracker is not None else JPEG_QUALITY),
        "counts": counts,
        "count_mode": "unique" if use_tracking else "snapshot", "tracking": use_tracking,
        "width": width, "height": height, "detections": len(vehicles),
        "inference_ms": round(prediction.speed["inference"], 2),
        "model": get_model_info(),
    }


def analyze_frames(frames, options: AnalysisOptions, tracker: VehicleTracker | None = None):
    if model is None:
        raise ProcessingError("Mô hình chưa sẵn sàng.", 503)
    started = time.perf_counter()
    frames = [resize_frame(frame) for frame in frames]
    # YOLO chạy 1 mô hình duy nhất theo batch; agnostic_nms=True tránh 1 xe dính 2 nhãn.
    predictions = model.predict(
        frames, classes=list(active_class_map), conf=CONFIDENCE,
        imgsz=INPUT_SIZE, device=device, agnostic_nms=True, verbose=False,
    )
    results = [annotate_frame(frame, prediction, options, tracker)
               for frame, prediction in zip(frames, predictions, strict=True)]
    fps = round(len(frames) / (time.perf_counter() - started), 2)
    for result in results:
        result["processing_fps"] = fps
    return results


def analyze_image(data: bytes, roi: ROI | None):
    if len(data) > MAX_UPLOAD:
        raise ProcessingError("Ảnh vượt quá 50 MB.", 413)
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if frame is None:
        raise ProcessingError("File không phải ảnh hợp lệ hoặc ảnh đã hỏng.")
    with processing_lock:
        result = analyze_frames([frame], AnalysisOptions(roi=roi, tracking=False))[0]
    return {
        **result, "session_id": None, "done": True,
        "frame_index": 1, "total_frames": 1, "source_fps": 0,
    }
