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
    COLORS,
    CONFIDENCE,
    DEFAULT_MODEL_ID,
    INPUT_SIZE,
    JPEG_QUALITY,
    MAX_FRAME_SIZE,
    MAX_UPLOAD,
    VEHICLE_CLASSES,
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
    global model, current_model_id
    if model_id not in AVAILABLE_MODELS:
        raise ProcessingError(
            f"Mô hình '{model_id}' chưa được hỗ trợ.", 400
        )

    spec = AVAILABLE_MODELS[model_id]
    weight_path = resolve_model_path(model_id)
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
            "classes": list(VEHICLE_CLASSES),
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


def annotate_frame(frame, prediction, options, tracker):
    height, width = frame.shape[:2]
    boxes = prediction.boxes.cpu().numpy()
    vehicles, counts = track_and_count(boxes, frame, options, tracker)
    use_tracking = tracker is not None and options.tracking

    for vehicle in vehicles:
        x1, y1, x2, y2 = vehicle["box"]
        class_id = vehicle["class_id"]
        color = COLORS[class_id]
        label = f"{VEHICLE_CLASSES[class_id]} {vehicle['score']:.0%}"
        if vehicle["track_id"] is not None:
            label = f"#{vehicle['track_id']} {label}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        center_color = (0, 255, 180) if vehicle["in_roi"] else color
        cv2.circle(frame, vehicle["center"], 4, center_color, -1)
        # Font mặc định của OpenCV không hỗ trợ tiếng Việt nên dùng tên COCO.
        cv2.putText(
            frame, label, (max(0, x1), max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
        )

    # ROI do canvas vẽ để có thể xóa / thay đổi khi tạm dừng.
    return {
        "image": encode_frame(frame, VIDEO_JPEG_QUALITY if tracker is not None else JPEG_QUALITY),
        "counts": counts,
        "count_mode": "unique" if use_tracking else "snapshot", "tracking": use_tracking,
        "width": width, "height": height, "detections": len(boxes),
        "inference_ms": round(prediction.speed["inference"], 2),
        "model": get_model_info(),
    }


def analyze_frames(frames, options: AnalysisOptions, tracker: VehicleTracker | None = None):
    if model is None:
        raise ProcessingError("Mô hình chưa sẵn sàng.", 503)
    started = time.perf_counter()
    frames = [resize_frame(frame) for frame in frames]
    # YOLO nhận cả nhóm trong một lần gọi. ByteTrack vẫn nhận từng frame theo thứ tự.
    predictions = model.predict(
        frames, classes=list(VEHICLE_CLASSES), conf=CONFIDENCE,
        imgsz=INPUT_SIZE, device=device, verbose=False,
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
