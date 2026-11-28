"""Các tham số chung của Vision Engine; thay đổi tại đây để thử nghiệm mô hình."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
# Đặt trước khi import Ultralytics để cấu hình được lưu trong thư mục dự án.
os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / ".ultralytics"))
# Giảm bộ đệm nội bộ của FFmpeg khi đọc luồng RTSP để hạn chế độ trễ tích tụ.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;500000",
)

WEIGHTS_DIR = BASE_DIR / "weights"
AVAILABLE_MODELS = {
    "yolov5nu": {
        "id": "yolov5nu",
        "name": "YOLOv5nu",
        "filename": "yolov5nu.pt",
        "extra_filename": "yolov5nu_3extra.pt",
    },
    "yolov8n": {
        "id": "yolov8n",
        "name": "YOLOv8n",
        "filename": "yolov8n.pt",
        "extra_filename": "yolov8n_3extra.pt",
    },
    "yolo11n": {
        "id": "yolo11n",
        "name": "YOLO11n",
        "filename": "yolo11n.pt",
        "extra_filename": "yolo11n_3extra.pt",
    },
}
DEFAULT_MODEL_ID = "yolov8n"
MODEL_PATH = WEIGHTS_DIR / "yolov8n.pt"

UPLOAD_DIR = BASE_DIR / "temp_uploads"
MAX_UPLOAD = 50 * 1024 * 1024
CHUNK_FRAMES = 4
SESSION_TTL = 15 * 60
MAX_SESSIONS = 4

# Tham số suy luận mô hình gốc COCO (5 loại xe) và mô hình phụ (+3 loại xe).
INPUT_SIZE = 640
CONFIDENCE = 0.25
EXTRA_INPUT_SIZE = 416
EXTRA_CONFIDENCE = 0.45
EXTRA_FRAME_STRIDE = 4
EXTRA_IOU_THRESHOLD = 0.30
EXTRA_CONTAINMENT_THRESHOLD = 0.60

MAX_FRAME_SIZE = 1280
JPEG_QUALITY = 82
VIDEO_JPEG_QUALITY = 70

# 5 lớp chuẩn COCO và 3 lớp mở rộng (Ambulance, Van, Taxi) quy đổi về ID nội bộ.
COCO_VEHICLE_CLASSES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
EXTRA_VEHICLE_CLASSES = {101: "ambulance", 102: "van", 103: "taxi"}
EXTRA_RAW_TO_UNIFIED = {0: 101, 1: 102, 2: 103}
VEHICLE_CLASSES = {**COCO_VEHICLE_CLASSES, **EXTRA_VEHICLE_CLASSES}

# Ngưỡng tin cậy riêng và tập lớp COCO được phép ghi đè cho từng lớp mở rộng:
# - Ambulance (101): có thể ghi đè car (2), bus (5), truck (7).
# - Van (102): chỉ ghi đè car (2) ở ngưỡng cao (0.55), KHÔNG cướp nhãn truck (7) / bus (5).
# - Taxi (103): chỉ ghi đè car (2) ở ngưỡng 0.45.
EXTRA_CLASS_MIN_CONF = {
    101: 0.45,
    102: 0.55,
    103: 0.45,
}
EXTRA_ALLOWED_COCO_TARGETS = {
    101: {2, 5, 7},
    102: {2},
    103: {2},
}

# Màu bounding box theo thứ tự BGR của OpenCV.
COLORS = {
    1: (180, 100, 230),
    2: (235, 140, 60),
    3: (170, 190, 30),
    5: (40, 180, 240),
    7: (220, 120, 160),
    101: (60, 60, 245),
    102: (90, 200, 120),
    103: (30, 220, 255),
}


def resolve_model_path(model_id: str) -> Path:
    """Lưu và nạp toàn bộ file trọng số .pt thống nhất trong thư mục weights/."""
    WEIGHTS_DIR.mkdir(exist_ok=True)
    return WEIGHTS_DIR / AVAILABLE_MODELS[model_id]["filename"]


def resolve_extra_model_path(model_id: str) -> Path | None:
    """Trả đường dẫn trọng số mở rộng (+3 loại xe) nếu có tồn tại trong weights/."""
    extra_filename = AVAILABLE_MODELS[model_id].get("extra_filename")
    if not extra_filename:
        return None
    candidate = WEIGHTS_DIR / extra_filename
    return candidate if candidate.exists() else None
