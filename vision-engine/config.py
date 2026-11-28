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

# 5 lớp phương tiện chuẩn COCO (dùng cho YOLOv5nu, YOLOv8n, YOLO11n).
COCO_VEHICLE_CLASSES = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# 8 lớp phương tiện của mô hình YOLO11n Extra tự huấn luyện trên Open Images V7.
EXTRA_VEHICLE_CLASSES = {
    0: "bicycle",
    1: "car",
    2: "motorcycle",
    3: "bus",
    4: "truck",
    5: "ambulance",
    6: "van",
    7: "taxi",
}

# Màu bounding box theo thứ tự BGR của OpenCV, khóa theo tên phương tiện.
VEHICLE_COLORS = {
    "bicycle": (180, 100, 230),
    "car": (235, 140, 60),
    "motorcycle": (170, 190, 30),
    "bus": (40, 180, 240),
    "truck": (220, 120, 160),
    "ambulance": (60, 60, 245),
    "van": (90, 200, 120),
    "taxi": (30, 220, 255),
}

AVAILABLE_MODELS = {
    "yolov5nu": {
        "id": "yolov5nu",
        "name": "YOLOv5nu",
        "filename": "yolov5nu.pt",
        "classes": COCO_VEHICLE_CLASSES,
        "extra": False,
    },
    "yolov8n": {
        "id": "yolov8n",
        "name": "YOLOv8n",
        "filename": "yolov8n.pt",
        "classes": COCO_VEHICLE_CLASSES,
        "extra": False,
    },
    "yolo11n": {
        "id": "yolo11n",
        "name": "YOLO11n",
        "filename": "yolo11n.pt",
        "classes": COCO_VEHICLE_CLASSES,
        "extra": False,
    },
    "yolo11n_extra": {
        "id": "yolo11n_extra",
        "name": "YOLO11n Extra",
        "filename": "yolo11n_extra.pt",
        "classes": EXTRA_VEHICLE_CLASSES,
        "extra": True,
    },
}
DEFAULT_MODEL_ID = "yolov8n"
MODEL_PATH = WEIGHTS_DIR / "yolov8n.pt"

UPLOAD_DIR = BASE_DIR / "temp_uploads"
MAX_UPLOAD = 50 * 1024 * 1024
CHUNK_FRAMES = 4
SESSION_TTL = 15 * 60
MAX_SESSIONS = 4
INPUT_SIZE = 640
CONFIDENCE = 0.25
MAX_FRAME_SIZE = 1280
JPEG_QUALITY = 82
VIDEO_JPEG_QUALITY = 70


def resolve_model_path(model_id: str) -> Path:
    """Lưu và nạp toàn bộ file trọng số .pt thống nhất trong thư mục weights/."""
    WEIGHTS_DIR.mkdir(exist_ok=True)
    return WEIGHTS_DIR / AVAILABLE_MODELS[model_id]["filename"]
