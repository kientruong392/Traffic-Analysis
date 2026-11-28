"""Kiểm tra ROI, gán ID bằng ByteTrack, bỏ phiếu nhãn ổn định và đếm phương tiện."""

from dataclasses import dataclass, field

import cv2
from pydantic import BaseModel, Field, model_validator

# Import config trước Ultralytics để YOLO_CONFIG_DIR có hiệu lực.
from config import (
    EXTRA_ALLOWED_COCO_TARGETS,
    EXTRA_CLASS_MIN_CONF,
    EXTRA_CONTAINMENT_THRESHOLD,
    EXTRA_IOU_THRESHOLD,
    VEHICLE_CLASSES,
)
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import ROOT, YAML, IterableSimpleNamespace


class ROI(BaseModel):
    """Hình chữ nhật dùng tọa độ chuẩn hóa từ 0 đến 1."""

    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)
    x2: float = Field(ge=0, le=1)
    y2: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def check_rectangle(self):
        if self.x1 >= self.x2 or self.y1 >= self.y2:
            raise ValueError("ROI phải có chiều rộng và chiều cao lớn hơn 0.")
        return self


class AnalysisOptions(BaseModel):
    roi: ROI | None = None
    tracking: bool = True


def empty_counts():
    return {name: 0 for name in VEHICLE_CLASSES.values()}


tracker_args = YAML.load(ROOT / "cfg" / "trackers" / "bytetrack.yaml")


def new_tracker():
    return BYTETracker(IterableSimpleNamespace(**tracker_args))


@dataclass
class VehicleTracker:
    """Mỗi nguồn giữ một bộ ID, phiếu bầu lớp theo track và bộ đếm riêng."""

    byte_tracker: BYTETracker = field(default_factory=new_tracker)
    counts: dict[str, int] = field(default_factory=empty_counts)
    # track_id -> mã lớp đã cộng vào counts (cho phép cập nhật chính xác không đếm trùng).
    counted_classes: dict[int, int] = field(default_factory=dict)
    # track_id -> {coco_class_id: tổng độ tin cậy} để bỏ phiếu lớp ổn định, tránh nhảy truck <-> bus.
    track_coco_votes: dict[int, dict[int, float]] = field(default_factory=dict)
    # track_id -> (mã lớp mở rộng 101/102/103, độ tin cậy cao nhất).
    track_overrides: dict[int, tuple[int, float]] = field(default_factory=dict)
    previous_centers: dict[int, tuple[int, int]] = field(default_factory=dict)
    extra_step: int = 0


def pixel_roi(roi: ROI | None, width: int, height: int):
    if roi is None:
        return (0, 0, width - 1, height - 1)
    return (
        int(roi.x1 * (width - 1)), int(roi.y1 * (height - 1)),
        int(roi.x2 * (width - 1)), int(roi.y2 * (height - 1)),
    )


def center_crosses_roi(center, previous, rectangle):
    left, top, right, bottom = rectangle
    if left <= center[0] <= right and top <= center[1] <= bottom:
        return True
    # Xe nhanh có thể đi qua cả ROI giữa hai frame: xét đoạn nối hai tâm.
    if previous is not None:
        return cv2.clipLine(
            (left, top, right - left + 1, bottom - top + 1), previous, center
        )[0]
    return False


def box_overlap_metrics(
    box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]
) -> tuple[float, float]:
    """Trả về (IoU, tỉ lệ bao phủ inter / min(area_a, area_b))."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0, 0.0
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    min_area = min(area_a, area_b)
    iou = inter / union if union > 0 else 0.0
    containment = inter / min_area if min_area > 0 else 0.0
    return iou, containment


def boxes_same_vehicle(
    box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]
) -> tuple[bool, float]:
    iou, containment = box_overlap_metrics(box_a, box_b)
    matched = (
        iou >= EXTRA_IOU_THRESHOLD
        or containment >= EXTRA_CONTAINMENT_THRESHOLD
    )
    return matched, max(iou, containment * 0.85)


def track_and_count(
    boxes,
    frame,
    options: AnalysisOptions,
    state: VehicleTracker | None = None,
    extra_detections: list[tuple[int, int, int, int, float, int]] | None = None,
):
    """Ghép COCO + mô hình phụ (+3 xe), bỏ phiếu lớp ổn định theo track_id và đếm."""
    height, width = frame.shape[:2]
    rectangle = pixel_roi(options.roi, width, height)
    use_tracking = state is not None and options.tracking
    counts = state.counts if use_tracking else empty_counts()

    if use_tracking:
        # Giữ tracker qua các request và đưa mọi frame liên tiếp vào ByteTrack.
        objects = state.byte_tracker.update(boxes, frame)
    else:
        # Chung định dạng: x1, y1, x2, y2, id, confidence, class.
        objects = [(*box.xyxy[0], -1, float(box.conf[0]), int(box.cls[0])) for box in boxes]

    # Tích lũy phiếu bầu lớp COCO theo trọng số confidence cho từng track_id để chống nhảy truck <-> bus.
    parsed_objects = []
    for item in objects:
        x1, y1, x2, y2 = map(int, item[:4])
        track_id, score, raw_cls = int(item[4]), float(item[5]), int(item[6])
        if raw_cls not in VEHICLE_CLASSES:
            continue
        stable_cls = raw_cls
        if use_tracking and state is not None:
            votes = state.track_coco_votes.setdefault(track_id, {})
            votes[raw_cls] = votes.get(raw_cls, 0.0) + score
            stable_cls = max(votes, key=votes.__getitem__)
        parsed_objects.append((x1, y1, x2, y2, track_id, score, stable_cls))

    # Lọc theo ngưỡng tin cậy riêng từng lớp và sắp xếp giảm dần để ưu tiên nhãn tự tin nhất.
    sorted_extra = (
        sorted(
            (
                det
                for det in extra_detections
                if det[4] >= EXTRA_CLASS_MIN_CONF.get(det[5], 0.45)
            ),
            key=lambda det: det[4],
            reverse=True,
        )
        if extra_detections
        else []
    )

    frame_overrides: dict[int, tuple[int, float]] = {}
    suppressed_extra: set[int] = set()
    for e_idx, (ex1, ey1, ex2, ey2, escore, ecls) in enumerate(sorted_extra):
        ebox = (ex1, ey1, ex2, ey2)
        allowed_targets = EXTRA_ALLOWED_COCO_TARGETS.get(ecls, set())
        best_idx = -1
        best_match_score = 0.0
        overlaps_any_coco = False

        for o_idx, (x1, y1, x2, y2, _, oscore, ocls) in enumerate(parsed_objects):
            is_same, match_score = boxes_same_vehicle(ebox, (x1, y1, x2, y2))
            if not is_same:
                continue
            overlaps_any_coco = True
            if ocls not in allowed_targets:
                continue
            # Nếu ghi đè lớp lớn hơn (truck/bus -> ambulance), yêu cầu độ tin cậy đủ mạnh so với COCO.
            if ocls != 2 and escore < max(0.55, oscore * 0.9):
                continue
            if match_score > best_match_score:
                best_match_score = match_score
                best_idx = o_idx

        if best_idx != -1:
            suppressed_extra.add(e_idx)
            existing = frame_overrides.get(best_idx)
            if existing is None or escore > existing[1]:
                frame_overrides[best_idx] = (ecls, escore)
            if use_tracking and state is not None:
                tid = parsed_objects[best_idx][4]
                pinned = state.track_overrides.get(tid)
                if pinned is None or escore > pinned[1]:
                    state.track_overrides[tid] = (ecls, escore)
        elif overlaps_any_coco:
            # Nếu box phụ chồng lên một box COCO không được phép ghi đè (vd Van chồng lên Truck),
            # giữ nguyên nhãn COCO và không vẽ đè box phụ.
            suppressed_extra.add(e_idx)

    vehicles = []
    emitted_boxes: list[tuple[int, int, int, int]] = []
    for o_idx, (x1, y1, x2, y2, track_id, score, stable_coco_cls) in enumerate(parsed_objects):
        class_id = stable_coco_cls
        if use_tracking and state is not None and track_id in state.track_overrides:
            override_cls, pinned_score = state.track_overrides[track_id]
            # Chỉ giữ ghi đè nếu lớp COCO đồng thuận của track vẫn thuộc tập được phép ghi đè.
            if stable_coco_cls in EXTRA_ALLOWED_COCO_TARGETS.get(override_cls, set()):
                class_id = override_cls
                score = max(score, pinned_score)
        elif o_idx in frame_overrides:
            class_id, score = frame_overrides[o_idx]

        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        previous = state.previous_centers.get(track_id) if (use_tracking and state is not None) else None
        in_roi = center_crosses_roi(center, previous, rectangle)

        if use_tracking and state is not None:
            if track_id in state.counted_classes:
                previous_class = state.counted_classes[track_id]
                if previous_class != class_id:
                    old_name = VEHICLE_CLASSES[previous_class]
                    counts[old_name] = max(0, counts[old_name] - 1)
                    counts[VEHICLE_CLASSES[class_id]] += 1
                    state.counted_classes[track_id] = class_id
            elif in_roi:
                counts[VEHICLE_CLASSES[class_id]] += 1
                state.counted_classes[track_id] = class_id
            state.previous_centers[track_id] = center
        elif in_roi:
            counts[VEHICLE_CLASSES[class_id]] += 1

        box = (x1, y1, x2, y2)
        emitted_boxes.append(box)
        vehicles.append({
            "box": box, "center": center,
            "track_id": track_id if use_tracking else None,
            "score": score, "class_id": class_id, "in_roi": in_roi,
        })

    # Giữ thêm các xe đặc biệt (Ambulance/Van/Taxi) mà mô hình COCO gốc chưa bắt được,
    # nhưng luôn lọc bỏ box phụ chồng lên nhau hoặc chồng lên bất kỳ box nào đã xuất.
    for e_idx, (ex1, ey1, ex2, ey2, escore, ecls) in enumerate(sorted_extra):
        if e_idx in suppressed_extra:
            continue
        ebox = (ex1, ey1, ex2, ey2)
        if any(boxes_same_vehicle(ebox, prev)[0] for prev in emitted_boxes):
            continue
        center = ((ex1 + ex2) // 2, (ey1 + ey2) // 2)
        in_roi = center_crosses_roi(center, None, rectangle)
        if not use_tracking and in_roi:
            counts[VEHICLE_CLASSES[ecls]] += 1
        emitted_boxes.append(ebox)
        vehicles.append({
            "box": ebox, "center": center,
            "track_id": None,
            "score": escore, "class_id": ecls, "in_roi": in_roi,
        })

    return vehicles, counts.copy()
