// Các kiểu dữ liệu dùng chung giữa dashboard và Server Actions.
export type SourceType = "image" | "video" | "camera";

// Tọa độ chuẩn hóa từ 0 đến 1, không phụ thuộc kích thước canvas trên màn hình.
export type ROI = { x1: number; y1: number; x2: number; y2: number };
export type AnalysisOptions = { roi: ROI | null; tracking: boolean };
export type VehicleCounts = {
  car: number;
  motorcycle: number;
  bus: number;
  truck: number;
  bicycle: number;
  ambulance: number;
  van: number;
  taxi: number;
};

export type ModelOption = {
  id: string;
  name: string;
};

export type ModelInfo = {
  id?: string;
  name: string;
  parameters: number;
  device: string;
  input_size: number;
  confidence: number;
  classes: number[];
  vehicle_keys?: Array<keyof VehicleCounts>;
  extra?: boolean;
  available_models?: ModelOption[];
};

export type AnalysisResult = {
  session_id: string | null;
  image: string;
  counts: VehicleCounts;
  count_mode: "unique" | "snapshot";
  tracking: boolean;
  done: boolean;
  frame_index: number;
  total_frames: number;
  source_fps: number;
  width: number;
  height: number;
  detections: number;
  inference_ms: number;
  processing_fps: number;
  model: ModelInfo;
};

export type ActionResult<T> =
  | { success: true; data: T }
  | { success: false; error: string };

// Kết quả ngoài cùng là frame cuối. Các frame trước đó có bộ đếm riêng để phát lại.
export type VideoChunk = AnalysisResult & { earlier_frames: AnalysisResult[] };

export type RunRecord = {
  id: string;
  runNumber: number;
  createdAt: string;
  sourceType: SourceType;
  sourceName: string;
  modelId: string;
  modelName: string;
  extra?: boolean;
  parametersM: number | null;
  device: string;
  inputSize: number | null;
  confidence: number | null;
  tracking: boolean;
  roiLabel: string;
  limitLabel: string | null;
  resolution: string;
  framesProcessed: number;
  videoDurationSec: number | null;
  sourceFps: number;
  avgInferenceMs: number;
  avgProcessingFps: number;
  avgDetections: number;
  totalVehicles: number;
  counts: VehicleCounts;
};

export const EMPTY_COUNTS: VehicleCounts = {
  car: 0,
  motorcycle: 0,
  bus: 0,
  truck: 0,
  bicycle: 0,
  ambulance: 0,
  van: 0,
  taxi: 0,
};

export const DEFAULT_MODELS: ModelOption[] = [
  { id: "yolov5nu", name: "YOLOv5nu" },
  { id: "yolov8n", name: "YOLOv8n" },
  { id: "yolo11n", name: "YOLO11n" },
  { id: "yolo11n_extra", name: "YOLO11n Extra" },
];

export const MAX_UPLOAD_BYTES = 50 * 1024 * 1024;
export const MAX_RECORDS = 10;
