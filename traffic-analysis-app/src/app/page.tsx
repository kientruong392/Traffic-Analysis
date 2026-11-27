"use client";

import {
  startTransition,
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
  useTransition,
} from "react";
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  ScanLine,
  Video,
  X,
} from "lucide-react";
import { FrameCanvas } from "@/components/frame-canvas";
import { ModelSpecsPanel } from "@/components/model-specs-panel";
import { RecordsPanel } from "@/components/records-panel";
import { SourceToolbar } from "@/components/source-toolbar";
import { VehicleStatsPanel } from "@/components/vehicle-stats-panel";
import {
  Alert,
  AlertAction,
  AlertDescription,
  AlertTitle,
} from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Spinner } from "@/components/ui/spinner";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import {
  getServiceStatusAction,
  openSourceAction,
  processImageAction,
  processVideoChunkAction,
  stopSessionAction,
  switchModelAction,
} from "@/actions/traffic";
import {
  DEFAULT_MODELS,
  EMPTY_COUNTS,
  MAX_UPLOAD_BYTES,
  type AnalysisResult,
  type ModelInfo,
  type ROI,
  type SourceType,
} from "@/lib/traffic";
import {
  appendRunRecord,
  clearRunRecords,
  getRecordsSnapshot,
  getServerRecordsSnapshot,
  subscribeRecords,
} from "@/lib/records-store";

type SessionMetrics = {
  frames: number;
  sumInferenceMs: number;
  sumProcessingFps: number;
  sumDetections: number;
  sourceType: SourceType;
  sourceName: string;
  roiLabel: string;
  limitLabel: string | null;
  lastFrame: AnalysisResult | null;
};

function formatROI(box: ROI | null) {
  if (!box) return "Toàn khung";
  return `ROI (${(box.x1 * 100).toFixed(0)}%,${(box.y1 * 100).toFixed(0)}%)–(${(box.x2 * 100).toFixed(0)}%,${(box.y2 * 100).toFixed(0)}%)`;
}

function formatDurationLimit(totalSec: number) {
  if (totalSec <= 0) return null;
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function formatTimeNow() {
  return new Date().toLocaleTimeString("vi-VN", {
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export default function Home() {
  const [source, setSource] = useState<SourceType>("image");
  const [file, setFile] = useState<File | null>(null);
  const [cameraUrl, setCameraUrl] = useState("");
  const [limitMinutes, setLimitMinutes] = useState("");
  const [limitSeconds, setLimitSeconds] = useState("");
  const [image, setImage] = useState<string | null>(null);
  const [roi, setROI] = useState<ROI | null>(null);
  const [tracking, setTracking] = useState(true);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [connected, setConnected] = useState<boolean | null>(null);
  const [switchingModel, setSwitchingModel] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [framePending, setFramePending] = useState(false);
  const [isPending, runAction] = useTransition();
  const records = useSyncExternalStore(
    subscribeRecords,
    getRecordsSnapshot,
    getServerRecordsSnapshot,
  );

  const previewUrl = useRef<string | null>(null);
  const selection = useRef(0);
  const activeSession = useRef<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const sessionMetrics = useRef<SessionMetrics | null>(null);

  function startSessionMetrics(
    nextSource: SourceType,
    nextSourceName: string,
    nextRoi: ROI | null,
    nextLimitLabel: string | null,
  ) {
    sessionMetrics.current = {
      frames: 0,
      sumInferenceMs: 0,
      sumProcessingFps: 0,
      sumDetections: 0,
      sourceType: nextSource,
      sourceName: nextSourceName,
      roiLabel: formatROI(nextRoi),
      limitLabel: nextLimitLabel,
      lastFrame: null,
    };
  }

  function recordFrameSample(frame: AnalysisResult) {
    const metrics = sessionMetrics.current;
    if (!metrics || frame.inference_ms <= 0) return;
    metrics.frames += 1;
    metrics.sumInferenceMs += frame.inference_ms;
    metrics.sumProcessingFps += frame.processing_fps;
    metrics.sumDetections += frame.detections;
    metrics.lastFrame = frame;
  }

  function commitSessionRecord() {
    const metrics = sessionMetrics.current;
    sessionMetrics.current = null;
    if (!metrics || metrics.frames === 0 || !metrics.lastFrame) return;

    const frame = metrics.lastFrame;
    const totalVehicles = Object.values(frame.counts).reduce(
      (sum, count) => sum + count,
      0,
    );
    const frameModel = frame.model;
    const videoDurationSec =
      metrics.sourceType === "video" && frame.source_fps > 0
        ? frame.frame_index / frame.source_fps
        : null;

    appendRunRecord({
      createdAt: formatTimeNow(),
      sourceType: metrics.sourceType,
      sourceName: metrics.sourceName,
      modelId: frameModel?.id ?? frameModel?.name ?? "unknown",
      modelName: frameModel?.name ?? "YOLO",
      parametersM: frameModel ? frameModel.parameters / 1_000_000 : null,
      device: frameModel ? frameModel.device.toUpperCase() : "—",
      inputSize: frameModel?.input_size ?? null,
      confidence: frameModel?.confidence ?? null,
      tracking: frame.tracking,
      roiLabel: metrics.roiLabel,
      limitLabel: metrics.limitLabel,
      resolution: `${frame.width} × ${frame.height}`,
      framesProcessed: metrics.frames,
      videoDurationSec,
      sourceFps: frame.source_fps,
      avgInferenceMs: metrics.sumInferenceMs / metrics.frames,
      avgProcessingFps: metrics.sumProcessingFps / metrics.frames,
      avgDetections: metrics.sumDetections / metrics.frames,
      totalVehicles,
      counts: { ...frame.counts },
    });
  }

  // Đây cũng là Server Action; trình duyệt không gọi trực tiếp FastAPI.
  useEffect(() => {
    let active = true;
    startTransition(async () => {
      try {
        const response = await getServiceStatusAction();
        if (!active) return;
        setConnected(response.success);
        if (response.success) setModel(response.data);
      } catch {
        if (active) setConnected(false);
      }
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(
    () => () => {
      if (previewUrl.current) URL.revokeObjectURL(previewUrl.current);
      selection.current += 1;
    },
    [],
  );

  // Phát nhóm hiện tại trong lúc Server Action lấy nhóm tiếp theo.
  useEffect(() => {
    if (!sessionId || !running) return;
    const id = sessionId;
    let cancelled = false;

    async function readChunk() {
      const started = performance.now();
      const response = await processVideoChunkAction(id, { roi, tracking });
      if (!response.success) throw new Error(response.error);
      const { earlier_frames, ...last } = response.data;
      const frames = [...earlier_frames, last];
      // Chia đều thời gian chờ AI cho các frame, tối đa bằng tốc độ phát của nguồn.
      const interval = Math.max(
        1000 / (last.source_fps || 30),
        Math.min(250, (performance.now() - started) / frames.length),
      );
      return { frames, interval, done: last.done };
    }

    async function displayChunk(chunk: Awaited<ReturnType<typeof readChunk>>) {
      for (const frame of chunk.frames) {
        if (activeSession.current !== id) return;
        recordFrameSample(frame);
        // Khi tạm dừng, nhận nốt kết quả đã xử lý để số đếm khớp vị trí đọc.
        if (cancelled && frame !== chunk.frames.at(-1)) continue;
        setResult(frame);
        setImage(frame.image);
        if (!cancelled && !frame.done)
          await new Promise<void>((resolve) =>
            setTimeout(resolve, chunk.interval),
          );
      }
    }

    async function play() {
      setFramePending(true);
      try {
        let chunk = await readChunk();
        while (activeSession.current === id) {
          // Chỉ đọc trước một nhóm để giới hạn bộ nhớ và giữ đúng thứ tự ByteTrack.
          const [next] = await Promise.all([
            !cancelled && !chunk.done ? readChunk() : null,
            displayChunk(chunk),
          ]);
          if (!next) {
            if (chunk.done && activeSession.current === id) {
              activeSession.current = null;
              setRunning(false);
              setSessionId(null);
              commitSessionRecord();
            }
            break;
          }
          chunk = next;
        }
      } catch (cause) {
        if (activeSession.current === id) {
          setError(
            cause instanceof Error
              ? cause.message
              : "Không đọc được khung hình.",
          );
          setRunning(false);
          activeSession.current = null;
          setSessionId(null);
          commitSessionRecord();
          await stopSessionAction(id);
        }
      } finally {
        setFramePending(false);
      }
    }

    const timer = setTimeout(play, 0);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [sessionId, running, roi, tracking]);

  async function handleSwitchModel(modelId: string) {
    if (!modelId || modelId === (model?.id ?? "yolov8n")) return;
    setError(null);
    setSwitchingModel(true);
    try {
      const response = await switchModelAction(modelId);
      if (!response.success) throw new Error(response.error);
      setModel(response.data);
      setConnected(true);
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : "Không thể chuyển mô hình YOLO.",
      );
    } finally {
      setSwitchingModel(false);
    }
  }

  function changeROI(box: ROI | null) {
    setROI(box);
    if (sessionMetrics.current) {
      sessionMetrics.current = {
        ...sessionMetrics.current,
        frames: 0,
        sumInferenceMs: 0,
        sumProcessingFps: 0,
        sumDetections: 0,
        roiLabel: formatROI(box),
        lastFrame: null,
      };
    }
    // Thay vùng đếm là bắt đầu thống kê mới, không trộn kết quả hai ROI.
    setResult((previous) =>
      previous ? { ...previous, counts: EMPTY_COUNTS } : null,
    );
  }

  function changeSource(value: string) {
    selection.current += 1;
    if (previewUrl.current) URL.revokeObjectURL(previewUrl.current);
    previewUrl.current = null;
    setSource(value as SourceType);
    setFile(null);
    setImage(null);
    setROI(null);
    setResult(null);
    setError(null);
  }

  function chooseFile(selected: File | undefined) {
    if (!selected) return;
    const currentSelection = ++selection.current;
    if (previewUrl.current) URL.revokeObjectURL(previewUrl.current);
    previewUrl.current = null;
    setFile(null);
    setImage(null);
    setResult(null);
    setROI(null);
    setError(null);
    if (selected.size > MAX_UPLOAD_BYTES) {
      setError("Vui lòng chọn file tối đa 50 MB.");
      return;
    }
    const allowed =
      source === "image"
        ? ["image/jpeg", "image/png", "image/webp"]
        : ["video/mp4", "video/webm", "video/quicktime", "video/x-msvideo"];
    if (!allowed.includes(selected.type)) {
      setError(
        "Định dạng chưa hỗ trợ. Chọn JPG/PNG/WebP hoặc MP4/WebM/MOV/AVI.",
      );
      return;
    }
    const url = URL.createObjectURL(selected);
    previewUrl.current = url;
    setFile(selected);

    if (source === "image") {
      setImage(url);
      return;
    }
    // Video mở cục bộ chỉ để lấy ảnh xem trước; không gửi API từ client.
    const video = document.createElement("video");
    video.preload = "auto";
    video.muted = true;
    function releaseVideo() {
      video.onloadeddata = null;
      video.onerror = null;
      video.removeAttribute("src");
      video.load();
    }
    video.onloadeddata = () => {
      if (selection.current === currentSelection) {
        const canvas = document.createElement("canvas");
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        canvas.getContext("2d")?.drawImage(video, 0, 0);
        setImage(canvas.toDataURL("image/jpeg"));
      }
      releaseVideo();
    };
    video.onerror = () => {
      if (selection.current === currentSelection)
        setError(
          "Trình duyệt không xem trước được video này. Bạn vẫn có thể bắt đầu và tạm dừng để vẽ ROI.",
        );
      releaseVideo();
    };
    video.src = url;
  }

  function startAnalysis() {
    setError(null);
    if (sessionId) {
      setRunning(true);
      return;
    }
    const maxDurationSec =
      source === "video"
        ? (Number(limitMinutes) || 0) * 60 + (Number(limitSeconds) || 0)
        : 0;
    const limitLabel =
      source === "video" ? formatDurationLimit(maxDurationSec) : null;
    const sourceName =
      source === "camera"
        ? cameraUrl.trim() || "Camera RTSP"
        : (file?.name ?? "Tệp không tên");

    runAction(async () => {
      try {
        selection.current += 1;
        const form = new FormData();
        if (file) form.set("file", file);
        form.set("source", source);
        form.set("url", cameraUrl);
        form.set("roi", JSON.stringify(roi));
        form.set("tracking", String(tracking));
        if (source === "video" && maxDurationSec > 0) {
          form.set("max_duration_sec", String(maxDurationSec));
        }
        const response =
          source === "image"
            ? await processImageAction(form)
            : await openSourceAction(form);
        if (!response.success) throw new Error(response.error);
        setResult(response.data);
        setImage(response.data.image);
        setModel(response.data.model);
        setConnected(true);

        if (source === "image") {
          const totalVehicles = Object.values(response.data.counts).reduce(
            (sum, count) => sum + count,
            0,
          );
          appendRunRecord({
            createdAt: formatTimeNow(),
            sourceType: "image",
            sourceName,
            modelId: response.data.model.id ?? response.data.model.name,
            modelName: response.data.model.name,
            parametersM: response.data.model.parameters / 1_000_000,
            device: response.data.model.device.toUpperCase(),
            inputSize: response.data.model.input_size,
            confidence: response.data.model.confidence,
            tracking: false,
            roiLabel: formatROI(roi),
            limitLabel: null,
            resolution: `${response.data.width} × ${response.data.height}`,
            framesProcessed: 1,
            videoDurationSec: null,
            sourceFps: 0,
            avgInferenceMs: response.data.inference_ms,
            avgProcessingFps: response.data.processing_fps,
            avgDetections: response.data.detections,
            totalVehicles,
            counts: { ...response.data.counts },
          });
          activeSession.current = null;
          setSessionId(null);
          setRunning(false);
          return;
        }

        startSessionMetrics(source, sourceName, roi, limitLabel);
        activeSession.current = response.data.session_id;
        setSessionId(response.data.session_id);
        // Camera dừng ở ảnh xem trước để chọn ROI trước khi đếm.
        setRunning(source === "video" && !response.data.done);
      } catch (cause) {
        setError(
          cause instanceof Error
            ? cause.message
            : "Không thể xử lý. Kiểm tra AI Service và thử lại.",
        );
      }
    });
  }

  function stopAnalysis() {
    activeSession.current = null;
    setRunning(false);
    commitSessionRecord();
    runAction(async () => {
      if (sessionId) {
        const response = await stopSessionAction(sessionId);
        if (!response.success) setError(response.error);
      }
      setSessionId(null);
    });
  }

  const counts = result?.counts ?? EMPTY_COUNTS;
  const locked = running || isPending || framePending || switchingModel;
  const uniqueMode = source !== "image" && tracking;
  const progress = result?.total_frames
    ? Math.min(100, (result.frame_index / result.total_frames) * 100)
    : 0;
  const canStart = source === "camera" ? cameraUrl.trim().length > 0 : !!file;

  const modelOptions = model?.available_models ?? DEFAULT_MODELS;
  const modelSelectItems = modelOptions.map((item) => ({
    value: item.id,
    label: item.name,
  }));
  const activeModelId =
    model?.id ??
    modelOptions.find(
      (item) => item.name.toLowerCase() === model?.name.toLowerCase(),
    )?.id ??
    "yolov8n";

  const statusLabel = running
    ? "Đang phân tích"
    : isPending
      ? "Đang xử lý…"
      : sessionId
        ? "Tạm dừng / Xem trước"
        : result?.done
          ? "Đã hoàn tất"
          : "Chờ nguồn dữ liệu";

  return (
    <div className="flex min-h-dvh flex-col bg-background lg:h-dvh lg:overflow-hidden">
      <header className="shrink-0 border-b bg-card">
        <div className="mx-auto flex h-12 max-w-[1680px] items-center justify-between gap-4 px-3 md:px-4">
          <div className="flex items-center gap-2.5">
            <div className="flex size-7 items-center justify-center rounded-lg bg-primary text-primary-foreground">
              <ScanLine className="size-4" />
            </div>
            <span className="text-sm font-semibold tracking-tight">
              Traffic Vision
            </span>
            <Separator orientation="vertical" className="hidden h-4 sm:block" />
            <span className="hidden text-xs text-muted-foreground sm:inline">
              Phân loại phương tiện giao thông
            </span>
          </div>

          <div className="flex items-center gap-2">
            <Tooltip>
              <TooltipTrigger
                render={<div className="flex items-center" />}
              >
                <Select
                  items={modelSelectItems}
                  value={activeModelId}
                  disabled={
                    !connected || locked || switchingModel || !!sessionId
                  }
                  onValueChange={(value) => {
                    if (value) void handleSwitchModel(value);
                  }}
                >
                  <SelectTrigger
                    size="sm"
                    aria-label="Chọn mô hình YOLO"
                    className="min-w-32 text-xs"
                  >
                    {switchingModel ? (
                      <Spinner />
                    ) : (
                      <Cpu className="text-primary" />
                    )}
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent alignItemWithTrigger={false} align="end">
                    <SelectGroup>
                      {modelSelectItems.map((item) => (
                        <SelectItem key={item.value} value={item.value}>
                          {item.label}
                        </SelectItem>
                      ))}
                    </SelectGroup>
                  </SelectContent>
                </Select>
              </TooltipTrigger>
              <TooltipContent>
                {sessionId
                  ? "Kết thúc phiên hiện tại trước khi đổi mô hình YOLO"
                  : "Chuyển đổi mô hình YOLO đang chạy trên AI Service"}
              </TooltipContent>
            </Tooltip>

            <Badge
              variant={
                connected === false
                  ? "destructive"
                  : connected
                    ? "outline"
                    : "secondary"
              }
              className={
                connected
                  ? "border-primary/30 bg-accent text-accent-foreground"
                  : undefined
              }
            >
              {connected === null ? (
                <Spinner />
              ) : connected ? (
                <CheckCircle2 className="text-primary" />
              ) : (
                <AlertCircle />
              )}
              {connected === null
                ? "Đang kiểm tra AI"
                : connected
                  ? "AI sẵn sàng"
                  : "Chưa kết nối AI"}
            </Badge>
          </div>
        </div>
      </header>

      <main className="mx-auto flex min-h-0 w-full max-w-[1680px] flex-1 flex-col gap-2.5 p-2.5 md:p-3 lg:overflow-hidden">
        <SourceToolbar
          source={source}
          file={file}
          cameraUrl={cameraUrl}
          limitMinutes={limitMinutes}
          limitSeconds={limitSeconds}
          tracking={tracking}
          sessionId={sessionId}
          running={running}
          isPending={isPending}
          framePending={framePending}
          switchingModel={switchingModel}
          done={!!result?.done}
          canStart={canStart}
          fileInputRef={fileInputRef}
          onSourceChange={changeSource}
          onFileChoose={chooseFile}
          onCameraUrlChange={setCameraUrl}
          onLimitMinutesChange={setLimitMinutes}
          onLimitSecondsChange={setLimitSeconds}
          onTrackingChange={(checked) => {
            setTracking(checked);
            if (sessionMetrics.current) {
              sessionMetrics.current = {
                ...sessionMetrics.current,
                frames: 0,
                sumInferenceMs: 0,
                sumProcessingFps: 0,
                sumDetections: 0,
                lastFrame: null,
              };
            }
            setResult((previous) =>
              previous ? { ...previous, counts: EMPTY_COUNTS } : null,
            );
          }}
          onStart={startAnalysis}
          onPause={() => setRunning(false)}
          onStop={stopAnalysis}
        />

        {error && (
          <Alert variant="destructive" className="shrink-0">
            <AlertCircle />
            <AlertTitle>Chưa thể hoàn tất thao tác</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
            <AlertAction>
              <Button
                variant="ghost"
                size="icon-xs"
                aria-label="Đóng thông báo lỗi"
                onClick={() => setError(null)}
              >
                <X />
              </Button>
            </AlertAction>
          </Alert>
        )}

        <div className="grid min-h-0 flex-1 grid-cols-1 gap-2.5 lg:grid-cols-[276px_minmax(0,1fr)_268px] xl:grid-cols-[296px_minmax(0,1fr)_288px]">
          <aside
            className="order-2 min-h-0 lg:order-1"
            aria-label="Thống kê phương tiện"
          >
            <VehicleStatsPanel counts={counts} uniqueMode={uniqueMode} />
          </aside>

          <section
            className="order-1 flex min-h-0 flex-col lg:order-2"
            aria-label="Khung hình giám sát"
          >
            <Card
              size="sm"
              className="flex h-full min-h-0 flex-col [--card-spacing:--spacing(3)]"
            >
              <CardHeader className="border-b">
                <CardTitle className="flex items-center gap-2 text-sm">
                  <Video className="size-4 text-primary" />
                  Khung hình giám sát
                </CardTitle>
                <CardDescription className="truncate text-xs">
                  {source === "camera"
                    ? cameraUrl.trim() || "Nguồn camera RTSP"
                    : (file?.name ?? "Chưa chọn nguồn dữ liệu")}
                </CardDescription>
                <CardAction>
                  <Badge variant={running ? "default" : "secondary"}>
                    {statusLabel}
                  </Badge>
                </CardAction>
              </CardHeader>

              <CardContent className="flex min-h-0 flex-1 flex-col gap-3">
                <FrameCanvas
                  image={image}
                  roi={roi}
                  source={source}
                  disabled={locked}
                  onROIChange={changeROI}
                  onPickFile={
                    source !== "camera"
                      ? () => fileInputRef.current?.click()
                      : undefined
                  }
                />
              </CardContent>

              <CardFooter className="flex flex-wrap items-center justify-between gap-3 border-t text-xs text-muted-foreground">
                <div className="flex flex-wrap items-center gap-2">
                  <Badge
                    variant="outline"
                    className={
                      roi
                        ? "border-primary/30 bg-accent text-accent-foreground"
                        : undefined
                    }
                  >
                    {roi
                      ? `ROI (${(roi.x1 * 100).toFixed(0)}%, ${(roi.y1 * 100).toFixed(0)}%) – (${(roi.x2 * 100).toFixed(0)}%, ${(roi.y2 * 100).toFixed(0)}%)`
                      : "Vùng đếm: toàn khung hình"}
                  </Badge>
                  <Tooltip>
                    <TooltipTrigger
                      render={
                        <Button
                          variant="ghost"
                          size="xs"
                          disabled={!roi || locked}
                          onClick={() => changeROI(null)}
                        />
                      }
                    >
                      <X data-icon="inline-start" />
                      Xóa ROI
                    </TooltipTrigger>
                    <TooltipContent>
                      Đặt lại vùng đếm về toàn bộ khung hình
                    </TooltipContent>
                  </Tooltip>
                </div>

                {source === "video" && result ? (
                  <div className="flex min-w-44 items-center gap-2.5">
                    <Progress
                      value={progress}
                      aria-label="Tiến độ xử lý video"
                      className="w-28 gap-0 [&_[data-slot=progress-track]]:h-1.5"
                    />
                    <span className="whitespace-nowrap tabular-nums">
                      {result.frame_index}/{result.total_frames || "—"} (
                      {progress.toFixed(0)}%)
                    </span>
                  </div>
                ) : (
                  <span className="truncate">
                    {running
                      ? "Tạm dừng để chỉnh lại ROI hoặc ByteTrack"
                      : "Kéo chuột trên khung hình để vẽ vùng đếm ROI"}
                  </span>
                )}
              </CardFooter>
            </Card>
          </section>

          <aside
            className="order-3 min-h-0"
            aria-label="Thông số mô hình"
          >
            <ModelSpecsPanel
              model={model}
              result={result}
              connected={connected}
              source={source}
              tracking={tracking}
            />
          </aside>
        </div>

        <RecordsPanel records={records} onClear={clearRunRecords} />
      </main>
    </div>
  );
}
