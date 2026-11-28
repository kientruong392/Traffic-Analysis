"use client";

import type { RefObject } from "react";
import {
  Camera,
  Cpu,
  ImagePlus,
  Link2,
  Pause,
  Play,
  RotateCcw,
  Square,
  Timer,
  Upload,
  Video,
  X,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { ButtonGroup } from "@/components/ui/button-group";
import { Card, CardContent } from "@/components/ui/card";
import { Field, FieldLabel } from "@/components/ui/field";
import {
  InputGroup,
  InputGroupAddon,
  InputGroupButton,
  InputGroupInput,
  InputGroupText,
} from "@/components/ui/input-group";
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
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import type { ModelOption, SourceType } from "@/lib/traffic";

type Props = {
  source: SourceType;
  file: File | null;
  cameraUrl: string;
  limitMinutes: string;
  limitSeconds: string;
  tracking: boolean;
  sessionId: string | null;
  running: boolean;
  isPending: boolean;
  framePending: boolean;
  connected: boolean | null;
  switchingModel: boolean;
  activeModelId: string;
  modelOptions: ModelOption[];
  done: boolean;
  canStart: boolean;
  fileInputRef: RefObject<HTMLInputElement | null>;
  onSourceChange: (value: string) => void;
  onFileChoose: (file: File | undefined) => void;
  onCameraUrlChange: (url: string) => void;
  onModelChange: (modelId: string) => void;
  onLimitMinutesChange: (value: string) => void;
  onLimitSecondsChange: (value: string) => void;
  onTrackingChange: (checked: boolean) => void;
  onStart: () => void;
  onPause: () => void;
  onStop: () => void;
};

function formatFileSize(bytes: number) {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function sanitizeDigits(value: string, max: number) {
  const cleaned = value.replace(/\D/g, "").slice(0, 3);
  if (cleaned === "") return "";
  return String(Math.min(max, Number(cleaned)));
}

export function SourceToolbar({
  source,
  file,
  cameraUrl,
  limitMinutes,
  limitSeconds,
  tracking,
  sessionId,
  running,
  isPending,
  framePending,
  connected,
  switchingModel,
  activeModelId,
  modelOptions,
  done,
  canStart,
  fileInputRef,
  onSourceChange,
  onFileChoose,
  onCameraUrlChange,
  onModelChange,
  onLimitMinutesChange,
  onLimitSecondsChange,
  onTrackingChange,
  onStart,
  onPause,
  onStop,
}: Props) {
  const locked = running || isPending || framePending || switchingModel;
  const sourceLocked = locked || !!sessionId;
  const trackingDisabled = locked || source === "image";
  const modelDisabled = !connected || sourceLocked;
  const busy = isPending || framePending;

  const modelSelectItems = modelOptions.map((item) => ({
    value: item.id,
    label: item.name,
  }));

  const accept =
    source === "image"
      ? "image/jpeg,image/png,image/webp"
      : "video/mp4,video/webm,video/quicktime,video/x-msvideo";

  const fileDisplayValue = file
    ? `${file.name} (${formatFileSize(file.size)})`
    : "";

  const startLabel = busy
    ? "Đang xử lý…"
    : sessionId
      ? "Tiếp tục"
      : source === "camera"
        ? "Kết nối camera"
        : done
          ? "Phân tích lại"
          : "Bắt đầu";

  return (
    <Card size="sm" className="shrink-0 [--card-spacing:--spacing(2.5)]">
      <CardContent className="flex flex-wrap items-center gap-2.5">
        <Tabs value={source} onValueChange={onSourceChange}>
          <TabsList aria-label="Chọn loại nguồn dữ liệu">
            <TabsTrigger value="image" disabled={sourceLocked}>
              <ImagePlus />
              Ảnh
            </TabsTrigger>
            <TabsTrigger value="video" disabled={sourceLocked}>
              <Video />
              Video
            </TabsTrigger>
            <TabsTrigger value="camera" disabled={sourceLocked}>
              <Camera />
              Camera RTSP
            </TabsTrigger>
          </TabsList>
        </Tabs>

        <div className="min-w-48 flex-1">
          {source === "camera" ? (
            <InputGroup>
              <InputGroupAddon>
                <InputGroupText>
                  <Link2 />
                </InputGroupText>
              </InputGroupAddon>
              <InputGroupInput
                id="camera-url"
                placeholder="rtsp://192.168.1.10:554/stream"
                value={cameraUrl}
                disabled={sourceLocked}
                onChange={(event) => onCameraUrlChange(event.target.value)}
                autoComplete="off"
                aria-label="URL Camera RTSP"
              />
              {cameraUrl && !sourceLocked && (
                <InputGroupAddon align="inline-end">
                  <InputGroupButton
                    size="icon-xs"
                    aria-label="Xóa địa chỉ camera"
                    onClick={() => onCameraUrlChange("")}
                  >
                    <X />
                  </InputGroupButton>
                </InputGroupAddon>
              )}
            </InputGroup>
          ) : (
            <>
              <input
                ref={fileInputRef}
                id={source === "image" ? "image-file" : "video-file"}
                type="file"
                accept={accept}
                disabled={sourceLocked}
                className="sr-only"
                onChange={(event) => {
                  onFileChoose(event.target.files?.[0]);
                  event.currentTarget.value = "";
                }}
              />
              <InputGroup>
                <InputGroupAddon>
                  <InputGroupText>
                    {source === "image" ? <ImagePlus /> : <Video />}
                  </InputGroupText>
                </InputGroupAddon>
                <InputGroupInput
                  readOnly
                  value={fileDisplayValue}
                  placeholder={
                    source === "image"
                      ? "Chọn ảnh JPG, PNG, WebP (tối đa 50 MB)"
                      : "Chọn video MP4, WebM, MOV, AVI (tối đa 50 MB)"
                  }
                  disabled={sourceLocked}
                  className="cursor-pointer"
                  aria-label={
                    source === "image"
                      ? "Tệp ảnh giao thông"
                      : "Tệp video giao thông"
                  }
                  onClick={() => {
                    if (!sourceLocked) fileInputRef.current?.click();
                  }}
                />
                <InputGroupAddon align="inline-end">
                  <InputGroupButton
                    variant="secondary"
                    disabled={sourceLocked}
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <Upload data-icon="inline-start" />
                    Chọn tệp
                  </InputGroupButton>
                </InputGroupAddon>
              </InputGroup>
            </>
          )}
        </div>

        <Tooltip>
          <TooltipTrigger render={<div className="flex shrink-0 items-center" />}>
            <Select
              items={modelSelectItems}
              value={activeModelId}
              disabled={modelDisabled}
              onValueChange={(value) => {
                if (value) onModelChange(value);
              }}
            >
              <SelectTrigger
                aria-label="Chọn mô hình YOLO"
                className="min-w-34"
              >
                {switchingModel ? <Spinner /> : <Cpu className="text-primary" />}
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
            {!connected
              ? "Chưa kết nối được Vision Engine"
              : sessionId
                ? "Kết thúc phiên hiện tại trước khi đổi mô hình YOLO"
                : "Chọn mô hình YOLO sử dụng để nhận diện"}
          </TooltipContent>
        </Tooltip>

        {source === "video" && (
          <Tooltip>
            <TooltipTrigger
              render={
                <div
                  role="group"
                  aria-label="Giới hạn thời gian chạy video"
                  className="flex shrink-0 items-center"
                />
              }
            >
              <InputGroup className="w-auto">
                <InputGroupAddon>
                  <InputGroupText>
                    <Timer />
                  </InputGroupText>
                </InputGroupAddon>
                <InputGroupInput
                  id="video-limit-minutes"
                  inputMode="numeric"
                  placeholder="00"
                  value={limitMinutes}
                  disabled={sourceLocked}
                  aria-label="Phút"
                  className="w-10 px-1 text-center text-xs tabular-nums"
                  onChange={(event) =>
                    onLimitMinutesChange(sanitizeDigits(event.target.value, 120))
                  }
                />
                <InputGroupText className="px-0.5 text-xs">ph</InputGroupText>
                <InputGroupInput
                  id="video-limit-seconds"
                  inputMode="numeric"
                  placeholder="00"
                  value={limitSeconds}
                  disabled={sourceLocked}
                  aria-label="Giây"
                  className="w-10 px-1 text-center text-xs tabular-nums"
                  onChange={(event) =>
                    onLimitSecondsChange(sanitizeDigits(event.target.value, 59))
                  }
                />
                <InputGroupAddon align="inline-end">
                  <InputGroupText className="text-xs">giây</InputGroupText>
                </InputGroupAddon>
              </InputGroup>
            </TooltipTrigger>
            <TooltipContent>
              Giới hạn thời lượng video cần chạy (phút : giây). Để trống hoặc 0
              để chạy hết video; nếu hết video trước thời gian đặt sẽ tự dừng.
            </TooltipContent>
          </Tooltip>
        )}

        <Separator orientation="vertical" className="hidden h-6 xl:block" />

        <Tooltip>
          <TooltipTrigger
            render={
              <Field
                orientation="horizontal"
                data-disabled={trackingDisabled || undefined}
                className="w-auto gap-2"
              />
            }
          >
            <Switch
              id="tracking"
              size="sm"
              checked={tracking}
              disabled={trackingDisabled}
              onCheckedChange={onTrackingChange}
            />
            <FieldLabel
              htmlFor="tracking"
              className="cursor-pointer whitespace-nowrap text-xs"
            >
              ByteTrack
            </FieldLabel>
          </TooltipTrigger>
          <TooltipContent>
            {source === "image"
              ? "ByteTrack chỉ áp dụng cho video và camera"
              : tracking
                ? "Bật — gán ID, mỗi phương tiện chỉ đếm một lần"
                : "Tắt — chỉ đếm xe hiện diện ở khung hình hiện tại"}
          </TooltipContent>
        </Tooltip>

        <ButtonGroup>
          {sessionId && (
            <Button variant="outline" disabled={isPending} onClick={onStop}>
              <Square data-icon="inline-start" />
              Kết thúc
            </Button>
          )}
          {running ? (
            <Button variant="secondary" onClick={onPause}>
              <Pause data-icon="inline-start" />
              Tạm dừng
            </Button>
          ) : (
            <Button
              disabled={!canStart || busy || switchingModel}
              onClick={onStart}
            >
              {busy ? (
                <Spinner data-icon="inline-start" />
              ) : done ? (
                <RotateCcw data-icon="inline-start" />
              ) : (
                <Play data-icon="inline-start" />
              )}
              {startLabel}
            </Button>
          )}
        </ButtonGroup>
      </CardContent>
    </Card>
  );
}
