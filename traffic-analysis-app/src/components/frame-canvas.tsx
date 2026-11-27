"use client";

import { useEffect, useRef, useState, type PointerEvent } from "react";
import { Camera, ImagePlus, Upload, Video } from "lucide-react";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import {
  Empty,
  EmptyContent,
  EmptyDescription,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
} from "@/components/ui/empty";
import type { ROI, SourceType } from "@/lib/traffic";

type Props = {
  image: string | null;
  roi: ROI | null;
  source: SourceType;
  disabled: boolean;
  onROIChange: (roi: ROI | null) => void;
  onPickFile?: () => void;
};

export function FrameCanvas({
  image,
  roi,
  source,
  disabled,
  onROIChange,
  onPickFile,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const startRef = useRef<{ x: number; y: number } | null>(null);
  const [draft, setDraft] = useState<ROI | null>(null);

  // Vẽ ở độ phân giải gốc. CSS thu nhỏ canvas và giữ nguyên tỷ lệ ảnh.
  useEffect(() => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context || !image) return;

    function draw(picture: HTMLImageElement) {
      if (!canvas || !context) return;
      if (canvas.width !== picture.naturalWidth)
        canvas.width = picture.naturalWidth;
      if (canvas.height !== picture.naturalHeight)
        canvas.height = picture.naturalHeight;
      context.drawImage(picture, 0, 0);
      const box = draft ?? roi;
      if (!box) return;
      const x = box.x1 * canvas.width;
      const y = box.y1 * canvas.height;
      const width = (box.x2 - box.x1) * canvas.width;
      const height = (box.y2 - box.y1) * canvas.height;
      const lineWidth = Math.max(2, canvas.width / 480);
      context.fillStyle = "rgba(22, 163, 74, 0.16)";
      context.fillRect(x, y, width, height);
      context.strokeStyle = "#22c55e";
      context.lineWidth = lineWidth;
      context.setLineDash([lineWidth * 4, lineWidth * 2]);
      context.strokeRect(x, y, width, height);
      context.setLineDash([]);
      const fontSize = Math.max(14, Math.round(canvas.width / 60));
      context.font = `600 ${fontSize}px sans-serif`;
      const labelPaddingX = Math.max(6, Math.round(fontSize * 0.45));
      const labelHeight = Math.round(fontSize * 1.4);
      const labelWidth = context.measureText("ROI").width + labelPaddingX * 2;
      const labelY = y >= labelHeight ? y - labelHeight : y;
      context.fillStyle = "#15803d";
      context.fillRect(x, labelY, labelWidth, labelHeight);
      context.fillStyle = "#ffffff";
      context.fillText("ROI", x + labelPaddingX, labelY + fontSize * 1.05);
    }

    if (imageRef.current?.src === image && imageRef.current.complete) {
      draw(imageRef.current);
      return;
    }
    const picture = new window.Image();
    picture.onload = () => {
      imageRef.current = picture;
      draw(picture);
    };
    picture.src = image;
    // Không cho ảnh cũ ghi đè khi frame mới đã đến.
    return () => {
      picture.onload = null;
    };
  }, [image, roi, draft]);

  function getPoint(event: PointerEvent<HTMLCanvasElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    return {
      x: Math.min(1, Math.max(0, (event.clientX - bounds.left) / bounds.width)),
      y: Math.min(1, Math.max(0, (event.clientY - bounds.top) / bounds.height)),
    };
  }

  function rectangle(event: PointerEvent<HTMLCanvasElement>): ROI | null {
    const start = startRef.current;
    if (!start) return null;
    const end = getPoint(event);
    return {
      x1: Math.min(start.x, end.x),
      y1: Math.min(start.y, end.y),
      x2: Math.max(start.x, end.x),
      y2: Math.max(start.y, end.y),
    };
  }

  if (!image) {
    const EmptyIcon =
      source === "camera" ? Camera : source === "video" ? Video : ImagePlus;

    return (
      <Empty className="min-h-64 flex-1 border bg-muted/40 p-6">
        <EmptyHeader>
          <EmptyMedia variant="icon" className="bg-accent text-primary">
            <EmptyIcon />
          </EmptyMedia>
          <EmptyTitle>
            {source === "camera"
              ? "Chưa kết nối luồng camera"
              : source === "video"
                ? "Chưa chọn video giao thông"
                : "Chưa chọn ảnh giao thông"}
          </EmptyTitle>
          <EmptyDescription>
            {source === "camera"
              ? "Nhập địa chỉ RTSP ở thanh công cụ phía trên rồi bấm Kết nối camera để lấy khung xem trước."
              : "Chọn tệp từ thanh công cụ phía trên hoặc bấm nút bên dưới. Sau khi có ảnh xem trước, kéo chuột để vẽ vùng đếm ROI."}
          </EmptyDescription>
        </EmptyHeader>
        {source !== "camera" && onPickFile && (
          <EmptyContent>
            <Button
              variant="outline"
              size="sm"
              disabled={disabled}
              onClick={onPickFile}
            >
              <Upload data-icon="inline-start" />
              {source === "video" ? "Chọn video" : "Chọn ảnh"}
            </Button>
          </EmptyContent>
        )}
      </Empty>
    );
  }

  return (
    <div className="relative flex min-h-64 flex-1 items-center justify-center overflow-hidden rounded-xl border bg-foreground">
      <canvas
        ref={canvasRef}
        aria-label="Khung hình nhận diện. Kéo chuột để vẽ vùng đếm ROI; dùng nút Xóa ROI để đếm toàn khung."
        className={cn(
          "block h-auto max-h-full w-auto max-w-full touch-none",
          disabled ? "cursor-default" : "cursor-crosshair",
        )}
        onPointerDown={(event) => {
          if (disabled || event.button !== 0) return;
          event.currentTarget.setPointerCapture(event.pointerId);
          startRef.current = getPoint(event);
          setDraft(null);
        }}
        onPointerMove={(event) => {
          if (startRef.current) setDraft(rectangle(event));
        }}
        onPointerUp={(event) => {
          const box = rectangle(event);
          if (box && box.x2 - box.x1 > 0.01 && box.y2 - box.y1 > 0.01)
            onROIChange(box);
          startRef.current = null;
          setDraft(null);
          if (event.currentTarget.hasPointerCapture(event.pointerId))
            event.currentTarget.releasePointerCapture(event.pointerId);
        }}
        onPointerCancel={() => {
          startRef.current = null;
          setDraft(null);
        }}
      />
    </div>
  );
}
