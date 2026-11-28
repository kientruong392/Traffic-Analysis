"use client";

import { Cpu } from "lucide-react";
import { cn } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableRow } from "@/components/ui/table";
import type { AnalysisResult, ModelInfo, SourceType } from "@/lib/traffic";

type Props = {
  model: ModelInfo | null;
  result: AnalysisResult | null;
  connected: boolean | null;
  source: SourceType;
  tracking: boolean;
};

export function ModelSpecsPanel({
  model,
  result,
  connected,
  source,
  tracking,
}: Props) {
  const rows: Array<{ label: string; value: string; loading?: boolean }> = [
    { label: "Mô hình", value: model?.name ?? "—", loading: connected === null },
    {
      label: "Số tham số",
      value: model ? `${(model.parameters / 1_000_000).toFixed(2)} M` : "—",
      loading: connected === null,
    },
    {
      label: "Thiết bị",
      value: model?.device.toUpperCase() ?? "—",
      loading: connected === null,
    },
    {
      label: "Đầu vào YOLO",
      value: model ? `${model.input_size} px` : "—",
      loading: connected === null,
    },
    {
      label: "Mô hình +3 xe",
      value: model
        ? model.extra_enabled
          ? `${model.extra_input_size ?? 416}px · 1/${model.extra_stride ?? 4}f`
          : "Tắt"
        : "—",
      loading: connected === null,
    },
    {
      label: "Ngưỡng tin cậy",
      value: model ? `${Math.round(model.confidence * 100)}%` : "—",
      loading: connected === null,
    },
    {
      label: "Tracker",
      value: source !== "image" && tracking ? "ByteTrack" : "Tắt",
    },
    {
      label: "Độ phân giải",
      value: result ? `${result.width} × ${result.height}` : "—",
    },
    {
      label: "Thời gian YOLO",
      value: result?.inference_ms ? `${result.inference_ms.toFixed(1)} ms` : "—",
    },
    {
      label: "Tốc độ xử lý AI",
      value: result?.processing_fps
        ? `${result.processing_fps.toFixed(1)} FPS`
        : "—",
    },
    {
      label: "FPS nguồn",
      value: result?.source_fps ? result.source_fps.toFixed(1) : "—",
    },
    {
      label: "Xe / khung hình",
      value: result ? String(result.detections) : "—",
    },
  ];

  return (
    <Card
      size="sm"
      className="flex h-full min-h-0 flex-col [--card-spacing:--spacing(3)]"
    >
      <CardHeader className="border-b">
        <CardTitle className="flex items-center gap-1.5 text-sm">
          <Cpu className="size-4 shrink-0 text-primary" />
          Thông số mô hình
        </CardTitle>
        <CardDescription className="text-xs">
          Dữ liệu thực từ Vision Engine
        </CardDescription>
        <CardAction>
          <Badge
            variant="outline"
            className={
              model
                ? "border-primary/30 bg-accent text-accent-foreground"
                : undefined
            }
          >
            {model ? model.device.toUpperCase() : "—"}
          </Badge>
        </CardAction>
      </CardHeader>

      <CardContent className="min-h-0 flex-1 px-0">
        <ScrollArea className="h-full px-3">
          <Table>
            <TableBody>
              {rows.map(({ label, value, loading }) => (
                <TableRow key={label}>
                  <TableCell className="py-1.5 pl-0 text-xs text-muted-foreground">
                    {label}
                  </TableCell>
                  <TableCell
                    className={cn(
                      "py-1.5 pr-0 text-right text-xs font-medium tabular-nums",
                      (label === "Tracker" && value === "ByteTrack") ||
                        (label === "Mô hình +3 xe" &&
                          value !== "Tắt" &&
                          value !== "—")
                        ? "text-primary"
                        : undefined,
                    )}
                  >
                    {loading ? (
                      <Skeleton className="ml-auto h-3.5 w-16" />
                    ) : (
                      value
                    )}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </ScrollArea>
      </CardContent>
    </Card>
  );
}
