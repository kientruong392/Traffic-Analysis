"use client";

import { ArrowDown, ArrowUp, History, Trash2 } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  Empty,
  EmptyDescription,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
} from "@/components/ui/empty";
import { ScrollArea, ScrollBar } from "@/components/ui/scroll-area";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { MAX_RECORDS, type RunRecord } from "@/lib/traffic";

type Props = {
  records: RunRecord[];
  showExtra: boolean;
  onClear: () => void;
};

type DeltaProps = {
  current: number;
  previous: number | undefined;
  lowerIsBetter?: boolean;
};

function DeltaIndicator({ current, previous, lowerIsBetter = false }: DeltaProps) {
  if (previous === undefined) {
    return null;
  }

  if (previous === 0) {
    if (current === 0) {
      return (
        <span className="text-[11px] text-muted-foreground tabular-nums">
          0%
        </span>
      );
    }
    const better = lowerIsBetter ? current < previous : current > previous;
    return better ? (
      <span className="inline-flex items-center gap-0.5 text-[11px] font-medium text-primary tabular-nums">
        <ArrowUp className="size-3" />
        +100%
      </span>
    ) : (
      <span className="inline-flex items-center gap-0.5 text-[11px] font-medium text-destructive tabular-nums">
        <ArrowDown className="size-3" />
        -100%
      </span>
    );
  }

  const percent =
    ((lowerIsBetter ? previous - current : current - previous) / previous) *
    100;

  if (Math.abs(percent) < 0.05) {
    return (
      <span className="text-[11px] text-muted-foreground tabular-nums">0%</span>
    );
  }

  if (percent > 0) {
    return (
      <span className="inline-flex items-center gap-0.5 text-[11px] font-medium text-primary tabular-nums">
        <ArrowUp className="size-3" />+{percent.toFixed(1)}%
      </span>
    );
  }

  return (
    <span className="inline-flex items-center gap-0.5 text-[11px] font-medium text-destructive tabular-nums">
      <ArrowDown className="size-3" />-{Math.abs(percent).toFixed(1)}%
    </span>
  );
}

export function RecordsPanel({ records, showExtra, onClear }: Props) {
  const showExtraColumns =
    showExtra ||
    records.some(
      (record) =>
        record.extra ||
        (record.counts.ambulance ?? 0) > 0 ||
        (record.counts.van ?? 0) > 0 ||
        (record.counts.taxi ?? 0) > 0,
    );

  return (
    <Card size="sm" className="[--card-spacing:--spacing(3)]">
      <CardHeader className="border-b">
        <CardTitle className="flex items-center gap-2 text-sm">
          <History className="size-4 text-primary" />
          Lịch sử so sánh hiệu năng
          <Badge variant="secondary" className="tabular-nums">
            {records.length}/{MAX_RECORDS}
          </Badge>
        </CardTitle>
        <CardDescription className="text-xs">
          Tự động lưu tối đa {MAX_RECORDS} lượt gần nhất theo quy tắc FIFO và so
          sánh mỗi lượt với lượt liền trước (xanh ↑ tốt hơn, đỏ ↓ kém hơn).
        </CardDescription>
        <CardAction>
          <Button
            variant="outline"
            size="xs"
            disabled={records.length === 0}
            onClick={onClear}
          >
            <Trash2 data-icon="inline-start" />
            Xóa tất cả
          </Button>
        </CardAction>
      </CardHeader>

      <CardContent className={records.length > 0 ? "px-0" : undefined}>
        {records.length === 0 ? (
          <Empty className="border bg-muted/35 p-8">
            <EmptyHeader>
              <EmptyMedia variant="icon" className="bg-accent text-primary">
                <History />
              </EmptyMedia>
              <EmptyTitle className="text-base">
                Chưa có bản ghi so sánh nào
              </EmptyTitle>
              <EmptyDescription>
                Chạy xong một ảnh, hết thời gian đặt cho video, hoặc bấm Kết
                thúc để lưu thông số lượt chạy vào bảng này.
              </EmptyDescription>
            </EmptyHeader>
          </Empty>
        ) : (
          <ScrollArea className="w-full px-3">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="h-9 px-2 text-xs">Lượt</TableHead>
                  <TableHead className="h-9 px-2 text-xs">Mô hình</TableHead>
                  <TableHead className="h-9 px-2 text-xs">
                    Nguồn & Cấu hình
                  </TableHead>
                  <TableHead className="h-9 px-2 text-right text-xs">
                    YOLO (ms)
                  </TableHead>
                  <TableHead className="h-9 px-2 text-right text-xs">
                    FPS AI
                  </TableHead>
                  <TableHead className="h-9 px-2 text-right text-xs">
                    Xe / frame
                  </TableHead>
                  <TableHead className="h-9 px-2 text-right text-xs">
                    Tổng xe
                  </TableHead>
                  <TableHead className="h-9 px-2 text-xs">
                    {showExtraColumns
                      ? "Chi tiết (Đạp / Ô tô / Máy / Buýt / Tải / Cứu thương / Van / Taxi)"
                      : "Chi tiết (Đạp / Ô tô / Máy / Buýt / Tải)"}
                  </TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {records.map((record, index) => {
                  const previous = index > 0 ? records[index - 1] : undefined;
                  const durationText =
                    record.sourceType === "image"
                      ? "1 ảnh"
                      : record.videoDurationSec !== null
                        ? `${record.videoDurationSec.toFixed(1)}s (${record.framesProcessed}f)`
                        : `${record.framesProcessed} frame`;

                  return (
                    <TableRow key={record.id}>
                      <TableCell className="px-2 py-2 text-xs">
                        <div className="flex items-center gap-1.5">
                          <span className="font-medium tabular-nums">
                            #{record.runNumber}
                          </span>
                          {index === 0 && (
                            <Badge
                              variant="outline"
                              className="h-4 px-1.5 text-[10px]"
                            >
                              Mốc
                            </Badge>
                          )}
                        </div>
                        <div className="text-[11px] text-muted-foreground tabular-nums">
                          {record.createdAt}
                        </div>
                      </TableCell>

                      <TableCell className="px-2 py-2 text-xs">
                        <Badge
                          variant="outline"
                          className="border-primary/30 bg-accent text-accent-foreground"
                        >
                          {record.modelName}
                        </Badge>
                        <div className="mt-0.5 text-[11px] text-muted-foreground tabular-nums">
                          {record.parametersM !== null
                            ? `${record.parametersM.toFixed(2)}M`
                            : "—"}{" "}
                          · {record.device}
                          {record.inputSize ? ` · ${record.inputSize}px` : ""}
                        </div>
                      </TableCell>

                      <TableCell className="max-w-64 px-2 py-2 text-xs">
                        <div
                          className="truncate font-medium"
                          title={record.sourceName}
                        >
                          {record.sourceName}
                        </div>
                        <div className="truncate text-[11px] text-muted-foreground tabular-nums">
                          {durationText}
                          {record.limitLabel
                            ? ` · Giới hạn ${record.limitLabel}`
                            : ""}
                          {" · "}
                          {record.resolution}
                          {" · "}
                          {record.tracking ? "ByteTrack" : "Tắt track"}
                          {" · "}
                          {record.roiLabel}
                        </div>
                      </TableCell>

                      <TableCell className="px-2 py-2 text-right text-xs tabular-nums">
                        <div className="flex items-center justify-end gap-1.5">
                          <span className="font-medium">
                            {record.avgInferenceMs.toFixed(1)} ms
                          </span>
                          <DeltaIndicator
                            current={record.avgInferenceMs}
                            previous={previous?.avgInferenceMs}
                            lowerIsBetter
                          />
                        </div>
                      </TableCell>

                      <TableCell className="px-2 py-2 text-right text-xs tabular-nums">
                        <div className="flex items-center justify-end gap-1.5">
                          <span className="font-medium">
                            {record.avgProcessingFps.toFixed(1)}
                          </span>
                          <DeltaIndicator
                            current={record.avgProcessingFps}
                            previous={previous?.avgProcessingFps}
                          />
                        </div>
                      </TableCell>

                      <TableCell className="px-2 py-2 text-right text-xs tabular-nums">
                        <div className="flex items-center justify-end gap-1.5">
                          <span className="font-medium">
                            {record.avgDetections.toFixed(1)}
                          </span>
                          <DeltaIndicator
                            current={record.avgDetections}
                            previous={previous?.avgDetections}
                          />
                        </div>
                      </TableCell>

                      <TableCell className="px-2 py-2 text-right text-xs tabular-nums">
                        <div className="flex items-center justify-end gap-1.5">
                          <span className="font-semibold">
                            {record.totalVehicles}
                          </span>
                          <DeltaIndicator
                            current={record.totalVehicles}
                            previous={previous?.totalVehicles}
                          />
                        </div>
                      </TableCell>

                      <TableCell className="px-2 py-2 text-xs text-muted-foreground tabular-nums">
                        {record.counts.bicycle ?? 0} / {record.counts.car ?? 0}{" "}
                        / {record.counts.motorcycle ?? 0} /{" "}
                        {record.counts.bus ?? 0} / {record.counts.truck ?? 0}
                        {showExtraColumns && (
                          <>
                            {" "}
                            / {record.extra ? (record.counts.ambulance ?? 0) : "—"}{" "}
                            / {record.extra ? (record.counts.van ?? 0) : "—"}{" "}
                            / {record.extra ? (record.counts.taxi ?? 0) : "—"}
                          </>
                        )}
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
            <ScrollBar orientation="horizontal" />
          </ScrollArea>
        )}
      </CardContent>
    </Card>
  );
}
