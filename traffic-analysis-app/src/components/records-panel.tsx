"use client";

import { useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  ChevronDown,
  ChevronUp,
  History,
  Maximize2,
  Trash2,
} from "lucide-react";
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
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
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

function RecordsTable({ records }: { records: RunRecord[] }) {
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead className="h-8 px-2 text-xs">Lượt</TableHead>
          <TableHead className="h-8 px-2 text-xs">Mô hình</TableHead>
          <TableHead className="h-8 px-2 text-xs">Nguồn & Cấu hình</TableHead>
          <TableHead className="h-8 px-2 text-right text-xs">
            YOLO (ms)
          </TableHead>
          <TableHead className="h-8 px-2 text-right text-xs">FPS AI</TableHead>
          <TableHead className="h-8 px-2 text-right text-xs">
            Xe / frame
          </TableHead>
          <TableHead className="h-8 px-2 text-right text-xs">Tổng xe</TableHead>
          <TableHead className="h-8 px-2 text-xs">
            Chi tiết (Ô tô / Xe máy / Buýt / Tải / Đạp)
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
              <TableCell className="px-2 py-1.5 text-xs">
                <div className="flex items-center gap-1.5">
                  <span className="font-medium tabular-nums">
                    #{record.runNumber}
                  </span>
                  {index === 0 && (
                    <Badge variant="outline" className="h-4 px-1.5 text-[10px]">
                      Mốc
                    </Badge>
                  )}
                </div>
                <div className="text-[11px] text-muted-foreground tabular-nums">
                  {record.createdAt}
                </div>
              </TableCell>

              <TableCell className="px-2 py-1.5 text-xs">
                <div className="flex items-center gap-1.5">
                  <Badge
                    variant="outline"
                    className="border-primary/30 bg-accent text-accent-foreground"
                  >
                    {record.modelName}
                  </Badge>
                </div>
                <div className="mt-0.5 text-[11px] text-muted-foreground tabular-nums">
                  {record.parametersM !== null
                    ? `${record.parametersM.toFixed(2)}M`
                    : "—"}{" "}
                  · {record.device}
                  {record.inputSize ? ` · ${record.inputSize}px` : ""}
                </div>
              </TableCell>

              <TableCell className="max-w-56 px-2 py-1.5 text-xs">
                <div className="truncate font-medium" title={record.sourceName}>
                  {record.sourceName}
                </div>
                <div className="truncate text-[11px] text-muted-foreground tabular-nums">
                  {durationText}
                  {record.limitLabel ? ` · Giới hạn ${record.limitLabel}` : ""}
                  {" · "}
                  {record.resolution}
                  {" · "}
                  {record.tracking ? "ByteTrack" : "Tắt track"}
                  {" · "}
                  {record.roiLabel}
                </div>
              </TableCell>

              <TableCell className="px-2 py-1.5 text-right text-xs tabular-nums">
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

              <TableCell className="px-2 py-1.5 text-right text-xs tabular-nums">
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

              <TableCell className="px-2 py-1.5 text-right text-xs tabular-nums">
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

              <TableCell className="px-2 py-1.5 text-right text-xs tabular-nums">
                <div className="flex items-center justify-end gap-1.5">
                  <span className="font-semibold">{record.totalVehicles}</span>
                  <DeltaIndicator
                    current={record.totalVehicles}
                    previous={previous?.totalVehicles}
                  />
                </div>
              </TableCell>

              <TableCell className="px-2 py-1.5 text-xs text-muted-foreground tabular-nums">
                {record.counts.car} / {record.counts.motorcycle} /{" "}
                {record.counts.bus} / {record.counts.truck} /{" "}
                {record.counts.bicycle}
              </TableCell>
            </TableRow>
          );
        })}
      </TableBody>
    </Table>
  );
}

export function RecordsPanel({ records, onClear }: Props) {
  const [collapsed, setCollapsed] = useState(false);
  const showTable = records.length > 0 && !collapsed;

  return (
    <Card size="sm" className="shrink-0 [--card-spacing:--spacing(2.5)]">
      <CardHeader className={showTable ? "border-b" : undefined}>
        <CardTitle className="flex items-center gap-2 text-xs font-semibold">
          <History className="size-3.5 text-primary" />
          Lịch sử so sánh hiệu năng
          <Badge variant="secondary" className="tabular-nums">
            {records.length}/{MAX_RECORDS}
          </Badge>
        </CardTitle>
        <CardDescription className="text-xs">
          {records.length === 0
            ? "Dừng hoặc chạy xong một lượt để tự động lưu record (tối đa 10 lượt theo FIFO) và so sánh với lượt ngay trước."
            : "So sánh mỗi lượt với lượt liền trước: xanh ↑ tốt hơn, đỏ ↓ kém hơn."}
        </CardDescription>
        <CardAction className="flex items-center gap-1.5">
          {records.length > 0 && (
            <>
              <Dialog>
                <DialogTrigger
                  render={
                    <Button variant="ghost" size="xs">
                      <Maximize2 data-icon="inline-start" />
                      Mở rộng
                    </Button>
                  }
                />
                <DialogContent className="sm:max-w-[92vw]">
                  <DialogHeader>
                    <DialogTitle>
                      Bảng so sánh hiệu năng ({records.length}/{MAX_RECORDS}{" "}
                      lượt)
                    </DialogTitle>
                    <DialogDescription>
                      Mỗi lượt được so sánh trực tiếp với lượt liền trước đó
                      (thời gian YOLO thấp hơn là tốt hơn; FPS AI và số lượng
                      nhận diện cao hơn là tốt hơn).
                    </DialogDescription>
                  </DialogHeader>
                  <ScrollArea className="max-h-[65vh] w-full">
                    <RecordsTable records={records} />
                    <ScrollBar orientation="horizontal" />
                  </ScrollArea>
                </DialogContent>
              </Dialog>

              <Button
                variant="ghost"
                size="xs"
                onClick={() => setCollapsed((prev) => !prev)}
              >
                {collapsed ? (
                  <>
                    <ChevronUp data-icon="inline-start" />
                    Hiện bảng
                  </>
                ) : (
                  <>
                    <ChevronDown data-icon="inline-start" />
                    Thu gọn
                  </>
                )}
              </Button>
            </>
          )}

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

      {showTable && (
        <CardContent className="px-0">
          <ScrollArea className="h-36 w-full px-2.5">
            <RecordsTable records={records} />
            <ScrollBar orientation="horizontal" />
          </ScrollArea>
        </CardContent>
      )}
    </Card>
  );
}
