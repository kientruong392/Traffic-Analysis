"use client";

import { cn } from "@/lib/utils";
import { Activity, Bike, Bus, Car, Truck } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  Item,
  ItemActions,
  ItemContent,
  ItemDescription,
  ItemFooter,
  ItemGroup,
  ItemMedia,
  ItemTitle,
} from "@/components/ui/item";
import { Progress } from "@/components/ui/progress";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Separator } from "@/components/ui/separator";
import type { VehicleCounts } from "@/lib/traffic";

const VEHICLES = [
  { key: "car", label: "Ô tô", icon: Car, classId: 2 },
  { key: "motorcycle", label: "Xe máy", icon: Bike, classId: 3 },
  { key: "bus", label: "Xe buýt", icon: Bus, classId: 5 },
  { key: "truck", label: "Xe tải", icon: Truck, classId: 7 },
  { key: "bicycle", label: "Xe đạp", icon: Bike, classId: 1 },
] as const;

type Props = {
  counts: VehicleCounts;
  uniqueMode: boolean;
};

export function VehicleStatsPanel({ counts, uniqueMode }: Props) {
  const total = Object.values(counts).reduce((sum, count) => sum + count, 0);

  return (
    <Card
      size="sm"
      className="flex h-full min-h-0 flex-col [--card-spacing:--spacing(3)]"
    >
      <CardHeader className="border-b">
        <CardTitle className="flex items-center gap-1.5 text-sm">
          <Activity className="size-4 shrink-0 text-primary" />
          Thống kê phương tiện
        </CardTitle>
        <CardDescription className="text-xs">
          {uniqueMode
            ? "Số xe đã đi qua vùng đếm"
            : "Số xe hiện diện trong vùng đếm"}
        </CardDescription>
        <CardAction>
          <Badge variant={uniqueMode ? "default" : "secondary"}>
            {uniqueMode ? "Cộng dồn" : "Theo frame"}
          </Badge>
        </CardAction>
      </CardHeader>

      <CardContent className="flex min-h-0 flex-1 flex-col gap-2.5">
        <Item
          variant="outline"
          size="xs"
          className="border-primary/20 bg-accent/70"
        >
          <ItemContent className="gap-0">
            <ItemDescription className="text-xs text-accent-foreground/80">
              Tổng phương tiện
            </ItemDescription>
            <ItemTitle className="text-2xl font-semibold tabular-nums tracking-tight text-accent-foreground">
              {total}
            </ItemTitle>
          </ItemContent>
          <ItemActions>
            <Badge
              variant="outline"
              className="border-primary/25 bg-background text-primary"
            >
              xe
            </Badge>
          </ItemActions>
        </Item>

        <Separator />

        <ScrollArea className="min-h-0 flex-1">
          <ItemGroup className="gap-1.5 pr-1">
            {VEHICLES.map(({ key, label, icon: Icon, classId }) => {
              const count = counts[key];
              const share = total > 0 ? Math.round((count / total) * 100) : 0;

              return (
                <Item key={key} variant="outline" size="xs" className="gap-y-1.5">
                  <ItemMedia
                    variant="icon"
                    className={cn(
                      count > 0 ? "text-primary" : "text-muted-foreground",
                    )}
                  >
                    <Icon />
                  </ItemMedia>
                  <ItemContent className="min-w-0">
                    <ItemTitle className="text-xs font-medium">
                      {label}
                      <span className="font-normal text-muted-foreground">
                        #{classId}
                      </span>
                    </ItemTitle>
                  </ItemContent>
                  <ItemActions className="gap-2">
                    <span className="text-sm font-semibold tabular-nums">
                      {count}
                    </span>
                    <span className="w-8 text-right text-xs text-muted-foreground tabular-nums">
                      {share}%
                    </span>
                  </ItemActions>
                  <ItemFooter>
                    <Progress
                      value={share}
                      aria-label={`Tỷ lệ ${label}`}
                      className="w-full gap-0 [&_[data-slot=progress-track]]:h-1"
                    />
                  </ItemFooter>
                </Item>
              );
            })}
          </ItemGroup>
        </ScrollArea>
      </CardContent>

      <CardFooter className="border-t text-xs text-muted-foreground">
        {uniqueMode
          ? "Mỗi ID chỉ tính một lần, kể cả khi xe quay lại ROI."
          : "Không cộng dồn giữa các frame khi tắt ByteTrack."}
      </CardFooter>
    </Card>
  );
}
