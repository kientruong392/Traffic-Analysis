"use client";

import {
  Activity,
  Ambulance,
  Bike,
  Bus,
  Car,
  CarTaxiFront,
  Truck,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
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

// Màu swatch khớp chính xác với bảng VEHICLE_COLORS (BGR -> RGB Hex) trong vision-engine/config.py.
const BASE_VEHICLES = [
  { key: "bicycle", label: "Xe đạp", icon: Bike, tag: "#1", swatch: "#E664B4" },
  { key: "car", label: "Ô tô", icon: Car, tag: "#2", swatch: "#3C8CEB" },
  {
    key: "motorcycle",
    label: "Xe máy",
    icon: Bike,
    tag: "#3",
    swatch: "#1EBEAA",
  },
  { key: "bus", label: "Xe buýt", icon: Bus, tag: "#5", swatch: "#F0B428" },
  { key: "truck", label: "Xe tải", icon: Truck, tag: "#7", swatch: "#A078DC" },
] as const;

const EXTRA_VEHICLES = [
  {
    key: "ambulance",
    label: "Cứu thương",
    icon: Ambulance,
    tag: "Extra",
    swatch: "#F53C3C",
  },
  {
    key: "van",
    label: "Xe van",
    icon: Truck,
    tag: "Extra",
    swatch: "#78C85A",
  },
  {
    key: "taxi",
    label: "Taxi",
    icon: CarTaxiFront,
    tag: "Extra",
    swatch: "#FFDC1E",
  },
] as const;

type Props = {
  counts: VehicleCounts;
  uniqueMode: boolean;
  showExtra: boolean;
};

export function VehicleStatsPanel({ counts, uniqueMode, showExtra }: Props) {
  const displayedVehicles = showExtra
    ? [...BASE_VEHICLES, ...EXTRA_VEHICLES]
    : BASE_VEHICLES;
  const total = displayedVehicles.reduce(
    (sum, item) => sum + (counts[item.key] ?? 0),
    0,
  );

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

      <CardContent className="flex min-h-0 flex-1 flex-col gap-2">
        <Item
          variant="outline"
          size="xs"
          className="border-primary/20 bg-accent/70 py-2"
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
            {displayedVehicles.map(({ key, label, icon: Icon, tag, swatch }) => {
              const count = counts[key] ?? 0;
              const share = total > 0 ? Math.round((count / total) * 100) : 0;

              return (
                <Item
                  key={key}
                  variant="outline"
                  size="xs"
                  className="relative gap-y-1 overflow-hidden py-1.5 pl-4"
                >
                  <span
                    aria-hidden="true"
                    className="absolute inset-y-1.5 left-1 w-1 rounded-full"
                    style={{ backgroundColor: swatch }}
                  />
                  <ItemMedia
                    variant="icon"
                    style={{ color: count > 0 ? swatch : undefined }}
                    className={count > 0 ? undefined : "text-muted-foreground"}
                  >
                    <Icon />
                  </ItemMedia>
                  <ItemContent className="min-w-0">
                    <ItemTitle className="text-xs font-medium">
                      {label}
                      <span className="font-normal text-muted-foreground">
                        {tag}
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
    </Card>
  );
}
