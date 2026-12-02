import { useTranslation } from "react-i18next";
import { ChevronDown, Laptop, Plus, Server, Trash2 } from "lucide-react";
import type { DeviceKind, DeviceNode } from "@/lib/api/localModels";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { cn } from "@/lib/utils";

interface DevicePickerProps {
  devices: DeviceNode[];
  activeDeviceId: string;
  onSelectDevice: (deviceId: string) => void;
  onOpenAddSsh: () => void;
  onRemoveSshDevice: (deviceId: string) => void;
}

function renderDeviceIcon(kind: DeviceKind) {
  switch (kind) {
    case "ssh":
      return <Server className="h-3.5 w-3.5 shrink-0 text-fg-2" />;
    case "local":
      return <Laptop className="h-3.5 w-3.5 shrink-0 text-fg-2" />;
    default: {
      const _exhaustive: never = kind;
      return _exhaustive;
    }
  }
}

function getSshDotClass(device: DeviceNode): string {
  if (!device.reachable) return "bg-danger";
  if (device.runtimeWarning) return "bg-warning";
  return "bg-success";
}

export function DevicePicker({
  devices,
  activeDeviceId,
  onSelectDevice,
  onOpenAddSsh,
  onRemoveSshDevice,
}: DevicePickerProps) {
  const { t } = useTranslation();
  const active =
    devices.find((d) => d.deviceId === activeDeviceId) ?? devices[0];

  if (!active) {
    return null;
  }

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          variant="neutral"
          size="compact"
          data-testid="device-picker-trigger"
          className="gap-1.5"
        >
          {renderDeviceIcon(active.kind)}
          {active.kind === "ssh" && (
            <span
              className={cn(
                "h-1.5 w-1.5 shrink-0 rounded-full",
                getSshDotClass(active),
              )}
              aria-hidden="true"
            />
          )}
          <span className="max-w-[220px] truncate">{active.displayName}</span>
          <ChevronDown className="h-3.5 w-3.5 text-fg-3" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="w-72">
        {devices.map((device) => (
          <DropdownMenuItem
            key={device.deviceId}
            onClick={() => onSelectDevice(device.deviceId)}
            className="flex items-center justify-between gap-2"
          >
            <div className="flex min-w-0 items-center gap-2">
              {renderDeviceIcon(device.kind)}
              {device.kind === "ssh" && (
                <span
                  className={cn(
                    "h-1.5 w-1.5 shrink-0 rounded-full",
                    getSshDotClass(device),
                  )}
                  aria-hidden="true"
                />
              )}
              <span className="truncate">{device.displayName}</span>
            </div>
            {device.kind === "ssh" && (
              <button
                type="button"
                aria-label={t("localModels.ssh.remove")}
                onPointerDown={(e) => e.stopPropagation()}
                onClick={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  onRemoveSshDevice(device.deviceId);
                }}
                className="rounded p-1 text-fg-3 hover:bg-subtle hover:text-danger-text"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            )}
          </DropdownMenuItem>
        ))}
        <DropdownMenuSeparator />
        <DropdownMenuItem onClick={onOpenAddSsh} className="gap-2">
          <Plus className="h-3.5 w-3.5" />
          <span>{t("localModels.ssh.addButton")}</span>
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
