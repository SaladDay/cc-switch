import { useState } from "react";
import { useTranslation } from "react-i18next";
import {
  Check,
  ChevronDown,
  Laptop,
  Loader2,
  Plus,
  Server,
  Trash2,
} from "lucide-react";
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
  isSwitching?: boolean;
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
  isSwitching = false,
  onSelectDevice,
  onOpenAddSsh,
  onRemoveSshDevice,
}: DevicePickerProps) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const active =
    devices.find((d) => d.deviceId === activeDeviceId) ?? devices[0];

  if (!active) {
    return null;
  }

  return (
    <DropdownMenu open={open} onOpenChange={setOpen}>
      <DropdownMenuTrigger asChild>
        <Button
          variant="neutral"
          size="compact"
          disabled={isSwitching}
          data-testid="device-picker-trigger"
          className="gap-1.5"
        >
          {isSwitching ? (
            <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-fg-2" />
          ) : (
            renderDeviceIcon(active.kind)
          )}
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
        {devices.map((device) => {
          const isActive = device.deviceId === active.deviceId;
          return (
            <div
              key={device.deviceId}
              className="flex items-center justify-between gap-1"
            >
              <DropdownMenuItem
                onClick={() => {
                  setOpen(false);
                  if (!isActive) {
                    onSelectDevice(device.deviceId);
                  }
                }}
                className="flex min-w-0 flex-1 items-center justify-between gap-2"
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
                {isActive && (
                  <Check className="h-3.5 w-3.5 shrink-0 text-action-text" />
                )}
              </DropdownMenuItem>
              {device.kind === "ssh" && (
                <button
                  type="button"
                  aria-label={t("localModels.ssh.remove")}
                  onClick={() => {
                    setOpen(false);
                    onRemoveSshDevice(device.deviceId);
                  }}
                  className="mr-1 shrink-0 rounded p-1.5 text-fg-3 hover:bg-subtle hover:text-danger-text"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          );
        })}
        <DropdownMenuSeparator />
        <DropdownMenuItem
          onClick={() => {
            setOpen(false);
            onOpenAddSsh();
          }}
          className="gap-2"
        >
          <Plus className="h-3.5 w-3.5" />
          <span>{t("localModels.ssh.addButton")}</span>
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
