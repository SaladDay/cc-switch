import { useState } from "react";
import { useTranslation } from "react-i18next";
import { ChevronDown, ChevronRight } from "lucide-react";
import type {
  GpuDescriptor,
  LocalEngine,
  LocalService,
  ServiceStatus,
} from "@/lib/api/localModels";
import { Button } from "@/components/ui/button";
import {
  Sheet,
  SheetContent,
  SheetFooter,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { Switch } from "@/components/ui/switch";

function getEngineLabelKey(engine: LocalEngine) {
  switch (engine) {
    case "ollama":
      return "localModels.engine.ollama" as const;
    case "mlx":
      return "localModels.engine.mlx" as const;
    case "llama_cpp":
      return "localModels.engine.llama_cpp" as const;
    case "lm_studio":
      return "localModels.engine.lm_studio" as const;
    case "vllm":
      return "localModels.engine.vllm" as const;
    case "sglang":
      return "localModels.engine.sglang" as const;
    default: {
      const _exhaustive: never = engine;
      return _exhaustive;
    }
  }
}

function getServiceStatusMeta(status: ServiceStatus) {
  switch (status) {
    case "running":
      return {
        isActive: true,
        labelKey: "localModels.status.running" as const,
      };
    case "external":
      return {
        isActive: true,
        labelKey: "localModels.status.external" as const,
      };
    case "stopped":
      return {
        isActive: false,
        labelKey: "localModels.status.stopped" as const,
      };
    case "tunnelDisconnected":
      return {
        isActive: false,
        labelKey: "localModels.status.tunnelDisconnected" as const,
      };
    case "error":
      return {
        isActive: false,
        labelKey: "localModels.status.error" as const,
      };
    default: {
      const _exhaustive: never = status;
      return _exhaustive;
    }
  }
}

interface ServiceDetailSheetProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  service: LocalService | null;
  gpus?: GpuDescriptor[];
  onBindTools: (service: LocalService) => void;
  onToggleKeepAlive: (sourceId: string, keepAlive: boolean) => void;
  onStartService: (sourceId: string) => void;
  onStopService: (sourceId: string) => void;
  onRequestRemove: (service: LocalService) => void;
}

export function ServiceDetailSheet({
  open,
  onOpenChange,
  service,
  gpus,
  onBindTools,
  onToggleKeepAlive,
  onStartService,
  onStopService,
  onRequestRemove,
}: ServiceDetailSheetProps) {
  const { t } = useTranslation();
  const [showAdvanced, setShowAdvanced] = useState(false);

  if (!service) return null;

  const statusMeta = getServiceStatusMeta(service.status);
  const assignedIndices = service.gpuIndices ?? [];
  const relevantGpus =
    gpus?.filter((gpu) =>
      assignedIndices.length > 0 ? assignedIndices.includes(gpu.index) : true,
    ) ?? [];
  const externalGpus = relevantGpus.filter(
    (gpu) => gpu.inUseByExternal === true,
  );

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent closeLabel={t("common.close")} className="flex flex-col">
        <SheetHeader>
          <SheetTitle>{service.displayName}</SheetTitle>
        </SheetHeader>

        <div className="flex-1 space-y-4 overflow-y-auto px-6 py-4">
          <div className="space-y-2 rounded-panel border border-border bg-surface p-3.5 text-body">
            <div className="flex items-center justify-between">
              <span className="text-fg-2">
                {t("localModels.detail.engine")}
              </span>
              <span className="font-medium text-fg-1">
                {t(getEngineLabelKey(service.engine))}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-fg-2">
                {t("localModels.detail.status")}
              </span>
              <span className="font-medium text-fg-1">
                {t(statusMeta.labelKey)}
              </span>
            </div>
            {service.weightGb > 0 && (
              <div className="flex items-center justify-between">
                <span className="text-fg-2">
                  {t("localModels.detail.diskSize")}
                </span>
                <span className="tabular-nums text-fg-1">
                  {service.weightGb.toFixed(1)} GB
                </span>
              </div>
            )}
          </div>

          {service.managed && (
            <div className="flex items-center justify-between rounded-panel border border-border px-3.5 py-2.5">
              <span className="text-body text-fg-1">
                {t("localModels.keepAlive")}
              </span>
              <Switch
                checked={service.keepAlive}
                onCheckedChange={(v) => onToggleKeepAlive(service.sourceId, v)}
              />
            </div>
          )}

          <div className="rounded-panel border border-border">
            <button
              type="button"
              onClick={() => setShowAdvanced((v) => !v)}
              className="flex w-full items-center justify-between px-3.5 py-2.5 text-body text-fg-2 hover:text-fg-1"
            >
              <span>{t("localModels.detail.advanced")}</span>
              {showAdvanced ? (
                <ChevronDown className="h-4 w-4" />
              ) : (
                <ChevronRight className="h-4 w-4" />
              )}
            </button>
            {showAdvanced && (
              <div className="space-y-2 border-t border-border px-3.5 py-3 text-caption text-fg-2">
                <div className="flex items-center justify-between gap-2">
                  <span>{t("localModels.detail.endpoint")}</span>
                  <code className="truncate font-mono text-fg-1">
                    {service.endpointUrl}
                  </code>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span>{t("localModels.detail.servedName")}</span>
                  <code className="truncate font-mono text-fg-1">
                    {service.servedName}
                  </code>
                </div>
                {service.isRemote && service.sshTarget && (
                  <div className="flex items-center justify-between gap-2">
                    <span>{t("localModels.detail.sshTarget")}</span>
                    <code className="truncate font-mono text-fg-1">
                      {service.sshTarget}
                    </code>
                  </div>
                )}
                {service.isRemote &&
                  service.gpuIndices &&
                  service.gpuIndices.length > 0 && (
                    <div className="flex items-center justify-between gap-2">
                      <span>{t("localModels.detail.gpuIndices")}</span>
                      <code className="truncate font-mono text-fg-1">
                        {`GPU ${service.gpuIndices.join(", ")}`}
                      </code>
                    </div>
                  )}
                {externalGpus.length > 0 && (
                  <div className="flex items-center justify-between gap-2">
                    <span>{t("localModels.detail.externalGpuInUse")}</span>
                    <code className="truncate font-mono text-fg-1">
                      {`GPU ${externalGpus.map((gpu) => gpu.index).join(", ")}`}
                    </code>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        <SheetFooter className="flex-wrap justify-between gap-2">
          <div className="flex items-center gap-2">
            {service.removable && (
              <Button
                variant="destructive"
                size="compact"
                onClick={() => onRequestRemove(service)}
              >
                {t("localModels.actions.remove")}
              </Button>
            )}
          </div>
          <div className="flex items-center gap-2">
            {statusMeta.isActive && service.managed && (
              <Button
                variant="neutral"
                size="compact"
                onClick={() => onStopService(service.sourceId)}
              >
                {t("localModels.actions.stop")}
              </Button>
            )}
            {!statusMeta.isActive && service.managed && (
              <Button
                variant="neutral"
                size="compact"
                onClick={() => onStartService(service.sourceId)}
              >
                {t("localModels.actions.start")}
              </Button>
            )}
            <Button
              variant="solid"
              size="compact"
              onClick={() => {
                onOpenChange(false);
                onBindTools(service);
              }}
            >
              {t("localModels.actions.bindTools")}
            </Button>
          </div>
        </SheetFooter>
      </SheetContent>
    </Sheet>
  );
}
