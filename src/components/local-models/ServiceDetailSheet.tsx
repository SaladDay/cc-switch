import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Loader2,
  Play,
} from "lucide-react";
import { toast } from "@/lib/toast";
import type {
  BindableAppId,
  GpuDescriptor,
  LocalEngine,
  LocalService,
  LocalServiceTestResult,
  ServiceStatus,
} from "@/lib/api/localModels";
import { APP_DISPLAY_NAME } from "@/components/shell/AppGlyph";
import { Button } from "@/components/ui/button";
import {
  Sheet,
  SheetContent,
  SheetFooter,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/utils";

const TOOL_LABELS: Record<BindableAppId, string> = {
  claude: APP_DISPLAY_NAME.claude,
  codex: APP_DISPLAY_NAME.codex,
  opencode: APP_DISPLAY_NAME.opencode,
  gemini: APP_DISPLAY_NAME.gemini,
};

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
        textClass: "text-success-text",
        labelKey: "localModels.status.running" as const,
      };
    case "external":
      return {
        isActive: true,
        textClass: "text-success-text",
        labelKey: "localModels.status.external" as const,
      };
    case "stopped":
      return {
        isActive: false,
        textClass: "text-fg-2",
        labelKey: "localModels.status.stopped" as const,
      };
    case "tunnelDisconnected":
      return {
        isActive: false,
        textClass: "text-warning-text",
        labelKey: "localModels.status.tunnelDisconnected" as const,
      };
    case "error":
      return {
        isActive: false,
        textClass: "text-danger-text",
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
  isBusy?: boolean;
  keepAlivePending?: boolean;
  onBindTools: (service: LocalService) => void;
  onToggleKeepAlive: (sourceId: string, keepAlive: boolean) => void;
  onStartService: (sourceId: string) => void;
  onStopService: (sourceId: string) => void;
  onRequestRemove: (service: LocalService) => void;
  onTestService?: (sourceId: string) => Promise<LocalServiceTestResult>;
}

export function ServiceDetailSheet({
  open,
  onOpenChange,
  service,
  gpus,
  isBusy = false,
  keepAlivePending = false,
  onBindTools,
  onToggleKeepAlive,
  onStartService,
  onStopService,
  onRequestRemove,
  onTestService,
}: ServiceDetailSheetProps) {
  const { t } = useTranslation();
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [copiedField, setCopiedField] = useState<string | null>(null);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<LocalServiceTestResult | null>(
    null,
  );
  const [testError, setTestError] = useState<string | null>(null);
  const testReqIdRef = useRef(0);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    testReqIdRef.current += 1;
    setTesting(false);
    setTestResult(null);
    setTestError(null);
    setCopiedField(null);
    setShowAdvanced(false);
  }, [service?.sourceId, open]);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  if (!service) return null;

  const copyValue = async (field: string, value: string) => {
    try {
      await navigator.clipboard.writeText(value);
      setCopiedField(field);
      if (copyTimerRef.current !== null) {
        clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = setTimeout(() => {
        setCopiedField((prev) => (prev === field ? null : prev));
        copyTimerRef.current = null;
      }, 1500);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : String(err));
    }
  };

  const handleRunTest = async () => {
    if (!onTestService) return;
    const reqId = ++testReqIdRef.current;
    setTesting(true);
    setTestError(null);
    try {
      const res = await onTestService(service.sourceId);
      if (testReqIdRef.current !== reqId) return;
      setTestResult(res);
      if (!res.ok && res.error) {
        setTestError(res.error);
      }
    } catch (err) {
      if (testReqIdRef.current !== reqId) return;
      setTestError(err instanceof Error ? err.message : String(err));
    } finally {
      if (testReqIdRef.current === reqId) {
        setTesting(false);
      }
    }
  };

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

        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto px-6 py-4">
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
              <span className={cn("font-medium", statusMeta.textClass)}>
                {t(statusMeta.labelKey)}
              </span>
            </div>
            {service.effectiveContext > 0 && (
              <div className="flex items-center justify-between">
                <span className="text-fg-2">
                  {t("localModels.detail.contextWindow")}
                </span>
                <span className="tabular-nums text-fg-1">
                  {service.effectiveContext.toLocaleString()} tokens
                </span>
              </div>
            )}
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
            {service.boundTools.length > 0 && (
              <div className="flex items-center justify-between gap-2">
                <span className="text-fg-2">
                  {t("localModels.detail.boundTools")}
                </span>
                <div className="flex flex-wrap justify-end gap-1">
                  {service.boundTools.map((b) => (
                    <span
                      key={b.appType}
                      className="rounded-full bg-subtle px-2 py-0.5 text-[11px] font-medium text-fg-1"
                    >
                      {TOOL_LABELS[b.appType]}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>

          {statusMeta.isActive && onTestService && (
            <div className="space-y-2 rounded-panel border border-border p-3.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-body text-fg-1">
                  {t("localModels.test.sectionTitle")}
                </span>
                <Button
                  variant="neutral"
                  size="compact"
                  disabled={testing}
                  onClick={() => void handleRunTest()}
                  data-testid="detail-test-service-btn"
                >
                  {testing ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Play className="h-3.5 w-3.5" />
                  )}
                  {t("localModels.test.button")}
                </Button>
              </div>
              {(testResult || testError) && (
                <div
                  className={cn(
                    "rounded-control px-3 py-2 text-caption",
                    testResult?.ok
                      ? "bg-success-soft text-success-text"
                      : "bg-danger-soft text-danger-text",
                  )}
                >
                  {testResult?.ok ? (
                    <div className="space-y-1">
                      <div className="font-medium">
                        {t("localModels.test.success", {
                          ms: testResult.latencyMs,
                        })}
                      </div>
                      {testResult.replyPreview && (
                        <div className="text-fg-1">
                          {testResult.replyPreview}
                        </div>
                      )}
                    </div>
                  ) : (
                    <div className="break-words">
                      {testError ?? t("localModels.test.failed")}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {service.managed && service.engine !== "ollama" && (
            <div className="flex items-center justify-between rounded-panel border border-border px-3.5 py-2.5">
              <span className="text-body text-fg-1">
                {t("localModels.keepAlive")}
              </span>
              <Switch
                checked={service.keepAlive}
                disabled={keepAlivePending || isBusy}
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
                  <span className="shrink-0">
                    {t("localModels.detail.endpoint")}
                  </span>
                  <div className="flex min-w-0 items-center gap-1.5">
                    <code className="truncate font-mono text-fg-1">
                      {service.endpointUrl}
                    </code>
                    <button
                      type="button"
                      aria-label={t("common.copy")}
                      onClick={() =>
                        void copyValue("endpoint", service.endpointUrl)
                      }
                      className="shrink-0 rounded p-0.5 text-fg-3 hover:bg-subtle hover:text-fg-1"
                    >
                      {copiedField === "endpoint" ? (
                        <Check className="h-3 w-3 text-success-text" />
                      ) : (
                        <Copy className="h-3 w-3" />
                      )}
                    </button>
                  </div>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span className="shrink-0">
                    {t("localModels.detail.servedName")}
                  </span>
                  <div className="flex min-w-0 items-center gap-1.5">
                    <code className="truncate font-mono text-fg-1">
                      {service.servedName}
                    </code>
                    <button
                      type="button"
                      aria-label={t("common.copy")}
                      onClick={() =>
                        void copyValue("servedName", service.servedName)
                      }
                      className="shrink-0 rounded p-0.5 text-fg-3 hover:bg-subtle hover:text-fg-1"
                    >
                      {copiedField === "servedName" ? (
                        <Check className="h-3 w-3 text-success-text" />
                      ) : (
                        <Copy className="h-3 w-3" />
                      )}
                    </button>
                  </div>
                </div>
                {service.isRemote && service.sshTarget && (
                  <div className="flex items-center justify-between gap-2">
                    <span>{t("localModels.detail.sshTarget")}</span>
                    <div className="flex min-w-0 items-center gap-1.5">
                      <code className="truncate font-mono text-fg-1">
                        {service.sshTarget}
                      </code>
                      <button
                        type="button"
                        aria-label={t("common.copy")}
                        onClick={() =>
                          void copyValue("sshTarget", service.sshTarget ?? "")
                        }
                        className="shrink-0 rounded p-0.5 text-fg-3 hover:bg-subtle hover:text-fg-1"
                      >
                        {copiedField === "sshTarget" ? (
                          <Check className="h-3 w-3 text-success-text" />
                        ) : (
                          <Copy className="h-3 w-3" />
                        )}
                      </button>
                    </div>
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
                disabled={isBusy}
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
                disabled={isBusy}
                onClick={() => onStopService(service.sourceId)}
              >
                {isBusy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                {t("localModels.actions.stop")}
              </Button>
            )}
            {!statusMeta.isActive && service.managed && (
              <Button
                variant="neutral"
                size="compact"
                disabled={isBusy}
                onClick={() => onStartService(service.sourceId)}
              >
                {isBusy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                {service.status === "tunnelDisconnected"
                  ? t("localModels.actions.reconnectTunnel")
                  : t("localModels.actions.start")}
              </Button>
            )}
            <Button
              variant="solid"
              size="compact"
              disabled={
                isBusy ||
                (!statusMeta.isActive && service.boundTools.length === 0)
              }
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
