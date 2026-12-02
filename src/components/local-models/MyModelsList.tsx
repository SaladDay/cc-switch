import { useTranslation } from "react-i18next";
import { Loader2, SlidersHorizontal } from "lucide-react";
import type { AppId } from "@/lib/api";
import type {
  BindableAppId,
  LocalEngine,
  LocalService,
  ServiceStatus,
} from "@/lib/api/localModels";
import { APP_DISPLAY_NAME } from "@/components/shell/AppGlyph";
import { Button } from "@/components/ui/button";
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
        dotClass: "bg-success",
        badgeClass: "text-fg-3",
        labelKey: "localModels.status.running" as const,
      };
    case "external":
      return {
        isActive: true,
        dotClass: "bg-success",
        badgeClass: "text-fg-3",
        labelKey: "localModels.status.external" as const,
      };
    case "stopped":
      return {
        isActive: false,
        dotClass: "bg-fg-3 opacity-60",
        badgeClass: "text-fg-3",
        labelKey: "localModels.status.stopped" as const,
      };
    case "tunnelDisconnected":
      return {
        isActive: false,
        dotClass: "bg-warning",
        badgeClass:
          "rounded-full bg-warning-soft px-2 py-0.5 text-[11px] font-medium text-warning-text",
        labelKey: "localModels.status.tunnelDisconnected" as const,
      };
    case "error":
      return {
        isActive: false,
        dotClass: "bg-danger",
        badgeClass:
          "rounded-full bg-danger-soft px-2 py-0.5 text-[11px] font-medium text-danger-text",
        labelKey: "localModels.status.error" as const,
      };
    default: {
      const _exhaustive: never = status;
      return _exhaustive;
    }
  }
}

interface MyModelsListProps {
  services: LocalService[];
  busySourceIds?: Set<string>;
  onBindTools: (service: LocalService) => void;
  onStartService: (sourceId: string) => void;
  onOpenDetail: (service: LocalService) => void;
  onNavigateToApp: (app: AppId) => void;
}

export function MyModelsList({
  services,
  busySourceIds,
  onBindTools,
  onStartService,
  onOpenDetail,
  onNavigateToApp,
}: MyModelsListProps) {
  const { t } = useTranslation();

  return (
    <section aria-label={t("localModels.myModels.title")}>
      {services.length === 0 ? (
        <div className="rounded-panel border border-dashed border-border bg-surface px-4 py-8 text-center text-body text-fg-2">
          {t("localModels.myModels.empty")}
        </div>
      ) : (
        <div className="divide-y divide-border overflow-hidden rounded-panel border border-border bg-surface">
          {services.map((service, index) => {
            const statusMeta = getServiceStatusMeta(service.status);

            return (
              <div
                key={service.sourceId}
                className="flex flex-wrap items-center justify-between gap-3 px-4 py-3"
              >
                <div className="flex min-w-0 flex-1 items-center gap-3">
                  <span
                    className={cn(
                      "h-2 w-2 shrink-0 rounded-full",
                      statusMeta.dotClass,
                    )}
                    aria-hidden="true"
                  />
                  <div className="min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="truncate font-medium text-fg-1">
                        {service.displayName}
                      </span>
                      <span className="rounded-full bg-subtle px-2 py-0.5 text-[11px] font-medium text-fg-2">
                        {t(getEngineLabelKey(service.engine))}
                      </span>
                      {service.isRemote && (
                        <span
                          data-testid={`remote-badge-${service.sourceId}`}
                          className="rounded-full bg-subtle px-2 py-0.5 text-[11px] font-medium text-fg-3"
                        >
                          {t("localModels.ssh.badge")}
                          {service.sshTarget ? ` · ${service.sshTarget}` : ""}
                        </span>
                      )}
                      <span
                        className={cn("text-caption", statusMeta.badgeClass)}
                      >
                        {t(statusMeta.labelKey)}
                      </span>
                      {service.needsContextUpgrade && (
                        <span className="rounded-full bg-warning-soft px-2 py-0.5 text-[11px] font-medium text-warning-text">
                          {t("localModels.status.autoUpgradeOnBind")}
                        </span>
                      )}
                    </div>

                    {service.boundTools.length > 0 && (
                      <div className="flex flex-wrap items-center gap-1.5">
                        {service.boundTools.map((binding) => (
                          <button
                            key={binding.appType}
                            type="button"
                            onClick={() => onNavigateToApp(binding.appType)}
                            className="inline-flex items-center rounded-full border border-border bg-subtle px-2.5 py-0.5 text-[11px] font-medium text-fg-2 transition-colors hover:border-border-strong hover:bg-selected hover:text-fg-1"
                          >
                            {TOOL_LABELS[binding.appType]}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                </div>

                <div className="flex shrink-0 items-center gap-2">
                  {statusMeta.isActive ? (
                    <Button
                      variant={index === 0 ? "solid" : "neutral"}
                      size="compact"
                      disabled={busySourceIds?.has(service.sourceId)}
                      onClick={() => onBindTools(service)}
                      data-testid={`bind-service-${service.sourceId}`}
                    >
                      {t("localModels.actions.bindTools")}
                    </Button>
                  ) : service.managed ? (
                    <Button
                      variant="solid"
                      size="compact"
                      disabled={busySourceIds?.has(service.sourceId)}
                      onClick={() => onStartService(service.sourceId)}
                      data-testid={`start-service-${service.sourceId}`}
                    >
                      {busySourceIds?.has(service.sourceId) && (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      )}
                      {service.status === "tunnelDisconnected"
                        ? t("localModels.actions.reconnectTunnel")
                        : t("localModels.actions.start")}
                    </Button>
                  ) : null}

                  <Button
                    variant="quiet"
                    size="icon-compact"
                    aria-label={t("localModels.actions.details")}
                    onClick={() => onOpenDetail(service)}
                    data-testid={`detail-service-${service.sourceId}`}
                  >
                    <SlidersHorizontal className="h-3.5 w-3.5" />
                  </Button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
