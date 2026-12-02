import { useMemo } from "react";
import { useTranslation } from "react-i18next";
import { ChevronRight } from "lucide-react";
import type { DeviceNode, DiscoverModel } from "@/lib/api/localModels";
import { extractParetoFrontier } from "@/lib/localModels/pareto";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

interface DiscoverModelsListProps {
  models: DiscoverModel[];
  activeDevice?: DeviceNode;
  hoveredModelId: string | null;
  deployingModelIds?: Set<string>;
  onHoverModel: (modelId: string | null) => void;
  onSelectInstall: (model: DiscoverModel) => void;
  onManageInstalled: (sourceId: string) => void;
  onOpenMore: () => void;
  onOpenAddSsh?: () => void;
}

function formatCompactNumber(value: number): string {
  return String(Number(value.toFixed(1)));
}

export function DiscoverModelsList({
  models,
  activeDevice,
  hoveredModelId,
  deployingModelIds,
  onHoverModel,
  onSelectInstall,
  onManageInstalled,
  onOpenMore,
  onOpenAddSsh,
}: DiscoverModelsListProps) {
  const { t } = useTranslation();
  const isDiscreteGpu =
    activeDevice?.vendor === "nvidia" || activeDevice?.vendor === "amd";
  const isUnreachableSsh = Boolean(activeDevice && !activeDevice.reachable);
  const isSshNonNvidia = Boolean(
    activeDevice &&
      activeDevice.reachable &&
      activeDevice.kind === "ssh" &&
      activeDevice.vendor !== "nvidia",
  );

  const frontierIds = useMemo(
    () => new Set(extractParetoFrontier(models).map((p) => p.modelId)),
    [models],
  );

  const runnable = useMemo(
    () =>
      models
        .filter((m) => m.fitStatus !== "noFit")
        .sort(
          (a, b) =>
            Number(frontierIds.has(b.modelId)) -
              Number(frontierIds.has(a.modelId)) ||
            b.codingScore - a.codingScore ||
            b.estDecodeTokS - a.estDecodeTokS,
        ),
    [models, frontierIds],
  );

  const sweetSpotModelId =
    runnable.find((m) => m.isSweetSpot && !m.isInstalled)?.modelId ?? null;

  return (
    <section
      aria-label={t("localModels.discover.fitsTitle")}
      className="overflow-hidden rounded-panel border border-border bg-surface"
    >
      <div className="flex items-center justify-between gap-2 border-b border-border px-4 py-2.5">
        <h2 className="text-body font-semibold text-fg-1">
          {t("localModels.discover.fitsTitle")}
        </h2>
        <Button
          variant="quiet"
          size="compact"
          onClick={onOpenMore}
          data-testid="more-models-btn"
          className="text-fg-2 hover:text-fg-1"
        >
          {t("localModels.discover.moreButton")}
          <ChevronRight className="h-3.5 w-3.5" />
        </Button>
      </div>

      {runnable.length === 0 ? (
        <div className="space-y-3 px-4 py-8 text-center">
          <p className="text-body text-fg-2">
            {isUnreachableSsh
              ? t("localModels.discover.emptyUnreachable")
              : isSshNonNvidia
                ? t("localModels.discover.emptySshNonNvidia")
                : t("localModels.discover.empty")}
          </p>
          {activeDevice && !isUnreachableSsh && !isSshNonNvidia && (
            <p className="text-caption tabular-nums text-fg-3">
              {t(
                isDiscreteGpu
                  ? "localModels.discover.detectedVram"
                  : "localModels.discover.detectedMemory",
                {
                  gb: formatCompactNumber(activeDevice.memoryPoolGb),
                },
              )}
            </p>
          )}
          <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
            {onOpenAddSsh && !isUnreachableSsh && (
              <Button variant="solid" size="compact" onClick={onOpenAddSsh}>
                {t("localModels.ssh.addButton")}
              </Button>
            )}
            {!isUnreachableSsh && !isSshNonNvidia && (
              <Button variant="neutral" size="compact" onClick={onOpenMore}>
                {t("localModels.discover.moreButton")}
              </Button>
            )}
          </div>
        </div>
      ) : (
        <div className="divide-y divide-border">
          {runnable.map((model) => {
            const isHovered = hoveredModelId === model.modelId;
            const installedSourceId = model.installedSourceId;
            const isSweetSpotCta = model.modelId === sweetSpotModelId;
            const isDeploying = deployingModelIds?.has(model.modelId) ?? false;

            return (
              <div
                key={model.modelId}
                data-testid={`discover-row-${model.modelId}`}
                data-hovered={isHovered ? "true" : "false"}
                onMouseEnter={() => onHoverModel(model.modelId)}
                onMouseLeave={() => onHoverModel(null)}
                className={cn(
                  "flex items-center justify-between gap-4 px-4 py-3 transition-colors",
                  isHovered ? "bg-subtle" : "hover:bg-subtle",
                )}
              >
                <div className="flex min-w-0 items-center gap-3">
                  <span
                    aria-hidden="true"
                    className={cn(
                      "h-2 w-2 shrink-0 rounded-full",
                      frontierIds.has(model.modelId)
                        ? "bg-action"
                        : "bg-fg-3 opacity-55",
                    )}
                  />
                  <div className="min-w-0 space-y-0.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="truncate text-body font-medium text-fg-1">
                        {model.displayName}
                      </span>
                      {model.isSweetSpot && (
                        <span className="shrink-0 rounded bg-action-soft px-1.5 py-0.5 text-[11px] font-medium text-action-text">
                          {t("localModels.recommended")}
                        </span>
                      )}
                      {model.fitStatus === "tight" && (
                        <span className="shrink-0 rounded bg-warning-soft px-1.5 py-0.5 text-[11px] font-medium text-warning-text">
                          {t("localModels.fit.tight")}
                        </span>
                      )}
                      {model.isInstalled && (
                        <span className="shrink-0 rounded bg-success-soft px-1.5 py-0.5 text-[11px] font-medium text-success-text">
                          {t("localModels.installed")}
                        </span>
                      )}
                    </div>
                    <div className="text-caption tabular-nums text-fg-2">
                      {t("localModels.discover.scoreMetric", {
                        score: model.codingScore.toFixed(1),
                      })}{" "}
                      ·{" "}
                      {t("localModels.discover.speedMetric", {
                        speed: Math.round(model.estDecodeTokS),
                      })}{" "}
                      ·{" "}
                      {t(
                        isDiscreteGpu
                          ? "localModels.discover.vramMetric"
                          : "localModels.discover.memoryMetric",
                        {
                          gb: formatCompactNumber(model.estVramGbAt64k),
                        },
                      )}
                    </div>
                  </div>
                </div>

                {model.isInstalled && installedSourceId ? (
                  <Button
                    variant="neutral"
                    size="compact"
                    onClick={() => onManageInstalled(installedSourceId)}
                    data-testid={`manage-model-${model.modelId}`}
                  >
                    {t("localModels.actions.manage")}
                  </Button>
                ) : isDeploying ? (
                  <Button
                    variant="neutral"
                    size="compact"
                    disabled
                    data-testid={`deploying-model-${model.modelId}`}
                  >
                    {t("localModels.deploy.deployingButton")}
                  </Button>
                ) : (
                  <Button
                    variant={isSweetSpotCta ? "solid" : "neutral"}
                    size="compact"
                    onClick={() => onSelectInstall(model)}
                    data-testid={`install-model-${model.modelId}`}
                  >
                    {t("localModels.actions.install")}
                  </Button>
                )}
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
