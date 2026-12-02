import { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Check, Search } from "lucide-react";
import type {
  DeviceNode,
  DiscoverModel,
  FitStatus,
} from "@/lib/api/localModels";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { cn } from "@/lib/utils";

function getFitStatusMeta(fitStatus: FitStatus) {
  switch (fitStatus) {
    case "fit":
      return {
        labelKey: "localModels.fit.fit" as const,
        badgeClass: "bg-success-soft text-success-text",
      };
    case "tight":
      return {
        labelKey: "localModels.fit.tight" as const,
        badgeClass: "bg-warning-soft text-warning-text",
      };
    case "noFit":
      return {
        labelKey: "localModels.fit.noFit" as const,
        badgeClass: "bg-subtle text-fg-3",
      };
    default: {
      const _exhaustive: never = fitStatus;
      return _exhaustive;
    }
  }
}

interface MoreModelsSheetProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  models: DiscoverModel[];
  device?: DeviceNode;
  onSelectInstall: (model: DiscoverModel) => void;
  onManageInstalled: (sourceId: string) => void;
}

export function MoreModelsSheet({
  open,
  onOpenChange,
  models,
  device,
  onSelectInstall,
  onManageInstalled,
}: MoreModelsSheetProps) {
  const { t } = useTranslation();
  const [query, setQuery] = useState("");
  const [onlyFit, setOnlyFit] = useState(false);

  useEffect(() => {
    if (!open) {
      setQuery("");
      setOnlyFit(false);
    }
  }, [open]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return models.filter((m) => {
      if (onlyFit && m.fitStatus === "noFit") return false;
      if (!q) return true;
      return (
        m.displayName.toLowerCase().includes(q) ||
        m.family.toLowerCase().includes(q) ||
        m.modelId.toLowerCase().includes(q)
      );
    });
  }, [models, query, onlyFit]);

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent
        closeLabel={t("common.close")}
        width={480}
        className="flex flex-col"
      >
        <SheetHeader>
          <SheetTitle>{t("localModels.more.title")}</SheetTitle>
        </SheetHeader>

        <div className="space-y-3 border-b border-border px-6 pb-3">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-fg-3" />
            <Input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={t("localModels.more.searchPlaceholder")}
              className="pl-8"
            />
          </div>
          <div className="flex items-center gap-2">
            <Button
              variant={onlyFit ? "quiet" : "neutral"}
              size="compact"
              onClick={() => setOnlyFit(false)}
            >
              {t("localModels.more.filterAll")}
            </Button>
            <Button
              variant={onlyFit ? "neutral" : "quiet"}
              size="compact"
              onClick={() => setOnlyFit(true)}
            >
              {t("localModels.more.filterFitOnly")}
            </Button>
          </div>
        </div>

        <div className="min-h-0 flex-1 divide-y divide-border overflow-y-auto px-6">
          {filtered.length === 0 ? (
            <div className="py-10 text-center text-body text-fg-2">
              {t("localModels.more.emptySearch")}
            </div>
          ) : (
            filtered.map((model) => {
              const fitMeta = getFitStatusMeta(model.fitStatus);
              const installedSourceId = model.installedSourceId;
              const isDiscreteGpu =
                device?.vendor === "nvidia" || device?.vendor === "amd";

              return (
                <div
                  key={model.modelId}
                  className="flex items-center justify-between gap-3 py-3"
                >
                  <div className="min-w-0 space-y-1">
                    <div className="flex items-center gap-2">
                      <span className="truncate font-medium text-fg-1">
                        {model.displayName}
                      </span>
                      <span
                        className={cn(
                          "shrink-0 whitespace-nowrap rounded-full px-2 py-0.5 text-[11px] font-medium",
                          fitMeta.badgeClass,
                        )}
                      >
                        {t(fitMeta.labelKey)}
                      </span>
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
                      {device && model.fitStatus !== "fit"
                        ? t("localModels.more.memoryNeededVsAvailable", {
                            needed: model.estVramGbAt64k.toFixed(1),
                            available: device.memoryPoolGb.toFixed(1),
                          })
                        : t(
                            isDiscreteGpu
                              ? "localModels.discover.vramMetric"
                              : "localModels.discover.memoryMetric",
                            {
                              gb: model.estVramGbAt64k.toFixed(1),
                            },
                          )}
                    </div>
                  </div>

                  {model.isInstalled && installedSourceId ? (
                    <Button
                      variant="neutral"
                      size="compact"
                      onClick={() => {
                        onOpenChange(false);
                        onManageInstalled(installedSourceId);
                      }}
                    >
                      <Check className="h-3.5 w-3.5 text-success-text" />
                      {t("localModels.actions.manage")}
                    </Button>
                  ) : (
                    <Button
                      variant="neutral"
                      size="compact"
                      disabled={model.fitStatus === "noFit"}
                      onClick={() => {
                        onOpenChange(false);
                        onSelectInstall(model);
                      }}
                    >
                      {t("localModels.actions.install")}
                    </Button>
                  )}
                </div>
              );
            })
          )}
        </div>
      </SheetContent>
    </Sheet>
  );
}
