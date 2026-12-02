import { useTranslation } from "react-i18next";
import { AlertCircle, CheckCircle2, Loader2 } from "lucide-react";
import type { DeployProgressEvent, DeployStage } from "@/lib/api/localModels";
import { Button } from "@/components/ui/button";
import {
  Sheet,
  SheetContent,
  SheetFooter,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { cn } from "@/lib/utils";

function getStageLabelKey(stage: DeployStage) {
  switch (stage) {
    case "preparing":
      return "localModels.deploy.stagePreparing" as const;
    case "installingEngine":
      return "localModels.deploy.stageInstallingEngine" as const;
    case "downloading":
      return "localModels.deploy.stageDownloading" as const;
    case "configuring":
      return "localModels.deploy.stageConfiguring" as const;
    case "starting":
      return "localModels.deploy.stageStarting" as const;
    case "verifying":
      return "localModels.deploy.stageVerifying" as const;
    case "ready":
      return "localModels.deploy.stageReady" as const;
    case "failed":
      return "localModels.deploy.stageFailed" as const;
    case "cancelled":
      return "localModels.deploy.stageCancelled" as const;
    default: {
      const _exhaustive: never = stage;
      return _exhaustive;
    }
  }
}

const PROGRESS_STAGES = [
  "preparing",
  "installingEngine",
  "downloading",
  "configuring",
  "starting",
  "verifying",
  "ready",
] as const;

interface DeployProgressSheetProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  progress: DeployProgressEvent | null;
  onCancelDeploy: (jobId: string) => void;
  onBindAfterReady: (sourceId: string) => void;
}

export function DeployProgressSheet({
  open,
  onOpenChange,
  progress,
  onCancelDeploy,
  onBindAfterReady,
}: DeployProgressSheetProps) {
  const { t } = useTranslation();

  if (!progress) return null;

  const isFailed =
    progress.stage === "failed" || progress.stage === "cancelled";
  const isReady = progress.stage === "ready";
  const currentIdx = PROGRESS_STAGES.findIndex((id) => id === progress.stage);
  const pct =
    typeof progress.progressPct === "number"
      ? Math.max(0, Math.min(100, progress.progressPct))
      : isReady
        ? 100
        : 12;

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent closeLabel={t("common.close")} className="flex flex-col">
        <SheetHeader>
          <SheetTitle>{t("localModels.deploy.title")}</SheetTitle>
        </SheetHeader>

        <div className="flex-1 space-y-5 overflow-y-auto px-6 py-4">
          <div className="space-y-2">
            <div className="flex items-center justify-between text-caption text-fg-2">
              <span>
                {progress.message ?? t(getStageLabelKey(progress.stage))}
              </span>
              <span className="tabular-nums">{Math.round(pct)}%</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-subtle">
              <div
                className={cn(
                  "h-full transition-all duration-200",
                  isFailed ? "bg-danger" : isReady ? "bg-success" : "bg-action",
                )}
                style={{ width: `${pct}%` }}
              />
            </div>
          </div>

          <div className="space-y-2.5">
            {PROGRESS_STAGES.map((stageId, idx) => {
              const done =
                isReady || (currentIdx >= 0 && idx < currentIdx && !isFailed);
              const active = !isReady && !isFailed && idx === currentIdx;
              return (
                <div
                  key={stageId}
                  className={cn(
                    "flex items-center gap-2.5 text-body",
                    done || active ? "text-fg-1" : "text-fg-3",
                  )}
                >
                  {done ? (
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-success-text" />
                  ) : active ? (
                    <Loader2 className="h-4 w-4 shrink-0 animate-spin text-action-text" />
                  ) : (
                    <span className="h-4 w-4 shrink-0 rounded-full border border-border" />
                  )}
                  <span>{t(getStageLabelKey(stageId))}</span>
                </div>
              );
            })}
          </div>

          {progress.error && (
            <div className="flex items-start gap-2 rounded-panel bg-danger-soft px-3.5 py-2.5 text-caption text-danger-text">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span className="break-words">{progress.error}</span>
            </div>
          )}
        </div>

        <SheetFooter>
          {!isReady && !isFailed && (
            <Button
              variant="neutral"
              size="compact"
              onClick={() => onCancelDeploy(progress.jobId)}
            >
              {t("localModels.deploy.cancel")}
            </Button>
          )}
          {isFailed && (
            <Button
              variant="neutral"
              size="compact"
              onClick={() => onOpenChange(false)}
            >
              {t("common.close")}
            </Button>
          )}
          {isReady && (
            <>
              <Button
                variant="neutral"
                size="compact"
                onClick={() => onOpenChange(false)}
              >
                {t("common.done")}
              </Button>
              <Button
                variant="solid"
                size="compact"
                onClick={() => {
                  onOpenChange(false);
                  onBindAfterReady(progress.sourceId);
                }}
              >
                {t("localModels.actions.bindTools")}
              </Button>
            </>
          )}
        </SheetFooter>
      </SheetContent>
    </Sheet>
  );
}
