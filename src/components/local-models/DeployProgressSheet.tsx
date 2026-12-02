import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Loader2,
  Play,
} from "lucide-react";
import type {
  BindableAppId,
  DeployProgressEvent,
  DeployStage,
  LocalServiceTestResult,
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

const TOOL_LABELS: Record<BindableAppId, string> = {
  claude: APP_DISPLAY_NAME.claude,
  codex: APP_DISPLAY_NAME.codex,
  opencode: APP_DISPLAY_NAME.opencode,
  gemini: APP_DISPLAY_NAME.gemini,
};

function inferStageIndexFromPct(pct: number | null | undefined): number {
  const val = typeof pct === "number" ? pct : 0;
  if (val >= 95) return 5;
  if (val >= 85) return 4;
  if (val >= 75) return 3;
  if (val >= 25) return 2;
  if (val >= 15) return 1;
  return 0;
}

interface DeployProgressSheetProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  progress: DeployProgressEvent | null;
  onCancelDeploy: (jobId: string) => void;
  onBindAfterReady: (sourceId: string) => void;
  onRetryDeploy?: () => void;
  onViewMyModels?: () => void;
  onTestService?: (sourceId: string) => Promise<LocalServiceTestResult>;
}

export function DeployProgressSheet({
  open,
  onOpenChange,
  progress,
  onCancelDeploy,
  onBindAfterReady,
  onRetryDeploy,
  onViewMyModels,
  onTestService,
}: DeployProgressSheetProps) {
  const { t } = useTranslation();
  const lastStageRef = useRef<{ jobId: string; idx: number } | null>(null);
  const highWaterRef = useRef<{ jobId: string; pct: number } | null>(null);
  const testReqIdRef = useRef(0);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<LocalServiceTestResult | null>(
    null,
  );
  const [testError, setTestError] = useState<string | null>(null);

  useEffect(() => {
    testReqIdRef.current += 1;
    setTesting(false);
    setTestResult(null);
    setTestError(null);
  }, [progress?.jobId, open]);

  if (!progress) return null;

  const isFailed =
    progress.stage === "failed" || progress.stage === "cancelled";
  const isReady = progress.stage === "ready";
  const currentIdx = PROGRESS_STAGES.findIndex((id) => id === progress.stage);
  if (!isFailed && !isReady && currentIdx >= 0) {
    lastStageRef.current = { jobId: progress.jobId, idx: currentIdx };
  }
  const stoppedIdx = isFailed
    ? lastStageRef.current?.jobId === progress.jobId
      ? lastStageRef.current.idx
      : inferStageIndexFromPct(progress.progressPct)
    : currentIdx;

  let rawPct: number;
  if (isReady) {
    rawPct = 100;
  } else if (typeof progress.progressPct === "number") {
    const prevPct =
      highWaterRef.current?.jobId === progress.jobId
        ? highWaterRef.current.pct
        : 0;
    rawPct = Math.max(prevPct, progress.progressPct);
  } else {
    rawPct =
      highWaterRef.current?.jobId === progress.jobId
        ? highWaterRef.current.pct
        : 12;
  }
  highWaterRef.current = { jobId: progress.jobId, pct: rawPct };
  const pct = Math.max(0, Math.min(100, rawPct));

  const stageTitle = t(getStageLabelKey(progress.stage));
  const secondaryMessage =
    progress.message && progress.message !== stageTitle
      ? progress.message
      : null;

  const handleRunTest = async () => {
    if (!onTestService) return;
    const reqId = ++testReqIdRef.current;
    setTesting(true);
    setTestError(null);
    try {
      const res = await onTestService(progress.sourceId);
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

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent closeLabel={t("common.close")} className="flex flex-col">
        <SheetHeader>
          <SheetTitle>{t("localModels.deploy.title")}</SheetTitle>
        </SheetHeader>

        <div className="min-h-0 flex-1 space-y-5 overflow-y-auto px-6 py-4">
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-body font-medium text-fg-1">
              <span>{stageTitle}</span>
              <span className="tabular-nums text-caption text-fg-2">
                {Math.round(pct)}%
              </span>
            </div>
            {secondaryMessage && (
              <div className="text-caption text-fg-2">{secondaryMessage}</div>
            )}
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
                isReady ||
                (!isFailed && currentIdx >= 0 && idx < currentIdx) ||
                (isFailed && idx < stoppedIdx);
              const failedHere = isFailed && idx === stoppedIdx;
              const active = !isReady && !isFailed && idx === currentIdx;
              return (
                <div
                  key={stageId}
                  className={cn(
                    "flex items-center gap-2.5 text-body",
                    failedHere
                      ? "font-medium text-danger-text"
                      : done || active
                        ? "text-fg-1"
                        : "text-fg-3",
                  )}
                >
                  {done ? (
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-success-text" />
                  ) : failedHere ? (
                    <AlertCircle className="h-4 w-4 shrink-0 text-danger-text" />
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

          {isReady && progress.boundTools && progress.boundTools.length > 0 && (
            <div className="rounded-panel border border-border bg-subtle/40 px-3.5 py-2.5 text-caption">
              <div className="mb-1.5 font-medium text-fg-1">
                {t("localModels.deploy.autoBoundLabel")}
              </div>
              <div className="flex flex-wrap gap-1.5">
                {progress.boundTools.map((toolId) => (
                  <span
                    key={toolId}
                    className="rounded-full bg-success-soft px-2 py-0.5 text-[11px] font-medium text-success-text"
                  >
                    {TOOL_LABELS[toolId]}
                  </span>
                ))}
              </div>
            </div>
          )}

          {progress.warnings && progress.warnings.length > 0 && (
            <div className="flex items-start gap-2 rounded-panel bg-warning-soft px-3.5 py-2.5 text-caption text-warning-text">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <div className="space-y-1">
                {progress.warnings.map((w, i) => (
                  <div key={i} className="break-words">
                    {w}
                  </div>
                ))}
              </div>
            </div>
          )}

          {(testResult || testError) && (
            <div
              className={cn(
                "rounded-panel px-3.5 py-2.5 text-caption",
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
                    <div className="text-fg-1">{testResult.replyPreview}</div>
                  )}
                </div>
              ) : (
                <div className="break-words">
                  {testError ?? t("localModels.test.failed")}
                </div>
              )}
            </div>
          )}

          {progress.error && (
            <div className="flex items-start gap-2 rounded-panel bg-danger-soft px-3.5 py-2.5 text-caption text-danger-text">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span className="break-words">{progress.error}</span>
            </div>
          )}
        </div>

        <SheetFooter className="flex-wrap justify-between gap-2">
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
            <>
              <Button
                variant="neutral"
                size="compact"
                onClick={() => onOpenChange(false)}
              >
                {t("common.close")}
              </Button>
              {onRetryDeploy && (
                <Button
                  variant="solid"
                  size="compact"
                  onClick={onRetryDeploy}
                  data-testid="retry-deploy-btn"
                >
                  {t("localModels.deploy.retry")}
                </Button>
              )}
            </>
          )}
          {isReady && (
            <>
              <div className="flex items-center gap-2">
                {onTestService && (
                  <Button
                    variant="neutral"
                    size="compact"
                    disabled={testing}
                    onClick={() => void handleRunTest()}
                    data-testid="deploy-test-service-btn"
                  >
                    {testing ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Play className="h-3.5 w-3.5" />
                    )}
                    {t("localModels.test.button")}
                  </Button>
                )}
                <Button
                  variant="neutral"
                  size="compact"
                  onClick={() => {
                    onOpenChange(false);
                    onBindAfterReady(progress.sourceId);
                  }}
                >
                  {t("localModels.actions.bindTools")}
                </Button>
              </div>
              <Button
                variant="solid"
                size="compact"
                onClick={() => {
                  onOpenChange(false);
                  if (onViewMyModels) {
                    onViewMyModels();
                  }
                }}
              >
                {onViewMyModels
                  ? t("localModels.deploy.viewMyModels")
                  : t("common.done")}
              </Button>
            </>
          )}
        </SheetFooter>
      </SheetContent>
    </Sheet>
  );
}
