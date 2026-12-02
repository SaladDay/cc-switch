import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  AlertCircle,
  AlertTriangle,
  Cpu,
  Loader2,
  RefreshCw,
} from "lucide-react";
import { toast } from "@/lib/toast";
import type { AppId } from "@/lib/api";
import {
  localModelsApi,
  type BindableAppId,
  type DeviceNode,
  type DiscoverModel,
  type LocalService,
} from "@/lib/api/localModels";
import {
  clearStaleJob,
  getActiveDeployJobs,
  seedDeployStart,
  setDeploySheetOpen,
  setFocusedJobId,
  setJobCancelling,
  setLastDeployRequest,
  syncActiveDeploys,
  useLocalModelsDeployEvents,
  useLocalModelsDeployState,
} from "@/lib/localModels/deployStore";
import { APP_DISPLAY_NAME } from "@/components/shell/AppGlyph";
import {
  useAddSshDeviceMutation,
  useBindLocalToolsMutation,
  useLocalModelsOverviewQuery,
  useRemoveLocalServiceMutation,
  useRemoveSshDeviceMutation,
  useScanSshDeviceMutation,
  useSelectLocalDeviceMutation,
  useSetKeepAliveMutation,
  useStartDeployMutation,
  useStartLocalServiceMutation,
  useStopLocalServiceMutation,
  useTestLocalServiceMutation,
} from "@/lib/query/localModels";
import { AppPageHeader } from "@/components/shell/AppPageHeader";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { HelpTip } from "@/components/ui/help-tip";
import { PageTabs } from "@/components/ui/page-tabs";
import { BindToolsDialog } from "./BindToolsDialog";
import { DeployProgressSheet } from "./DeployProgressSheet";
import { DevicePicker } from "./DevicePicker";
import { DiscoverModelsList } from "./DiscoverModelsList";
import { InstallRecipeSheet } from "./InstallRecipeSheet";
import { MoreModelsSheet } from "./MoreModelsSheet";
import { MyModelsList } from "./MyModelsList";
import { ParetoChart, ParetoLegend } from "./ParetoChart";
import { RemoveModelDialog } from "./RemoveModelDialog";
import { ServiceDetailSheet } from "./ServiceDetailSheet";
import { SshDeviceDialog } from "./SshDeviceDialog";

type LocalModelsTab = "discover" | "models";

interface LocalModelsPageProps {
  onNavigateToApp: (app: AppId) => void;
}

const TOOL_LABELS: Record<BindableAppId, string> = {
  claude: APP_DISPLAY_NAME.claude,
  codex: APP_DISPLAY_NAME.codex,
  opencode: APP_DISPLAY_NAME.opencode,
  gemini: APP_DISPLAY_NAME.gemini,
};

export function LocalModelsPage({ onNavigateToApp }: LocalModelsPageProps) {
  const { t } = useTranslation();
  useLocalModelsDeployEvents();
  const {
    jobs: deployJobs,
    cancellingJobIds,
    progress: deployProgress,
    lastRequest: lastDeployRequest,
    sheetOpen: deployOpen,
  } = useLocalModelsDeployState();

  const {
    data: overview,
    isLoading,
    isFetching,
    isError,
    error: overviewError,
    refetch,
  } = useLocalModelsOverviewQuery();

  const selectDevice = useSelectLocalDeviceMutation();
  const scanSsh = useScanSshDeviceMutation();
  const addSsh = useAddSshDeviceMutation();
  const removeSsh = useRemoveSshDeviceMutation();
  const startDeploy = useStartDeployMutation();
  const bindTools = useBindLocalToolsMutation();
  const startService = useStartLocalServiceMutation();
  const stopService = useStopLocalServiceMutation();
  const removeService = useRemoveLocalServiceMutation();
  const setKeepAlive = useSetKeepAliveMutation();
  const testService = useTestLocalServiceMutation();

  const [activeTab, setActiveTab] = useState<LocalModelsTab>("discover");
  const [hoveredModelId, setHoveredModelId] = useState<string | null>(null);

  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);
  const [installOpen, setInstallOpen] = useState(false);
  const [moreOpen, setMoreOpen] = useState(false);
  const [sshOpen, setSshOpen] = useState(false);
  const [removeSshTarget, setRemoveSshTarget] = useState<DeviceNode | null>(
    null,
  );
  const [stopConfirmTarget, setStopConfirmTarget] =
    useState<LocalService | null>(null);

  const [busyServiceIds, setBusyServiceIds] = useState<Set<string>>(
    () => new Set(),
  );

  const [bindService, setBindService] = useState<LocalService | null>(null);
  const [detailService, setDetailService] = useState<LocalService | null>(null);
  const [removeTarget, setRemoveTarget] = useState<LocalService | null>(null);

  useEffect(() => {
    syncActiveDeploys(overview?.activeDeploys);
  }, [overview?.activeDeploys]);

  const devices = overview?.devices ?? [];
  const activeDeviceId = overview?.activeDeviceId ?? "local";
  const activeDevice = devices.find((d) => d.deviceId === activeDeviceId);
  const discoverModels = overview?.discoverModels ?? [];
  const services = overview?.services ?? [];
  const hasRunnableModels = discoverModels.some((m) => m.fitStatus !== "noFit");
  const selectedModel = selectedModelId
    ? (discoverModels.find((m) => m.modelId === selectedModelId) ?? null)
    : null;
  const activeDeployJobs = getActiveDeployJobs(deployJobs);
  const deployingModelIds = new Set(activeDeployJobs.map((j) => j.modelId));

  useEffect(() => {
    setSelectedModelId(null);
    setInstallOpen(false);
  }, [activeDeviceId]);

  useEffect(() => {
    if (!overview || isFetching) return;
    if (
      bindService &&
      !overview.services.some((s) => s.sourceId === bindService.sourceId)
    ) {
      setBindService(null);
    }
    if (
      detailService &&
      !overview.services.some((s) => s.sourceId === detailService.sourceId)
    ) {
      setDetailService(null);
    }
    if (
      stopConfirmTarget &&
      !overview.services.some((s) => s.sourceId === stopConfirmTarget.sourceId)
    ) {
      setStopConfirmTarget(null);
    }
  }, [overview, isFetching, bindService, detailService, stopConfirmTarget]);

  const activeBindService = bindService
    ? (services.find((s) => s.sourceId === bindService.sourceId) ?? null)
    : null;
  const activeDetailService = detailService
    ? (services.find((s) => s.sourceId === detailService.sourceId) ?? null)
    : null;

  const openInstallForModel = (model: DiscoverModel) => {
    setSelectedModelId(model.modelId);
    setInstallOpen(true);
  };

  const handleSelectParetoModel = (model: DiscoverModel) => {
    if (model.isInstalled && model.installedSourceId) {
      void openDetailBySourceId(model.installedSourceId);
      return;
    }
    openInstallForModel(model);
  };

  const openBindBySourceId = async (sourceId: string) => {
    const existing = services.find((s) => s.sourceId === sourceId);
    if (existing) {
      setBindService(existing);
      return;
    }
    const refreshed = await refetch();
    const found = (refreshed.data?.services ?? []).find(
      (s) => s.sourceId === sourceId,
    );
    if (found) {
      setBindService(found);
    } else {
      toast.error(t("localModels.errors.serviceNotFound"));
    }
  };

  const openDetailBySourceId = async (sourceId: string) => {
    const found = services.find((s) => s.sourceId === sourceId);
    if (found) {
      setDetailService(found);
      return;
    }
    const refreshed = await refetch();
    const refound = (refreshed.data?.services ?? []).find(
      (s) => s.sourceId === sourceId,
    );
    if (refound) {
      setDetailService(refound);
    } else {
      toast.error(t("localModels.errors.serviceNotFound"));
    }
  };

  const setServiceBusy = (sourceId: string, busy: boolean) => {
    setBusyServiceIds((prev) => {
      const next = new Set(prev);
      if (busy) {
        next.add(sourceId);
      } else {
        next.delete(sourceId);
      }
      return next;
    });
  };

  const handleStartService = async (sourceId: string) => {
    setServiceBusy(sourceId, true);
    try {
      await startService.mutateAsync(sourceId);
      toast.success(t("localModels.start.success"));
    } catch (err) {
      toast.error(err instanceof Error ? err.message : String(err));
    } finally {
      setServiceBusy(sourceId, false);
    }
  };

  const executeStopService = async (svc: LocalService) => {
    const prevBoundLabels = svc.boundTools.map((b) => TOOL_LABELS[b.appType]);
    setServiceBusy(svc.sourceId, true);
    try {
      await stopService.mutateAsync(svc.sourceId);
      setStopConfirmTarget(null);
      if (prevBoundLabels.length > 0) {
        toast.success(
          t("localModels.stop.disconnectedSuccess", {
            tools: prevBoundLabels.join(", "),
          }),
        );
      } else {
        toast.success(t("localModels.stop.success"));
      }
    } catch (err) {
      toast.error(err instanceof Error ? err.message : String(err));
    } finally {
      setServiceBusy(svc.sourceId, false);
    }
  };

  const handleStopService = async (sourceId: string) => {
    const target = services.find((s) => s.sourceId === sourceId);
    if (target && target.boundTools.length > 0) {
      setStopConfirmTarget(target);
      return;
    }
    if (target) {
      await executeStopService(target);
      return;
    }
    setServiceBusy(sourceId, true);
    try {
      await stopService.mutateAsync(sourceId);
      toast.success(t("localModels.stop.success"));
    } catch (err) {
      toast.error(err instanceof Error ? err.message : String(err));
    } finally {
      setServiceBusy(sourceId, false);
    }
  };

  const handleCancelDeploy = async (jobId: string) => {
    setJobCancelling(jobId, true);
    try {
      const cancelled = await localModelsApi.cancelDeploy(jobId);
      if (!cancelled) {
        clearStaleJob(jobId);
        void refetch();
      }
    } catch (err) {
      setJobCancelling(jobId, false);
      toast.error(err instanceof Error ? err.message : String(err));
    }
  };

  const handleConfirmDeploy = async (params: {
    deviceId: string;
    modelId: string;
    recipeId: string;
    bindTools: BindableAppId[];
    keepAlive: boolean;
  }) => {
    try {
      const started = await startDeploy.mutateAsync(params);
      setLastDeployRequest(params);
      setInstallOpen(false);
      setSelectedModelId(null);
      const resolvedEngine =
        discoverModels
          .find((m) => m.modelId === params.modelId)
          ?.installOptions.find((o) => o.recipeId === params.recipeId)
          ?.engine ?? "ollama";
      seedDeployStart({
        jobId: started.jobId,
        modelId: params.modelId,
        recipeId: params.recipeId,
        engine: resolvedEngine,
        sourceId: started.sourceId,
        stage: "preparing",
        progressPct: 2,
        message: t("localModels.deploy.stagePreparing"),
        error: null,
      });
      setDeploySheetOpen(true);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : String(err));
    }
  };

  const handleConfirmBind = async (
    sourceId: string,
    targetApps: BindableAppId[],
  ) => {
    try {
      const res = await bindTools.mutateAsync({ sourceId, targetApps });
      setBindService(null);
      if (res.warnings.length > 0) {
        toast.warning(res.warnings[0]);
      } else if (targetApps.length === 0) {
        toast.success(t("localModels.bind.unboundSuccess"));
      } else {
        toast.success(t("localModels.bind.success"));
      }
    } catch (err) {
      toast.error(err instanceof Error ? err.message : String(err));
    }
  };

  const handleRemoveService = async (
    sourceId: string,
    deleteWeights: boolean,
  ) => {
    try {
      await removeService.mutateAsync({ sourceId, deleteWeights });
      setRemoveTarget(null);
      setDetailService(null);
      toast.success(t("localModels.remove.success"));
    } catch (err) {
      toast.error(err instanceof Error ? err.message : String(err));
    }
  };

  const handleConfirmRemoveSsh = async (deviceId: string) => {
    try {
      await removeSsh.mutateAsync(deviceId);
      setRemoveSshTarget(null);
      toast.success(t("localModels.ssh.removed"));
    } catch (err) {
      toast.error(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="flex h-full min-h-0 flex-1 flex-col bg-app">
      <AppPageHeader
        icon={<Cpu className="h-[18px] w-[18px] text-fg-2" />}
        title={t("localModels.title")}
        titleExtra={
          <HelpTip title={t("localModels.helpLabel")}>
            {t("localModels.helpContent")}
          </HelpTip>
        }
        actions={
          <Button
            variant="quiet"
            size="icon-compact"
            aria-label={t("localModels.actions.refresh")}
            disabled={isFetching}
            onClick={() => void refetch()}
            data-testid="refresh-local-models-btn"
          >
            <RefreshCw
              className={
                isFetching ? "h-3.5 w-3.5 animate-spin" : "h-3.5 w-3.5"
              }
            />
          </Button>
        }
      />

      <div className="mx-auto w-full max-w-[1160px] shrink-0 px-6 pt-2">
        <PageTabs<LocalModelsTab>
          aria-label={t("localModels.title")}
          idPrefix="local-models-tab"
          controls="local-models-tabpanel"
          value={activeTab}
          onValueChange={(next) => {
            setHoveredModelId(null);
            setActiveTab(next);
          }}
          items={[
            {
              value: "discover",
              label: t("localModels.tabs.discover"),
            },
            {
              value: "models",
              label: (
                <span className="inline-flex items-center gap-1.5">
                  {t("localModels.tabs.myModels")}
                  {services.length > 0 && (
                    <span className="text-caption font-medium tabular-nums text-fg-3">
                      {services.length}
                    </span>
                  )}
                </span>
              ),
            },
          ]}
        />
      </div>

      <div
        id="main-content"
        className="min-h-0 flex-1 overflow-y-auto scroll-stable"
      >
        <div
          role="tabpanel"
          id="local-models-tabpanel"
          aria-labelledby={`local-models-tab-${activeTab}`}
          className="mx-auto flex w-full max-w-[1160px] flex-col gap-5 px-6 pb-10 pt-5"
        >
          {!deployOpen &&
            activeDeployJobs.map((job) => {
              const cancelling = Boolean(cancellingJobIds[job.jobId]);
              return (
                <div
                  key={job.jobId}
                  data-testid="active-deploy-banner"
                  className="flex flex-wrap items-center justify-between gap-3 rounded-panel border border-border bg-surface px-4 py-2.5"
                >
                  <div className="flex min-w-0 items-center gap-2.5 text-body">
                    <Loader2 className="h-4 w-4 shrink-0 animate-spin text-action-text" />
                    <span className="truncate font-medium text-fg-1">
                      {discoverModels.find((m) => m.modelId === job.modelId)
                        ?.displayName ?? job.modelId}
                    </span>
                    <span className="text-caption text-fg-2">
                      {job.message ?? t("localModels.deploy.stageDownloading")}
                    </span>
                    {typeof job.progressPct === "number" && (
                      <span className="text-caption tabular-nums text-fg-3">
                        {Math.round(job.progressPct)}%
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-2">
                    <Button
                      variant="neutral"
                      size="compact"
                      onClick={() => {
                        setFocusedJobId(job.jobId);
                        setDeploySheetOpen(true);
                      }}
                    >
                      {t("localModels.deploy.viewProgress")}
                    </Button>
                    <Button
                      variant="quiet"
                      size="compact"
                      disabled={cancelling}
                      onClick={() => void handleCancelDeploy(job.jobId)}
                    >
                      {cancelling && (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      )}
                      {cancelling
                        ? t("localModels.deploy.cancelling")
                        : t("common.cancel")}
                    </Button>
                  </div>
                </div>
              );
            })}

          {isLoading && !overview ? (
            <div className="rounded-panel border border-border bg-surface px-4 py-8 text-center text-body text-fg-2">
              {t("localModels.loading")}
            </div>
          ) : isError && !overview ? (
            <div className="flex flex-col items-center gap-3 rounded-panel border border-border bg-surface px-4 py-8 text-center">
              <div className="flex items-center gap-2 text-body font-medium text-danger-text">
                <AlertCircle className="h-4 w-4" />
                <span>{t("localModels.errors.loadFailed")}</span>
              </div>
              <p className="max-w-md text-caption text-fg-2">
                {overviewError instanceof Error
                  ? overviewError.message
                  : String(overviewError)}
              </p>
              <Button
                variant="neutral"
                size="compact"
                onClick={() => void refetch()}
              >
                {t("localModels.deploy.retry")}
              </Button>
            </div>
          ) : activeTab === "discover" ? (
            <>
              {activeDevice && !activeDevice.reachable && (
                <div
                  data-testid="device-unreachable-banner"
                  className="flex flex-wrap items-center justify-between gap-3 rounded-panel bg-danger-soft px-4 py-2.5 text-caption text-danger-text"
                >
                  <div className="flex min-w-0 items-center gap-2">
                    <AlertCircle className="h-4 w-4 shrink-0" />
                    <span className="break-words">
                      {activeDevice.errorMessage ??
                        t("localModels.ssh.unreachableBanner")}
                    </span>
                  </div>
                  <Button
                    variant="neutral"
                    size="compact"
                    onClick={() => void refetch()}
                  >
                    {t("localModels.actions.refresh")}
                  </Button>
                </div>
              )}

              {activeDevice?.reachable && activeDevice.runtimeWarning && (
                <div
                  data-testid="device-warning-banner"
                  className="flex items-start gap-2 rounded-panel bg-warning-soft px-4 py-2.5 text-caption text-warning-text"
                >
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span className="break-words">
                    {activeDevice.runtimeWarning}
                  </span>
                </div>
              )}

              <section
                aria-label={t("localModels.pareto.title")}
                className="overflow-hidden rounded-panel border border-border bg-surface"
              >
                <div
                  className={
                    hasRunnableModels
                      ? "flex flex-wrap items-center justify-between gap-3 border-b border-border px-4 py-2.5"
                      : "flex flex-wrap items-center justify-between gap-3 px-4 py-2.5"
                  }
                >
                  <DevicePicker
                    devices={devices}
                    activeDeviceId={activeDeviceId}
                    isSwitching={selectDevice.isPending}
                    onSelectDevice={(id) => {
                      void selectDevice.mutateAsync(id).catch((err) => {
                        toast.error(
                          err instanceof Error ? err.message : String(err),
                        );
                      });
                    }}
                    onOpenAddSsh={() => setSshOpen(true)}
                    onRemoveSshDevice={(id) => {
                      const target =
                        devices.find((d) => d.deviceId === id) ?? null;
                      setRemoveSshTarget(target);
                    }}
                  />
                  {hasRunnableModels && <ParetoLegend />}
                </div>

                <ParetoChart
                  models={discoverModels}
                  selectedModelId={selectedModel?.modelId ?? null}
                  hoveredModelId={hoveredModelId}
                  hideEmpty
                  onHoverModel={setHoveredModelId}
                  onSelectModel={handleSelectParetoModel}
                />
              </section>

              <DiscoverModelsList
                models={discoverModels}
                activeDevice={activeDevice}
                hoveredModelId={hoveredModelId}
                deployingModelIds={deployingModelIds}
                onHoverModel={setHoveredModelId}
                onSelectInstall={openInstallForModel}
                onManageInstalled={(sid) => void openDetailBySourceId(sid)}
                onOpenMore={() => setMoreOpen(true)}
                onOpenAddSsh={() => setSshOpen(true)}
              />
            </>
          ) : (
            <MyModelsList
              services={services}
              busySourceIds={busyServiceIds}
              onBindTools={(svc) => setBindService(svc)}
              onStartService={(sid) => void handleStartService(sid)}
              onOpenDetail={(svc) => setDetailService(svc)}
              onNavigateToApp={onNavigateToApp}
            />
          )}
        </div>
      </div>

      <InstallRecipeSheet
        open={installOpen}
        onOpenChange={(open) => {
          setInstallOpen(open);
          if (!open) setSelectedModelId(null);
        }}
        model={selectedModel}
        deviceId={activeDeviceId}
        deviceKind={activeDevice?.kind}
        device={activeDevice}
        isSubmitting={startDeploy.isPending}
        onConfirmDeploy={(params) => void handleConfirmDeploy(params)}
      />

      <DeployProgressSheet
        open={deployOpen}
        onOpenChange={setDeploySheetOpen}
        progress={deployProgress}
        modelDisplayName={
          deployProgress
            ? (discoverModels.find((m) => m.modelId === deployProgress.modelId)
                ?.displayName ??
              services.find((s) => s.sourceId === deployProgress.sourceId)
                ?.displayName)
            : undefined
        }
        isCancelling={
          deployProgress
            ? Boolean(cancellingJobIds[deployProgress.jobId])
            : false
        }
        isRetrying={startDeploy.isPending}
        onCancelDeploy={(jobId) => void handleCancelDeploy(jobId)}
        onBindAfterReady={(sid) => void openBindBySourceId(sid)}
        onRetryDeploy={
          lastDeployRequest
            ? () => void handleConfirmDeploy(lastDeployRequest)
            : undefined
        }
        onViewMyModels={() => setActiveTab("models")}
        onNavigateToApp={onNavigateToApp}
        onTestService={(sid) => testService.mutateAsync(sid)}
      />

      <ServiceDetailSheet
        open={activeDetailService !== null}
        onOpenChange={(open) => {
          if (!open) setDetailService(null);
        }}
        service={activeDetailService}
        gpus={
          activeDetailService
            ? devices.find((d) => d.deviceId === activeDetailService.deviceId)
                ?.gpus
            : undefined
        }
        isBusy={
          activeDetailService
            ? busyServiceIds.has(activeDetailService.sourceId)
            : false
        }
        keepAlivePending={setKeepAlive.isPending}
        onBindTools={(svc) => setBindService(svc)}
        onToggleKeepAlive={(sourceId, keepAlive) => {
          void setKeepAlive
            .mutateAsync({ sourceId, keepAlive })
            .catch((err) => {
              toast.error(err instanceof Error ? err.message : String(err));
            });
        }}
        onStartService={(sid) => void handleStartService(sid)}
        onStopService={(sid) => void handleStopService(sid)}
        onRequestRemove={(svc) => setRemoveTarget(svc)}
        onTestService={(sid) => testService.mutateAsync(sid)}
      />

      <MoreModelsSheet
        open={moreOpen}
        onOpenChange={setMoreOpen}
        models={discoverModels}
        device={activeDevice}
        onSelectInstall={openInstallForModel}
        onManageInstalled={(sid) => void openDetailBySourceId(sid)}
      />

      <BindToolsDialog
        open={activeBindService !== null}
        onOpenChange={(open) => {
          if (!open) setBindService(null);
        }}
        service={activeBindService}
        isSubmitting={bindTools.isPending}
        onConfirm={(sid, apps) => void handleConfirmBind(sid, apps)}
      />

      <SshDeviceDialog
        open={sshOpen}
        onOpenChange={setSshOpen}
        isScanning={scanSsh.isPending}
        isSaving={addSsh.isPending}
        onScan={async (req) => {
          const res = await scanSsh.mutateAsync(req);
          return res.device;
        }}
        onSave={async (req) => {
          await addSsh.mutateAsync(req);
          setSshOpen(false);
          toast.success(t("localModels.ssh.added"));
        }}
      />

      <Dialog
        open={removeSshTarget !== null}
        onOpenChange={(open) => {
          if (!open) setRemoveSshTarget(null);
        }}
      >
        <DialogContent zIndex="alert" className="max-w-md">
          <DialogHeader>
            <DialogTitle>
              {t("localModels.ssh.removeConfirmTitle", {
                name: removeSshTarget?.displayName ?? "",
              })}
            </DialogTitle>
          </DialogHeader>
          <div className="space-y-2 px-6 py-2 text-body text-fg-2">
            <p>{t("localModels.ssh.removeConfirmMessage")}</p>
            {removeSshTarget &&
              (() => {
                const affected = services.filter(
                  (s) => s.deviceId === removeSshTarget.deviceId,
                );
                if (affected.length === 0) return null;
                return (
                  <p className="rounded-control bg-warning-soft px-3 py-2 text-caption text-warning-text">
                    {t("localModels.ssh.removeAffectedServices", {
                      count: affected.length,
                      names: affected.map((s) => s.displayName).join(", "),
                    })}
                  </p>
                );
              })()}
          </div>
          <DialogFooter>
            <Button
              variant="neutral"
              size="compact"
              onClick={() => setRemoveSshTarget(null)}
            >
              {t("common.cancel")}
            </Button>
            <Button
              variant="destructive"
              size="compact"
              disabled={removeSsh.isPending || !removeSshTarget}
              onClick={() => {
                if (removeSshTarget) {
                  void handleConfirmRemoveSsh(removeSshTarget.deviceId);
                }
              }}
            >
              {t("localModels.actions.remove")}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <Dialog
        open={stopConfirmTarget !== null}
        onOpenChange={(open) => {
          if (!open) setStopConfirmTarget(null);
        }}
      >
        <DialogContent zIndex="alert" className="max-w-md">
          <DialogHeader>
            <DialogTitle>
              {t("localModels.stop.confirmTitle", {
                name: stopConfirmTarget?.displayName ?? "",
              })}
            </DialogTitle>
          </DialogHeader>
          <p className="px-6 py-2 text-body text-fg-2">
            {t("localModels.stop.confirmMessage", {
              tools: (stopConfirmTarget?.boundTools ?? [])
                .map((b) => TOOL_LABELS[b.appType])
                .join(", "),
            })}
          </p>
          <DialogFooter>
            <Button
              variant="neutral"
              size="compact"
              onClick={() => setStopConfirmTarget(null)}
            >
              {t("common.cancel")}
            </Button>
            <Button
              variant="destructive"
              size="compact"
              disabled={
                !stopConfirmTarget ||
                busyServiceIds.has(stopConfirmTarget.sourceId)
              }
              data-testid="confirm-stop-bound-btn"
              onClick={() => {
                if (stopConfirmTarget) {
                  void executeStopService(stopConfirmTarget);
                }
              }}
            >
              {t("localModels.actions.stop")}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <RemoveModelDialog
        open={removeTarget !== null}
        onOpenChange={(open) => {
          if (!open) setRemoveTarget(null);
        }}
        service={removeTarget}
        isSubmitting={removeService.isPending}
        onConfirm={(sid, del) => void handleRemoveService(sid, del)}
      />
    </div>
  );
}
