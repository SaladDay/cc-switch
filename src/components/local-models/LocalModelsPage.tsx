import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { useQueryClient } from "@tanstack/react-query";
import { listen } from "@tauri-apps/api/event";
import {
  AlertCircle,
  AlertTriangle,
  Cpu,
  Loader2,
  RefreshCw,
} from "lucide-react";
import { toast } from "sonner";
import type { AppId } from "@/lib/api";
import {
  localModelsApi,
  type BindableAppId,
  type DeployProgressEvent,
  type DeployRequest,
  type DeviceNode,
  type DiscoverModel,
  type LocalService,
} from "@/lib/api/localModels";
import {
  localModelsKeys,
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

function isTerminalDeployStage(stage: DeployProgressEvent["stage"]): boolean {
  return stage === "ready" || stage === "failed" || stage === "cancelled";
}

interface LocalModelsPageProps {
  onNavigateToApp: (app: AppId) => void;
}

export function LocalModelsPage({ onNavigateToApp }: LocalModelsPageProps) {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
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

  const [selectedModel, setSelectedModel] = useState<DiscoverModel | null>(
    null,
  );
  const [installOpen, setInstallOpen] = useState(false);
  const [moreOpen, setMoreOpen] = useState(false);
  const [sshOpen, setSshOpen] = useState(false);
  const [removeSshTarget, setRemoveSshTarget] = useState<DeviceNode | null>(
    null,
  );

  const [deployOpen, setDeployOpen] = useState(false);
  const deployOpenRef = useRef(false);
  deployOpenRef.current = deployOpen;

  const [deployProgress, setDeployProgress] =
    useState<DeployProgressEvent | null>(null);
  const [lastDeployRequest, setLastDeployRequest] =
    useState<DeployRequest | null>(null);
  const [busyServiceIds, setBusyServiceIds] = useState<Set<string>>(
    () => new Set(),
  );

  const [bindService, setBindService] = useState<LocalService | null>(null);
  const [detailService, setDetailService] = useState<LocalService | null>(null);
  const [removeTarget, setRemoveTarget] = useState<LocalService | null>(null);

  useEffect(() => {
    const active = overview?.activeDeploys?.[0];
    if (!active) return;
    setDeployProgress((prev) => {
      if (
        !prev ||
        (isTerminalDeployStage(prev.stage) && !deployOpenRef.current)
      ) {
        return active;
      }
      return prev;
    });
  }, [overview?.activeDeploys]);

  useEffect(() => {
    let cancelled = false;
    let unlisten: (() => void) | undefined;
    void listen<DeployProgressEvent>(
      "local-models://deploy-progress",
      (event) => {
        if (cancelled) return;
        const payload = event.payload;
        setDeployProgress(payload);
        if (payload.stage === "ready") {
          void queryClient.invalidateQueries({
            queryKey: localModelsKeys.overview,
          });
          void queryClient.invalidateQueries({ queryKey: ["providers"] });
          void queryClient.invalidateQueries({ queryKey: ["proxyStatus"] });
          void queryClient.invalidateQueries({
            queryKey: ["proxyTakeoverStatus"],
          });
          void refetch();
          if (!deployOpenRef.current) {
            toast.success(t("localModels.deploy.backgroundReadyToast"));
          }
        } else if (payload.stage === "failed" && !deployOpenRef.current) {
          toast.error(payload.error ?? t("localModels.deploy.stageFailed"));
        }
      },
    ).then((fn) => {
      if (cancelled) {
        fn();
      } else {
        unlisten = fn;
      }
    });
    return () => {
      cancelled = true;
      unlisten?.();
    };
  }, [queryClient, refetch, t]);

  const devices = overview?.devices ?? [];
  const activeDeviceId = overview?.activeDeviceId ?? "local";
  const activeDevice = devices.find((d) => d.deviceId === activeDeviceId);
  const discoverModels = overview?.discoverModels ?? [];
  const services = overview?.services ?? [];
  const hasRunnableModels = discoverModels.some((m) => m.fitStatus !== "noFit");

  const activeBindService = bindService
    ? (services.find((s) => s.sourceId === bindService.sourceId) ?? bindService)
    : null;
  const activeDetailService = detailService
    ? (services.find((s) => s.sourceId === detailService.sourceId) ??
      detailService)
    : null;

  const openInstallForModel = (model: DiscoverModel) => {
    setSelectedModel(model);
    setInstallOpen(true);
  };

  const handleSelectParetoModel = (model: DiscoverModel) => {
    if (model.isInstalled && model.installedSourceId) {
      openDetailBySourceId(model.installedSourceId);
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

  const openDetailBySourceId = (sourceId: string) => {
    const found = services.find((s) => s.sourceId === sourceId);
    if (found) {
      setDetailService(found);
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
    } catch (err) {
      toast.error(err instanceof Error ? err.message : String(err));
    } finally {
      setServiceBusy(sourceId, false);
    }
  };

  const handleStopService = async (sourceId: string) => {
    setServiceBusy(sourceId, true);
    try {
      await stopService.mutateAsync(sourceId);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : String(err));
    } finally {
      setServiceBusy(sourceId, false);
    }
  };

  const handleConfirmDeploy = async (params: {
    deviceId: string;
    modelId: string;
    recipeId: string;
    bindTools: BindableAppId[];
    keepAlive: boolean;
  }) => {
    setLastDeployRequest(params);
    try {
      const started = await startDeploy.mutateAsync(params);
      setInstallOpen(false);
      setDeployProgress({
        jobId: started.jobId,
        modelId: params.modelId,
        recipeId: params.recipeId,
        engine:
          selectedModel?.installOptions.find(
            (o) => o.recipeId === params.recipeId,
          )?.engine ?? "ollama",
        sourceId: started.sourceId,
        stage: "preparing",
        progressPct: 2,
        message: t("localModels.deploy.stagePreparing"),
        error: null,
      });
      setDeployOpen(true);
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
          {deployProgress &&
            !isTerminalDeployStage(deployProgress.stage) &&
            !deployOpen && (
              <div
                data-testid="active-deploy-banner"
                className="flex flex-wrap items-center justify-between gap-3 rounded-panel border border-border bg-surface px-4 py-2.5"
              >
                <div className="flex min-w-0 items-center gap-2.5 text-body">
                  <Loader2 className="h-4 w-4 shrink-0 animate-spin text-action-text" />
                  <span className="truncate font-medium text-fg-1">
                    {deployProgress.modelId}
                  </span>
                  <span className="text-caption text-fg-2">
                    {deployProgress.message ??
                      t("localModels.deploy.stageDownloading")}
                  </span>
                  {typeof deployProgress.progressPct === "number" && (
                    <span className="text-caption tabular-nums text-fg-3">
                      {Math.round(deployProgress.progressPct)}%
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  <Button
                    variant="neutral"
                    size="compact"
                    onClick={() => setDeployOpen(true)}
                  >
                    {t("localModels.deploy.viewProgress")}
                  </Button>
                  <Button
                    variant="quiet"
                    size="compact"
                    onClick={() => {
                      void localModelsApi
                        .cancelDeploy(deployProgress.jobId)
                        .catch((err) => {
                          toast.error(
                            err instanceof Error ? err.message : String(err),
                          );
                        });
                    }}
                  >
                    {t("common.cancel")}
                  </Button>
                </div>
              </div>
            )}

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
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-4 py-2.5">
                  <DevicePicker
                    devices={devices}
                    activeDeviceId={activeDeviceId}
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
                onHoverModel={setHoveredModelId}
                onSelectInstall={openInstallForModel}
                onManageInstalled={openDetailBySourceId}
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
        onOpenChange={setInstallOpen}
        model={selectedModel}
        deviceId={activeDeviceId}
        deviceKind={activeDevice?.kind}
        device={activeDevice}
        isSubmitting={startDeploy.isPending}
        onConfirmDeploy={(params) => void handleConfirmDeploy(params)}
      />

      <DeployProgressSheet
        open={deployOpen}
        onOpenChange={setDeployOpen}
        progress={deployProgress}
        onCancelDeploy={(jobId) => {
          void localModelsApi.cancelDeploy(jobId).catch((err) => {
            toast.error(err instanceof Error ? err.message : String(err));
          });
        }}
        onBindAfterReady={(sid) => void openBindBySourceId(sid)}
        onRetryDeploy={
          lastDeployRequest
            ? () => void handleConfirmDeploy(lastDeployRequest)
            : undefined
        }
        onViewMyModels={() => setActiveTab("models")}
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
        onManageInstalled={openDetailBySourceId}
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
        <DialogContent className="max-w-md">
          <DialogHeader>
            <DialogTitle>
              {t("localModels.ssh.removeConfirmTitle", {
                name: removeSshTarget?.displayName ?? "",
              })}
            </DialogTitle>
          </DialogHeader>
          <p className="px-6 py-2 text-body text-fg-2">
            {t("localModels.ssh.removeConfirmMessage")}
          </p>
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
