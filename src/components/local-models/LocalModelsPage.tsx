import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { listen } from "@tauri-apps/api/event";
import { Cpu, RefreshCw } from "lucide-react";
import { toast } from "sonner";
import type { AppId } from "@/lib/api";
import {
  localModelsApi,
  type BindableAppId,
  type DeployProgressEvent,
  type DiscoverModel,
  type LocalService,
} from "@/lib/api/localModels";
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
} from "@/lib/query/localModels";
import { AppPageHeader } from "@/components/shell/AppPageHeader";
import { Button } from "@/components/ui/button";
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

export function LocalModelsPage({ onNavigateToApp }: LocalModelsPageProps) {
  const { t } = useTranslation();
  const {
    data: overview,
    isLoading,
    isFetching,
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

  const [activeTab, setActiveTab] = useState<LocalModelsTab>("discover");
  const [hoveredModelId, setHoveredModelId] = useState<string | null>(null);

  const [selectedModel, setSelectedModel] = useState<DiscoverModel | null>(
    null,
  );
  const [installOpen, setInstallOpen] = useState(false);
  const [moreOpen, setMoreOpen] = useState(false);
  const [sshOpen, setSshOpen] = useState(false);

  const [deployOpen, setDeployOpen] = useState(false);
  const [deployProgress, setDeployProgress] =
    useState<DeployProgressEvent | null>(null);

  const [bindService, setBindService] = useState<LocalService | null>(null);
  const [detailService, setDetailService] = useState<LocalService | null>(null);
  const [removeTarget, setRemoveTarget] = useState<LocalService | null>(null);

  useEffect(() => {
    let cancelled = false;
    let unlisten: (() => void) | undefined;
    void listen<DeployProgressEvent>(
      "local-models://deploy-progress",
      (event) => {
        if (cancelled) return;
        setDeployProgress(event.payload);
        if (event.payload.stage === "ready") {
          void refetch();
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
  }, [refetch]);

  const devices = overview?.devices ?? [];
  const activeDeviceId = overview?.activeDeviceId ?? "local";
  const discoverModels = overview?.discoverModels ?? [];
  const services = overview?.services ?? [];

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

  const openBindBySourceId = (sourceId: string) => {
    const found = services.find((s) => s.sourceId === sourceId);
    if (found) {
      setBindService(found);
    }
  };

  const openDetailBySourceId = (sourceId: string) => {
    const found = services.find((s) => s.sourceId === sourceId);
    if (found) {
      setDetailService(found);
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
          {isLoading && !overview ? (
            <div className="rounded-panel border border-border bg-surface px-4 py-8 text-center text-body text-fg-2">
              {t("localModels.loading")}
            </div>
          ) : activeTab === "discover" ? (
            <>
              <section
                aria-label={t("localModels.pareto.title")}
                className="overflow-hidden rounded-panel border border-border bg-surface"
              >
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-4 py-2.5">
                  <DevicePicker
                    devices={devices}
                    activeDeviceId={activeDeviceId}
                    onSelectDevice={(id) => {
                      void selectDevice.mutateAsync(id);
                    }}
                    onOpenAddSsh={() => setSshOpen(true)}
                    onRemoveSshDevice={(id) => {
                      void removeSsh.mutateAsync(id);
                    }}
                  />
                  <ParetoLegend />
                </div>

                <ParetoChart
                  models={discoverModels}
                  selectedModelId={selectedModel?.modelId ?? null}
                  hoveredModelId={hoveredModelId}
                  onHoverModel={setHoveredModelId}
                  onSelectModel={openInstallForModel}
                />
              </section>

              <DiscoverModelsList
                models={discoverModels}
                hoveredModelId={hoveredModelId}
                onHoverModel={setHoveredModelId}
                onSelectInstall={openInstallForModel}
                onManageInstalled={openDetailBySourceId}
                onOpenMore={() => setMoreOpen(true)}
              />
            </>
          ) : (
            <MyModelsList
              services={services}
              onBindTools={(svc) => setBindService(svc)}
              onStartService={(sid) => {
                void startService.mutateAsync(sid).catch((err) => {
                  toast.error(
                    err instanceof Error ? err.message : String(err),
                  );
                });
              }}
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
        deviceKind={devices.find((d) => d.deviceId === activeDeviceId)?.kind}
        isSubmitting={startDeploy.isPending}
        onConfirmDeploy={(params) => void handleConfirmDeploy(params)}
      />

      <DeployProgressSheet
        open={deployOpen}
        onOpenChange={setDeployOpen}
        progress={deployProgress}
        onCancelDeploy={(jobId) => {
          void localModelsApi.cancelDeploy(jobId);
        }}
        onBindAfterReady={openBindBySourceId}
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
        onBindTools={(svc) => setBindService(svc)}
        onToggleKeepAlive={(sourceId, keepAlive) => {
          void setKeepAlive.mutateAsync({ sourceId, keepAlive });
        }}
        onStartService={(sid) => void startService.mutateAsync(sid)}
        onStopService={(sid) => void stopService.mutateAsync(sid)}
        onRequestRemove={(svc) => setRemoveTarget(svc)}
      />

      <MoreModelsSheet
        open={moreOpen}
        onOpenChange={setMoreOpen}
        models={discoverModels}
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
        onScan={async (target, displayName) => {
          const res = await scanSsh.mutateAsync({ target, displayName });
          return res.device;
        }}
        onSave={async (target, displayName) => {
          try {
            await addSsh.mutateAsync({ target, displayName });
            setSshOpen(false);
            toast.success(t("localModels.ssh.added"));
          } catch (err) {
            toast.error(err instanceof Error ? err.message : String(err));
          }
        }}
      />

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
