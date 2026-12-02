import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { AlertCircle, AlertTriangle } from "lucide-react";
import type {
  BindableAppId,
  DeviceKind,
  DeviceNode,
  DiscoverModel,
  FitStatus,
  LocalEngine,
} from "@/lib/api/localModels";
import { APP_DISPLAY_NAME } from "@/components/shell/AppGlyph";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Sheet,
  SheetContent,
  SheetFooter,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/utils";

const BINDABLE_TOOL_IDS = ["claude", "codex", "opencode", "gemini"] as const;

const BINDABLE_TOOL_LABELS: Record<BindableAppId, string> = {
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

function getEngineDescKey(engine: LocalEngine) {
  switch (engine) {
    case "ollama":
      return "localModels.engineDesc.ollama" as const;
    case "mlx":
      return "localModels.engineDesc.mlx" as const;
    case "llama_cpp":
      return "localModels.engineDesc.llama_cpp" as const;
    case "lm_studio":
      return "localModels.engineDesc.lm_studio" as const;
    case "vllm":
      return "localModels.engineDesc.vllm" as const;
    case "sglang":
      return "localModels.engineDesc.sglang" as const;
    default: {
      const _exhaustive: never = engine;
      return _exhaustive;
    }
  }
}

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

function isAutoInstallableLocalEngine(engine: LocalEngine): boolean {
  switch (engine) {
    case "llama_cpp":
      return true;
    case "ollama":
    case "mlx":
    case "lm_studio":
    case "vllm":
    case "sglang":
      return false;
    default: {
      const _exhaustive: never = engine;
      return _exhaustive;
    }
  }
}

function isRemoteContainerEngine(engine: LocalEngine): boolean {
  switch (engine) {
    case "vllm":
    case "sglang":
      return true;
    case "ollama":
    case "mlx":
    case "llama_cpp":
    case "lm_studio":
      return false;
    default: {
      const _exhaustive: never = engine;
      return _exhaustive;
    }
  }
}

interface InstallRecipeSheetProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  model: DiscoverModel | null;
  deviceId: string;
  deviceKind?: DeviceKind;
  device?: DeviceNode;
  isSubmitting: boolean;
  onConfirmDeploy: (params: {
    deviceId: string;
    modelId: string;
    recipeId: string;
    bindTools: BindableAppId[];
    keepAlive: boolean;
  }) => void;
}

export function InstallRecipeSheet({
  open,
  onOpenChange,
  model,
  deviceId,
  deviceKind,
  device,
  isSubmitting,
  onConfirmDeploy,
}: InstallRecipeSheetProps) {
  const { t } = useTranslation();
  const [selectedRecipeId, setSelectedRecipeId] = useState<string>("");
  const [selectedTools, setSelectedTools] = useState<BindableAppId[]>([
    "claude",
  ]);
  const [keepAlive, setKeepAlive] = useState(true);

  useEffect(() => {
    if (open && model) {
      setSelectedRecipeId(
        model.recommendedRecipeId || model.installOptions[0]?.recipeId || "",
      );
      setSelectedTools(["claude"]);
      setKeepAlive(true);
    }
  }, [model?.modelId, open]);

  if (!model) return null;

  const selectedOption =
    model.installOptions.find((o) => o.recipeId === selectedRecipeId) ??
    model.installOptions[0];
  const isRemoteDevice = device
    ? device.kind === "ssh"
    : deviceKind
      ? deviceKind === "ssh"
      : deviceId !== "local";

  const selectedRequiresManualEngine =
    selectedOption !== undefined &&
    !isRemoteDevice &&
    !selectedOption.engineInstalled &&
    !isAutoInstallableLocalEngine(selectedOption.engine);

  const selectedMissingRemoteContainerEngine =
    selectedOption !== undefined &&
    isRemoteDevice &&
    isRemoteContainerEngine(selectedOption.engine) &&
    !selectedOption.engineInstalled;

  const isUnreachable = Boolean(device && !device.reachable);

  const disableReason = isUnreachable
    ? null
    : selectedMissingRemoteContainerEngine
      ? (device?.runtimeWarning ??
        t("localModels.install.requiresManualEngineHint", {
          engine: t(getEngineLabelKey(selectedOption.engine)),
        }))
      : selectedOption?.fitStatus === "noFit"
        ? t("localModels.install.noFitDisabledHint")
        : selectedRequiresManualEngine && selectedOption
          ? t("localModels.install.requiresManualEngineHint", {
              engine: t(getEngineLabelKey(selectedOption.engine)),
            })
          : null;

  const isDeployBlocked = isUnreachable || Boolean(disableReason);

  const toggleTool = (toolId: BindableAppId, checked: boolean) => {
    if (toolId === "gemini") return;
    setSelectedTools((prev) =>
      checked
        ? Array.from(new Set([...prev, toolId]))
        : prev.filter((id) => id !== toolId),
    );
  };

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent closeLabel={t("common.close")} className="flex flex-col">
        <SheetHeader>
          <SheetTitle>{model.displayName}</SheetTitle>
        </SheetHeader>

        <div className="min-h-0 flex-1 space-y-5 overflow-y-auto px-6 py-4">
          {device && !device.reachable && (
            <div className="flex items-start gap-2 rounded-panel bg-danger-soft px-3.5 py-2.5 text-caption text-danger-text">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span className="break-words">
                {device.errorMessage ?? t("localModels.ssh.unreachableBanner")}
              </span>
            </div>
          )}

          {device?.reachable && device.runtimeWarning && (
            <div className="flex items-start gap-2 rounded-panel bg-warning-soft px-3.5 py-2.5 text-caption text-warning-text">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <span className="break-words">{device.runtimeWarning}</span>
            </div>
          )}

          <div className="space-y-2">
            <div className="text-caption font-medium text-fg-2">
              {t("localModels.install.engineLabel")}
            </div>
            <div role="radiogroup" className="space-y-2">
              {model.installOptions.map((opt) => {
                const active = opt.recipeId === selectedOption?.recipeId;
                const fitMeta = getFitStatusMeta(opt.fitStatus);
                const requiresManualEngine =
                  !isRemoteDevice &&
                  !opt.engineInstalled &&
                  !isAutoInstallableLocalEngine(opt.engine);
                const neededGb =
                  opt.estVramGbAt64k > 0 ? opt.estVramGbAt64k : opt.weightGb;

                return (
                  <button
                    key={opt.recipeId}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    onClick={() => setSelectedRecipeId(opt.recipeId)}
                    className={cn(
                      "flex w-full items-center justify-between gap-3 rounded-panel border px-3.5 py-2.5 text-left transition-colors",
                      active
                        ? "border-border-strong bg-selected"
                        : "border-border bg-surface hover:bg-subtle",
                    )}
                  >
                    <div className="min-w-0 space-y-0.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-medium text-fg-1">
                          {t(getEngineLabelKey(opt.engine))}
                        </span>
                        {opt.recommended && (
                          <span className="rounded-full bg-action-soft px-2 py-0.5 text-[11px] font-medium text-action-text">
                            {t("localModels.recommended")}
                          </span>
                        )}
                        {!isRemoteDevice &&
                          !opt.engineInstalled &&
                          isAutoInstallableLocalEngine(opt.engine) && (
                            <span
                              data-testid={`auto-install-hint-${opt.recipeId}`}
                              className="rounded-full bg-subtle px-2 py-0.5 text-[11px] font-medium text-fg-2"
                            >
                              {t("localModels.install.autoInstallEngine", {
                                engine: t(getEngineLabelKey(opt.engine)),
                              })}
                            </span>
                          )}
                        {requiresManualEngine && (
                          <span className="rounded-full bg-warning-soft px-2 py-0.5 text-[11px] font-medium text-warning-text">
                            {t("localModels.install.requiresManualEngine", {
                              engine: t(getEngineLabelKey(opt.engine)),
                            })}
                          </span>
                        )}
                      </div>
                      <div className="text-caption text-fg-3">
                        {t(getEngineDescKey(opt.engine))}
                      </div>
                      <div className="text-caption tabular-nums text-fg-2">
                        {opt.quant} · {opt.weightGb.toFixed(1)} GB ·{" "}
                        {device
                          ? t("localModels.install.memoryBudget", {
                              needed: neededGb.toFixed(1),
                              available: device.memoryPoolGb.toFixed(1),
                            })
                          : `${neededGb.toFixed(1)} GB`}{" "}
                        · {Math.round(opt.estDecodeTokS)} tok/s
                      </div>
                    </div>
                    <span
                      className={cn(
                        "shrink-0 rounded-full px-2 py-0.5 text-[11px] font-medium",
                        fitMeta.badgeClass,
                      )}
                    >
                      {t(fitMeta.labelKey)}
                    </span>
                  </button>
                );
              })}
            </div>
            {isRemoteDevice && selectedOption && (
              <div
                data-testid="ssh-remote-deploy-note"
                className="rounded-panel border border-border bg-subtle/60 px-3.5 py-2.5 text-caption text-fg-2"
              >
                {t(
                  isRemoteContainerEngine(selectedOption.engine)
                    ? "localModels.install.sshContainerHint"
                    : "localModels.install.sshRemoteHint",
                )}
              </div>
            )}
          </div>

          <div className="space-y-2">
            <div className="text-caption font-medium text-fg-2">
              {t("localModels.install.bindAfterInstall")}
            </div>
            <div className="grid grid-cols-2 gap-2">
              {BINDABLE_TOOL_IDS.map((toolId) => {
                const disabled = toolId === "gemini";
                const checked = !disabled && selectedTools.includes(toolId);
                return (
                  <label
                    key={toolId}
                    className={cn(
                      "flex items-center justify-between gap-2 rounded-control border px-3 py-2 text-body",
                      disabled
                        ? "cursor-not-allowed border-border bg-subtle/40 text-fg-3 opacity-70"
                        : checked
                          ? "cursor-pointer border-border-strong bg-subtle font-medium text-fg-1"
                          : "cursor-pointer border-border bg-surface text-fg-2",
                    )}
                  >
                    <span className="flex items-center gap-2">
                      <Checkbox
                        checked={checked}
                        disabled={disabled}
                        onCheckedChange={(v) => toggleTool(toolId, v)}
                      />
                      <span>{BINDABLE_TOOL_LABELS[toolId]}</span>
                    </span>
                    {disabled && (
                      <span className="text-[11px] text-fg-3">
                        {t("localModels.bind.unsupported")}
                      </span>
                    )}
                  </label>
                );
              })}
            </div>
            {(selectedTools.includes("claude") ||
              selectedTools.includes("codex")) && (
              <div className="rounded-control bg-subtle px-3 py-2 text-caption text-fg-2">
                {t("localModels.bind.proxyAutoEnableNotice")}
              </div>
            )}
          </div>

          {selectedOption?.engine !== "ollama" && (
            <div className="flex items-center justify-between rounded-panel border border-border px-3.5 py-2.5">
              <span className="text-body text-fg-1">
                {t("localModels.keepAlive")}
              </span>
              <Switch checked={keepAlive} onCheckedChange={setKeepAlive} />
            </div>
          )}

          {disableReason && (
            <div className="rounded-control bg-warning-soft px-3 py-2 text-caption text-warning-text">
              {disableReason}
            </div>
          )}
        </div>

        <SheetFooter>
          <Button
            variant="neutral"
            size="compact"
            onClick={() => onOpenChange(false)}
          >
            {t("common.cancel")}
          </Button>
          <Button
            variant="solid"
            size="compact"
            disabled={isSubmitting || !selectedOption || isDeployBlocked}
            data-testid="confirm-deploy-btn"
            onClick={() => {
              if (!selectedOption) return;
              onConfirmDeploy({
                deviceId,
                modelId: model.modelId,
                recipeId: selectedOption.recipeId,
                bindTools: selectedTools,
                keepAlive,
              });
            }}
          >
            {t("localModels.install.startDeploy")}
          </Button>
        </SheetFooter>
      </SheetContent>
    </Sheet>
  );
}
