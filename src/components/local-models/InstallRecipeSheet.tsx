import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import type {
  BindableAppId,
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

interface InstallRecipeSheetProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  model: DiscoverModel | null;
  deviceId: string;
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
    if (model) {
      setSelectedRecipeId(
        model.recommendedRecipeId ||
          model.installOptions[0]?.recipeId ||
          "",
      );
      setSelectedTools(["claude"]);
      setKeepAlive(true);
    }
  }, [model]);

  if (!model) return null;

  const selectedOption =
    model.installOptions.find((o) => o.recipeId === selectedRecipeId) ??
    model.installOptions[0];

  const toggleTool = (toolId: BindableAppId, checked: boolean) => {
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

        <div className="flex-1 space-y-5 overflow-y-auto px-6 py-4">
          <div className="space-y-2">
            <div className="text-caption font-medium text-fg-2">
              {t("localModels.install.engineLabel")}
            </div>
            <div className="space-y-2">
              {model.installOptions.map((opt) => {
                const active = opt.recipeId === selectedOption?.recipeId;
                const fitMeta = getFitStatusMeta(opt.fitStatus);

                return (
                  <button
                    key={opt.recipeId}
                    type="button"
                    onClick={() => setSelectedRecipeId(opt.recipeId)}
                    className={cn(
                      "flex w-full items-center justify-between gap-3 rounded-panel border px-3.5 py-2.5 text-left transition-colors",
                      active
                        ? "border-border-strong bg-selected"
                        : "border-border bg-surface hover:bg-subtle",
                    )}
                  >
                    <div className="min-w-0 space-y-0.5">
                      <div className="flex items-center gap-2">
                        <span className="font-medium text-fg-1">
                          {t(getEngineLabelKey(opt.engine))}
                        </span>
                        {opt.recommended && (
                          <span className="rounded-full bg-action-soft px-2 py-0.5 text-[11px] font-medium text-action-text">
                            {t("localModels.recommended")}
                          </span>
                        )}
                      </div>
                      <div className="text-caption tabular-nums text-fg-2">
                        {opt.quant} · {opt.weightGb.toFixed(1)} GB ·{" "}
                        {Math.round(opt.estDecodeTokS)} tok/s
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
          </div>

          <div className="space-y-2">
            <div className="text-caption font-medium text-fg-2">
              {t("localModels.install.bindAfterInstall")}
            </div>
            <div className="grid grid-cols-2 gap-2">
              {BINDABLE_TOOL_IDS.map((toolId) => {
                const checked = selectedTools.includes(toolId);
                return (
                  <label
                    key={toolId}
                    className={cn(
                      "flex cursor-pointer items-center gap-2 rounded-control border px-3 py-2 text-body",
                      checked
                        ? "border-border-strong bg-subtle font-medium text-fg-1"
                        : "border-border bg-surface text-fg-2",
                    )}
                  >
                    <Checkbox
                      checked={checked}
                      onCheckedChange={(v) => toggleTool(toolId, v)}
                    />
                    <span>{BINDABLE_TOOL_LABELS[toolId]}</span>
                  </label>
                );
              })}
            </div>
          </div>

          <div className="flex items-center justify-between rounded-panel border border-border px-3.5 py-2.5">
            <span className="text-body text-fg-1">
              {t("localModels.keepAlive")}
            </span>
            <Switch checked={keepAlive} onCheckedChange={setKeepAlive} />
          </div>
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
            disabled={isSubmitting || !selectedOption}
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
