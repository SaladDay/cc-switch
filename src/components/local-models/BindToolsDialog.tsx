import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import type { BindableAppId, LocalService } from "@/lib/api/localModels";
import { APP_DISPLAY_NAME } from "@/components/shell/AppGlyph";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { cn } from "@/lib/utils";

const BINDABLE_TOOL_IDS = ["claude", "codex", "opencode", "gemini"] as const;

const BINDABLE_TOOL_LABELS: Record<BindableAppId, string> = {
  claude: APP_DISPLAY_NAME.claude,
  codex: APP_DISPLAY_NAME.codex,
  opencode: APP_DISPLAY_NAME.opencode,
  gemini: APP_DISPLAY_NAME.gemini,
};

interface BindToolsDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  service: LocalService | null;
  isSubmitting: boolean;
  onConfirm: (sourceId: string, targetApps: BindableAppId[]) => void;
}

export function BindToolsDialog({
  open,
  onOpenChange,
  service,
  isSubmitting,
  onConfirm,
}: BindToolsDialogProps) {
  const { t } = useTranslation();
  const [selected, setSelected] = useState<BindableAppId[]>([]);

  useEffect(() => {
    if (open && service) {
      setSelected(
        service.boundTools
          .map((b) => b.appType)
          .filter((id) => id !== "gemini"),
      );
    }
  }, [service?.sourceId, open]);

  if (!service) return null;

  const isServiceOffline =
    service.status !== "running" && service.status !== "external";

  const toggle = (appId: BindableAppId, checked: boolean) => {
    if (appId === "gemini") return;
    if (checked && isServiceOffline) return;
    setSelected((prev) =>
      checked
        ? Array.from(new Set([...prev, appId]))
        : prev.filter((id) => id !== appId),
    );
  };

  const initialSelected = service.boundTools
    .map((b) => b.appType)
    .filter((id) => id !== "gemini");
  const isUnchanged =
    selected.length === initialSelected.length &&
    [...selected]
      .sort()
      .every((id, idx) => id === [...initialSelected].sort()[idx]);

  const usesProxyTranslation =
    selected.includes("claude") || selected.includes("codex");

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent zIndex="nested" className="max-w-md">
        <DialogHeader>
          <DialogTitle>
            {t("localModels.bind.title", { name: service.displayName })}
          </DialogTitle>
        </DialogHeader>

        <div className="space-y-3 px-6 py-2">
          {isServiceOffline && (
            <div
              data-testid="bind-offline-notice"
              className="rounded-control bg-warning-soft px-3 py-2 text-caption text-warning-text"
            >
              {t("localModels.bind.offlineNotice")}
            </div>
          )}
          {service.needsContextUpgrade && service.engine === "ollama" && (
            <div className="rounded-control bg-warning-soft px-3 py-2 text-caption text-warning-text">
              {t("localModels.bind.autoUpgradeNotice")}
            </div>
          )}
          {usesProxyTranslation && (
            <div className="rounded-control bg-subtle px-3 py-2 text-caption text-fg-2">
              {t("localModels.bind.proxyAutoEnableNotice")}
            </div>
          )}

          <div className="space-y-2">
            {BINDABLE_TOOL_IDS.map((toolId) => {
              const checked = toolId !== "gemini" && selected.includes(toolId);
              const disabled =
                toolId === "gemini" || (isServiceOffline && !checked);
              return (
                <label
                  key={toolId}
                  className={cn(
                    "flex items-center justify-between rounded-control border px-3.5 py-2.5 text-body",
                    disabled
                      ? "cursor-not-allowed border-border bg-subtle/40 text-fg-3 opacity-70"
                      : checked
                        ? "cursor-pointer border-border-strong bg-subtle font-medium text-fg-1"
                        : "cursor-pointer border-border bg-surface text-fg-2",
                  )}
                >
                  <span className="flex items-center gap-2">
                    <span>{BINDABLE_TOOL_LABELS[toolId]}</span>
                    {disabled && (
                      <span className="rounded-full bg-subtle px-2 py-0.5 text-[11px] font-normal text-fg-3">
                        {t("localModels.bind.unsupported")}
                      </span>
                    )}
                  </span>
                  <Checkbox
                    checked={checked}
                    disabled={disabled}
                    data-testid={`bind-tool-checkbox-${toolId}`}
                    onCheckedChange={(v) => toggle(toolId, v)}
                  />
                </label>
              );
            })}
          </div>
        </div>

        <DialogFooter>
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
            disabled={isSubmitting || isUnchanged}
            data-testid="confirm-bind-tools-btn"
            onClick={() => onConfirm(service.sourceId, selected)}
          >
            {t("localModels.bind.confirm")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
