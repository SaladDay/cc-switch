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
    if (service) {
      setSelected(service.boundTools.map((b) => b.appType));
    }
  }, [service]);

  if (!service) return null;

  const toggle = (appId: BindableAppId, checked: boolean) => {
    setSelected((prev) =>
      checked
        ? Array.from(new Set([...prev, appId]))
        : prev.filter((id) => id !== appId),
    );
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>
            {t("localModels.bind.title", { name: service.displayName })}
          </DialogTitle>
        </DialogHeader>

        <div className="space-y-3 px-6 py-2">
          {service.needsContextUpgrade && service.engine === "ollama" && (
            <div className="rounded-control bg-warning-soft px-3 py-2 text-caption text-warning-text">
              {t("localModels.bind.autoUpgradeNotice")}
            </div>
          )}

          <div className="space-y-2">
            {BINDABLE_TOOL_IDS.map((toolId) => {
              const checked = selected.includes(toolId);
              return (
                <label
                  key={toolId}
                  className={cn(
                    "flex cursor-pointer items-center justify-between rounded-control border px-3.5 py-2.5 text-body",
                    checked
                      ? "border-border-strong bg-subtle font-medium text-fg-1"
                      : "border-border bg-surface text-fg-2",
                  )}
                >
                  <span>{BINDABLE_TOOL_LABELS[toolId]}</span>
                  <Checkbox
                    checked={checked}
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
            disabled={isSubmitting}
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
