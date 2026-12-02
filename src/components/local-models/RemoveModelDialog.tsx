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

const TOOL_LABELS: Record<BindableAppId, string> = {
  claude: APP_DISPLAY_NAME.claude,
  codex: APP_DISPLAY_NAME.codex,
  opencode: APP_DISPLAY_NAME.opencode,
  gemini: APP_DISPLAY_NAME.gemini,
};

interface RemoveModelDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  service: LocalService | null;
  isSubmitting: boolean;
  onConfirm: (sourceId: string, deleteWeights: boolean) => void;
}

export function RemoveModelDialog({
  open,
  onOpenChange,
  service,
  isSubmitting,
  onConfirm,
}: RemoveModelDialogProps) {
  const { t } = useTranslation();
  const [deleteWeights, setDeleteWeights] = useState(false);

  useEffect(() => {
    if (!open) setDeleteWeights(false);
  }, [open]);

  if (!service) return null;

  const canDeleteLocalWeights =
    service.engine === "ollama" ||
    (service.engine === "llama_cpp" && !service.isRemote);
  const boundLabels = service.boundTools.map((b) => TOOL_LABELS[b.appType]);

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent zIndex="alert" className="max-w-md">
        <DialogHeader>
          <DialogTitle>
            {t("localModels.remove.title", { name: service.displayName })}
          </DialogTitle>
        </DialogHeader>

        <div className="space-y-3 px-6 py-2 text-body text-fg-2">
          <p>{t("localModels.remove.message")}</p>
          {boundLabels.length > 0 && (
            <p className="rounded-control bg-warning-soft px-3 py-2 text-caption text-warning-text">
              {t("localModels.remove.boundToolsWarning", {
                tools: boundLabels.join(", "),
              })}
            </p>
          )}
          {canDeleteLocalWeights && (
            <label className="flex cursor-pointer items-center gap-2 rounded-control border border-border px-3 py-2 text-fg-1">
              <Checkbox
                checked={deleteWeights}
                onCheckedChange={(v) => setDeleteWeights(v)}
              />
              <span>{t("localModels.remove.deleteWeights")}</span>
              {service.weightGb > 0 && (
                <span className="ml-auto shrink-0 text-caption tabular-nums text-fg-3">
                  ~{service.weightGb.toFixed(1)} GB
                </span>
              )}
            </label>
          )}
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
            variant="destructive"
            size="compact"
            disabled={isSubmitting}
            onClick={() => onConfirm(service.sourceId, deleteWeights)}
          >
            {t("localModels.actions.remove")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
