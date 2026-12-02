import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import type { LocalService } from "@/lib/api/localModels";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";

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
          {canDeleteLocalWeights && (
            <label className="flex cursor-pointer items-center gap-2 rounded-control border border-border px-3 py-2 text-fg-1">
              <Checkbox
                checked={deleteWeights}
                onCheckedChange={(v) => setDeleteWeights(v)}
              />
              <span>{t("localModels.remove.deleteWeights")}</span>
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
