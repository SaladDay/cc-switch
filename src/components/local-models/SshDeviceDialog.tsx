import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { AlertCircle, CheckCircle2, Loader2 } from "lucide-react";
import type { DeviceNode } from "@/lib/api/localModels";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

interface SshDeviceDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  isScanning: boolean;
  isSaving: boolean;
  onScan: (target: string, displayName?: string) => Promise<DeviceNode>;
  onSave: (target: string, displayName?: string) => Promise<void>;
}

export function SshDeviceDialog({
  open,
  onOpenChange,
  isScanning,
  isSaving,
  onScan,
  onSave,
}: SshDeviceDialogProps) {
  const { t } = useTranslation();
  const [target, setTarget] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [scanned, setScanned] = useState<DeviceNode | null>(null);
  const [scanError, setScanError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) {
      setTarget("");
      setDisplayName("");
      setScanned(null);
      setScanError(null);
    }
  }, [open]);

  const handleProbe = async () => {
    setScanError(null);
    setScanned(null);
    try {
      const dev = await onScan(target, displayName || undefined);
      setScanned(dev);
    } catch (err) {
      setScanError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>{t("localModels.ssh.dialogTitle")}</DialogTitle>
        </DialogHeader>

        <div className="space-y-4 px-6 py-2">
          <div className="space-y-1.5">
            <Label htmlFor="ssh-target-input">
              {t("localModels.ssh.targetLabel")}
            </Label>
            <div className="flex gap-2">
              <Input
                id="ssh-target-input"
                value={target}
                onChange={(e) => setTarget(e.target.value)}
                placeholder="user@gpu-server"
              />
              <Button
                variant="neutral"
                size="compact"
                disabled={!target.trim() || isScanning}
                onClick={handleProbe}
                data-testid="ssh-probe-btn"
              >
                {isScanning ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  t("localModels.ssh.probe")
                )}
              </Button>
            </div>
          </div>

          <div className="space-y-1.5">
            <Label htmlFor="ssh-name-input">
              {t("localModels.ssh.nameLabel")}
            </Label>
            <Input
              id="ssh-name-input"
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              placeholder={t("localModels.ssh.namePlaceholder")}
            />
          </div>

          {scanned && (
            <div className="flex items-start gap-2 rounded-control bg-success-soft px-3 py-2 text-caption text-success-text">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
              <div>
                <div className="font-medium">{scanned.displayName}</div>
                <div className="tabular-nums">
                  {scanned.memoryPoolGb.toFixed(1)} GB
                </div>
              </div>
            </div>
          )}

          {scanError && (
            <div className="flex items-start gap-2 rounded-control bg-danger-soft px-3 py-2 text-caption text-danger-text">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span className="break-words">{scanError}</span>
            </div>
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
            variant="solid"
            size="compact"
            disabled={!target.trim() || isSaving}
            onClick={() => onSave(target, displayName || undefined)}
            data-testid="ssh-save-btn"
          >
            {t("localModels.ssh.save")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
