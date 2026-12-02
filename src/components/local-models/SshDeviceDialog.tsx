import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Loader2,
} from "lucide-react";
import type { DeviceNode, SshScanRequest } from "@/lib/api/localModels";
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
  onScan: (request: SshScanRequest) => Promise<DeviceNode>;
  onSave: (request: SshScanRequest) => Promise<void>;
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
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [cacheDir, setCacheDir] = useState("");
  const [registryMirror, setRegistryMirror] = useState("");
  const [hfEndpoint, setHfEndpoint] = useState("");
  const [scanned, setScanned] = useState<DeviceNode | null>(null);
  const [scanError, setScanError] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const probeReqIdRef = useRef(0);

  useEffect(() => {
    if (!open) {
      probeReqIdRef.current += 1;
      setTarget("");
      setDisplayName("");
      setShowAdvanced(false);
      setCacheDir("");
      setRegistryMirror("");
      setHfEndpoint("");
      setScanned(null);
      setScanError(null);
      setSaveError(null);
    }
  }, [open]);

  const buildRequest = (): SshScanRequest => ({
    target: target.trim(),
    displayName: displayName.trim() || undefined,
    cacheDir: cacheDir.trim() || undefined,
    registryMirror: registryMirror.trim() || undefined,
    hfEndpoint: hfEndpoint.trim() || undefined,
  });

  const handleProbe = async () => {
    const reqId = ++probeReqIdRef.current;
    setScanError(null);
    setSaveError(null);
    setScanned(null);
    try {
      const dev = await onScan(buildRequest());
      if (probeReqIdRef.current !== reqId) return;
      setScanned(dev);
    } catch (err) {
      if (probeReqIdRef.current !== reqId) return;
      setScanError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleSave = async () => {
    setSaveError(null);
    try {
      await onSave(buildRequest());
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>{t("localModels.ssh.dialogTitle")}</DialogTitle>
        </DialogHeader>

        <div className="min-h-0 flex-auto space-y-4 overflow-y-auto px-6 py-2">
          <div className="space-y-1.5">
            <Label htmlFor="ssh-target-input">
              {t("localModels.ssh.targetLabel")}
            </Label>
            <div className="flex gap-2">
              <Input
                id="ssh-target-input"
                value={target}
                disabled={isSaving}
                onChange={(e) => {
                  probeReqIdRef.current += 1;
                  setTarget(e.target.value);
                  setScanned(null);
                  setScanError(null);
                  setSaveError(null);
                }}
                placeholder={t("localModels.ssh.targetPlaceholder")}
              />
              <Button
                variant="neutral"
                size="compact"
                disabled={!target.trim() || isScanning || isSaving}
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
            <p className="text-caption text-fg-3">
              {t("localModels.ssh.targetHint")}{" "}
              {t("localModels.ssh.keyAuthHint")}
            </p>
          </div>

          <div className="space-y-1.5">
            <Label htmlFor="ssh-name-input">
              {t("localModels.ssh.nameLabel")}
            </Label>
            <Input
              id="ssh-name-input"
              value={displayName}
              disabled={isSaving}
              onChange={(e) => setDisplayName(e.target.value)}
              placeholder={t("localModels.ssh.namePlaceholder")}
            />
          </div>

          <div className="rounded-panel border border-border">
            <button
              type="button"
              onClick={() => setShowAdvanced((v) => !v)}
              className="flex w-full items-center justify-between px-3 py-2 text-caption font-medium text-fg-2 hover:text-fg-1"
            >
              <span>{t("localModels.ssh.advanced")}</span>
              {showAdvanced ? (
                <ChevronDown className="h-3.5 w-3.5" />
              ) : (
                <ChevronRight className="h-3.5 w-3.5" />
              )}
            </button>
            {showAdvanced && (
              <div className="space-y-3 border-t border-border px-3 py-3">
                <div className="space-y-1">
                  <Label htmlFor="ssh-cache-input" className="text-caption">
                    {t("localModels.ssh.cacheDirLabel")}
                  </Label>
                  <Input
                    id="ssh-cache-input"
                    value={cacheDir}
                    onChange={(e) => setCacheDir(e.target.value)}
                    placeholder={t("localModels.ssh.cacheDirPlaceholder")}
                  />
                </div>
                <div className="space-y-1">
                  <Label htmlFor="ssh-mirror-input" className="text-caption">
                    {t("localModels.ssh.registryMirrorLabel")}
                  </Label>
                  <Input
                    id="ssh-mirror-input"
                    value={registryMirror}
                    onChange={(e) => setRegistryMirror(e.target.value)}
                    placeholder={t("localModels.ssh.registryMirrorPlaceholder")}
                  />
                </div>
                <div className="space-y-1">
                  <Label htmlFor="ssh-hf-input" className="text-caption">
                    {t("localModels.ssh.hfEndpointLabel")}
                  </Label>
                  <Input
                    id="ssh-hf-input"
                    value={hfEndpoint}
                    onChange={(e) => setHfEndpoint(e.target.value)}
                    placeholder={t("localModels.ssh.hfEndpointPlaceholder")}
                  />
                </div>
              </div>
            )}
          </div>

          {scanned && (
            <div className="space-y-2">
              {scanned.gpus.length === 0 ? (
                <div className="flex items-start gap-2 rounded-control bg-warning-soft px-3 py-2 text-caption text-warning-text">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                  <div>
                    <div className="font-medium">{scanned.displayName}</div>
                    <div className="tabular-nums">
                      {scanned.memoryPoolGb.toFixed(1)} GB
                    </div>
                  </div>
                </div>
              ) : (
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
              {scanned.runtimeWarning && (
                <div className="flex items-start gap-2 rounded-control bg-warning-soft px-3 py-2 text-caption text-warning-text">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span className="break-words">{scanned.runtimeWarning}</span>
                </div>
              )}
            </div>
          )}

          {(scanError || saveError) && (
            <div className="flex items-start gap-2 rounded-control bg-danger-soft px-3 py-2 text-caption text-danger-text">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span className="break-words">{saveError ?? scanError}</span>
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
            disabled={!target.trim() || isScanning || isSaving}
            onClick={() => void handleSave()}
            data-testid="ssh-save-btn"
          >
            {isSaving && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            {t("localModels.ssh.save")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
