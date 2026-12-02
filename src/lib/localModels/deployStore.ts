import { useEffect, useSyncExternalStore } from "react";
import { useQueryClient, type QueryClient } from "@tanstack/react-query";
import { listen } from "@tauri-apps/api/event";
import i18n from "@/i18n";
import { toast } from "@/lib/toast";
import type { DeployProgressEvent, DeployRequest } from "@/lib/api/localModels";
import { localModelsKeys } from "@/lib/query/localModels";

export interface DeployStoreState {
  progress: DeployProgressEvent | null;
  lastRequest: DeployRequest | null;
  sheetOpen: boolean;
}

const INITIAL_STATE: DeployStoreState = {
  progress: null,
  lastRequest: null,
  sheetOpen: false,
};

let snapshot: DeployStoreState = INITIAL_STATE;
const listeners = new Set<() => void>();

function emitChange() {
  for (const listener of listeners) {
    listener();
  }
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function getSnapshot() {
  return snapshot;
}

export function isTerminalDeployStage(
  stage: DeployProgressEvent["stage"],
): boolean {
  return stage === "ready" || stage === "failed" || stage === "cancelled";
}

export function setDeployProgress(progress: DeployProgressEvent | null) {
  snapshot = { ...snapshot, progress };
  emitChange();
}

export function seedDeployStart(progress: DeployProgressEvent) {
  if (snapshot.progress?.jobId === progress.jobId) {
    return;
  }
  snapshot = { ...snapshot, progress };
  emitChange();
}

export function syncActiveDeploys(
  activeDeploys: DeployProgressEvent[] | undefined,
) {
  const active = activeDeploys?.[0];
  if (!active) return;
  const prev = snapshot.progress;
  if (!prev || (isTerminalDeployStage(prev.stage) && !snapshot.sheetOpen)) {
    snapshot = { ...snapshot, progress: active };
    emitChange();
  }
}

export function setLastDeployRequest(lastRequest: DeployRequest | null) {
  snapshot = { ...snapshot, lastRequest };
  emitChange();
}

export function setDeploySheetOpen(sheetOpen: boolean) {
  snapshot = { ...snapshot, sheetOpen };
  emitChange();
}

export function resetDeployStore() {
  snapshot = INITIAL_STATE;
  emitChange();
}

export function useLocalModelsDeployState(): DeployStoreState {
  return useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
}

let activeHookRefs = 0;
let currentUnlisten: (() => void) | undefined;
let listeningQueryClient: QueryClient | null = null;
let listenerGeneration = 0;

function handleDeployEvent(qc: QueryClient, payload: DeployProgressEvent) {
  setDeployProgress(payload);
  if (payload.stage === "ready") {
    void Promise.all([
      qc.invalidateQueries({ queryKey: localModelsKeys.overview }),
      qc.invalidateQueries({ queryKey: ["providers"] }),
      qc.invalidateQueries({ queryKey: ["proxyStatus"] }),
      qc.invalidateQueries({ queryKey: ["proxyTakeoverStatus"] }),
      qc.invalidateQueries({ queryKey: ["opencodeDefaultModel"] }),
    ]);
    void qc.refetchQueries({ queryKey: localModelsKeys.overview });
    if (!snapshot.sheetOpen) {
      toast.success(i18n.t("localModels.deploy.backgroundReadyToast"));
    }
  } else if (payload.stage === "failed") {
    void qc.invalidateQueries({ queryKey: localModelsKeys.overview });
    if (!snapshot.sheetOpen) {
      toast.error(payload.error ?? i18n.t("localModels.deploy.stageFailed"));
    }
  } else if (payload.stage === "cancelled") {
    void qc.invalidateQueries({ queryKey: localModelsKeys.overview });
  }
}

export function useLocalModelsDeployEvents() {
  const queryClient = useQueryClient();

  useEffect(() => {
    listeningQueryClient = queryClient;
    activeHookRefs += 1;
    if (activeHookRefs === 1) {
      const gen = ++listenerGeneration;
      void listen<DeployProgressEvent>(
        "local-models://deploy-progress",
        (event) => {
          if (gen !== listenerGeneration) return;
          const qc = listeningQueryClient ?? queryClient;
          handleDeployEvent(qc, event.payload);
        },
      )
        .then((fn) => {
          if (gen !== listenerGeneration || activeHookRefs === 0) {
            fn();
          } else {
            currentUnlisten = fn;
          }
        })
        .catch(() => undefined);
    }
    return () => {
      activeHookRefs = Math.max(0, activeHookRefs - 1);
      if (activeHookRefs === 0) {
        listenerGeneration += 1;
        currentUnlisten?.();
        currentUnlisten = undefined;
      }
    };
  }, [queryClient]);
}
