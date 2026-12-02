import { useEffect, useSyncExternalStore } from "react";
import { useQueryClient, type QueryClient } from "@tanstack/react-query";
import { listen } from "@tauri-apps/api/event";
import i18n from "@/i18n";
import { toast } from "@/lib/toast";
import type { DeployProgressEvent, DeployRequest } from "@/lib/api/localModels";
import { classifyLocalModelError } from "@/lib/localModels/errorGuidance";
import { localModelsKeys } from "@/lib/query/localModels";

export interface DeployStoreState {
  jobs: Record<string, DeployProgressEvent>;
  focusedJobId: string | null;
  cancellingJobIds: Record<string, boolean>;
  progress: DeployProgressEvent | null;
  lastRequest: DeployRequest | null;
  sheetOpen: boolean;
}

const STALE_SYNC_GRACE_MS = 5000;

const INITIAL_STATE: DeployStoreState = {
  jobs: {},
  focusedJobId: null,
  cancellingJobIds: {},
  progress: null,
  lastRequest: null,
  sheetOpen: false,
};

let snapshot: DeployStoreState = INITIAL_STATE;
const jobUpdatedAt = new Map<string, number>();
const listeners = new Set<() => void>();

function deriveFocusedProgress(
  jobs: Record<string, DeployProgressEvent>,
  focusedJobId: string | null,
): DeployProgressEvent | null {
  if (focusedJobId && jobs[focusedJobId]) {
    return jobs[focusedJobId];
  }
  const all = Object.values(jobs);
  return all.find((job) => !isTerminalDeployStage(job.stage)) ?? all[0] ?? null;
}

function updateSnapshot(
  patch: Partial<Omit<DeployStoreState, "progress">>,
): void {
  const jobs = patch.jobs ?? snapshot.jobs;
  const focusedJobId =
    patch.focusedJobId !== undefined
      ? patch.focusedJobId
      : snapshot.focusedJobId;
  const cancellingJobIds = patch.cancellingJobIds ?? snapshot.cancellingJobIds;
  const lastRequest =
    patch.lastRequest !== undefined ? patch.lastRequest : snapshot.lastRequest;
  const sheetOpen =
    patch.sheetOpen !== undefined ? patch.sheetOpen : snapshot.sheetOpen;
  snapshot = {
    jobs,
    focusedJobId,
    cancellingJobIds,
    progress: deriveFocusedProgress(jobs, focusedJobId),
    lastRequest,
    sheetOpen,
  };
  emitChange();
}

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

export function getActiveDeployJobs(
  jobs: Record<string, DeployProgressEvent>,
): DeployProgressEvent[] {
  return Object.values(jobs).filter((job) => !isTerminalDeployStage(job.stage));
}

export function isModelDeploying(
  jobs: Record<string, DeployProgressEvent>,
  modelId: string,
): boolean {
  return Object.values(jobs).some(
    (job) => job.modelId === modelId && !isTerminalDeployStage(job.stage),
  );
}

export function setDeployProgress(progress: DeployProgressEvent | null) {
  if (!progress) {
    jobUpdatedAt.clear();
    updateSnapshot({
      jobs: {},
      focusedJobId: null,
      cancellingJobIds: {},
    });
    return;
  }
  jobUpdatedAt.set(progress.jobId, Date.now());
  const nextJobs = { ...snapshot.jobs, [progress.jobId]: progress };
  const nextCancelling = isTerminalDeployStage(progress.stage)
    ? Object.fromEntries(
        Object.entries(snapshot.cancellingJobIds).filter(
          ([id]) => id !== progress.jobId,
        ),
      )
    : snapshot.cancellingJobIds;
  const curFocused = snapshot.focusedJobId
    ? snapshot.jobs[snapshot.focusedJobId]
    : null;
  const shouldFocus =
    !snapshot.focusedJobId ||
    snapshot.focusedJobId === progress.jobId ||
    (curFocused != null &&
      isTerminalDeployStage(curFocused.stage) &&
      !snapshot.sheetOpen);
  updateSnapshot({
    jobs: nextJobs,
    focusedJobId: shouldFocus ? progress.jobId : snapshot.focusedJobId,
    cancellingJobIds: nextCancelling,
  });
}

export function seedDeployStart(progress: DeployProgressEvent) {
  jobUpdatedAt.set(progress.jobId, Date.now());
  const existing = snapshot.jobs[progress.jobId];
  const nextJobs = existing
    ? snapshot.jobs
    : { ...snapshot.jobs, [progress.jobId]: progress };
  updateSnapshot({
    jobs: nextJobs,
    focusedJobId: progress.jobId,
  });
}

export function setFocusedJobId(jobId: string | null) {
  updateSnapshot({ focusedJobId: jobId });
}

export function setJobCancelling(jobId: string, cancelling: boolean) {
  const next = { ...snapshot.cancellingJobIds };
  if (cancelling) {
    next[jobId] = true;
  } else {
    delete next[jobId];
  }
  updateSnapshot({ cancellingJobIds: next });
}

export function clearStaleJob(jobId: string) {
  if (!(jobId in snapshot.jobs) && !(jobId in snapshot.cancellingJobIds)) {
    return;
  }
  jobUpdatedAt.delete(jobId);
  const nextJobs = { ...snapshot.jobs };
  delete nextJobs[jobId];
  const nextCancelling = { ...snapshot.cancellingJobIds };
  delete nextCancelling[jobId];
  const nextFocused =
    snapshot.focusedJobId === jobId ? null : snapshot.focusedJobId;
  updateSnapshot({
    jobs: nextJobs,
    cancellingJobIds: nextCancelling,
    focusedJobId: nextFocused,
  });
}

export function syncActiveDeploys(
  activeDeploys: DeployProgressEvent[] | undefined,
) {
  if (!activeDeploys) return;
  const now = Date.now();
  const activeById = new Map(activeDeploys.map((d) => [d.jobId, d]));
  const nextJobs: Record<string, DeployProgressEvent> = { ...snapshot.jobs };
  let changed = false;

  for (const active of activeDeploys) {
    jobUpdatedAt.set(active.jobId, now);
    const prev = nextJobs[active.jobId];
    if (
      !prev ||
      prev.stage !== active.stage ||
      prev.progressPct !== active.progressPct ||
      prev.message !== active.message
    ) {
      nextJobs[active.jobId] = active;
      changed = true;
    }
  }

  for (const [id, job] of Object.entries(nextJobs)) {
    if (!isTerminalDeployStage(job.stage) && !activeById.has(id)) {
      const updatedAt = jobUpdatedAt.get(id) ?? 0;
      if (now - updatedAt > STALE_SYNC_GRACE_MS) {
        delete nextJobs[id];
        jobUpdatedAt.delete(id);
        changed = true;
      }
    }
  }

  const nextFocused =
    snapshot.focusedJobId && nextJobs[snapshot.focusedJobId]
      ? snapshot.focusedJobId
      : (activeDeploys[0]?.jobId ?? null);
  if (changed || nextFocused !== snapshot.focusedJobId) {
    updateSnapshot({
      jobs: nextJobs,
      focusedJobId: nextFocused,
    });
  }
}

export function setLastDeployRequest(lastRequest: DeployRequest | null) {
  updateSnapshot({ lastRequest });
}

export function setDeploySheetOpen(sheetOpen: boolean) {
  updateSnapshot({ sheetOpen });
}

export function resetDeployStore() {
  jobUpdatedAt.clear();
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
    if (!snapshot.sheetOpen) {
      toast.success(i18n.t("localModels.deploy.backgroundReadyToast"));
    }
  } else if (payload.stage === "failed") {
    void qc.invalidateQueries({ queryKey: localModelsKeys.overview });
    if (!snapshot.sheetOpen) {
      const guided = classifyLocalModelError(payload.error ?? "", i18n.t);
      toast.error(guided.title);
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
