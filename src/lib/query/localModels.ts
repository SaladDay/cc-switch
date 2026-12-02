import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  localModelsApi,
  type BindToolsRequest,
  type DeployRequest,
  type LocalModelsOverview,
  type RemoveServiceRequest,
  type SshScanRequest,
} from "@/lib/api/localModels";

export const localModelsKeys = {
  all: ["localModels"] as const,
  overview: ["localModels", "overview"] as const,
};

export function useLocalModelsOverviewQuery(options?: { enabled?: boolean }) {
  return useQuery<LocalModelsOverview>({
    queryKey: localModelsKeys.overview,
    queryFn: () => localModelsApi.getOverview(),
    retry: false,
    staleTime: 15_000,
    enabled: options?.enabled ?? true,
  });
}

export function useSelectLocalDeviceMutation() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (deviceId: string) => localModelsApi.selectDevice(deviceId),
    onSuccess: () =>
      Promise.all([
        qc.invalidateQueries({ queryKey: localModelsKeys.overview }),
      ]),
  });
}

export function useScanSshDeviceMutation() {
  return useMutation({
    mutationFn: (req: SshScanRequest) => localModelsApi.scanSshDevice(req),
  });
}

export function useAddSshDeviceMutation() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (req: SshScanRequest) => localModelsApi.addSshDevice(req),
    onSuccess: () =>
      Promise.all([
        qc.invalidateQueries({ queryKey: localModelsKeys.overview }),
      ]),
  });
}

export function useRemoveSshDeviceMutation() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (deviceId: string) => localModelsApi.removeSshDevice(deviceId),
    onSuccess: () =>
      Promise.all([
        qc.invalidateQueries({ queryKey: localModelsKeys.overview }),
        qc.invalidateQueries({ queryKey: ["providers"] }),
        qc.invalidateQueries({ queryKey: ["proxyStatus"] }),
        qc.invalidateQueries({ queryKey: ["proxyTakeoverStatus"] }),
        qc.invalidateQueries({ queryKey: ["opencodeDefaultModel"] }),
      ]),
  });
}

export function useStartDeployMutation() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (req: DeployRequest) => localModelsApi.startDeploy(req),
    onSuccess: () =>
      Promise.all([
        qc.invalidateQueries({ queryKey: localModelsKeys.overview }),
      ]),
  });
}

export function useBindLocalToolsMutation() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (req: BindToolsRequest) => localModelsApi.bindTools(req),
    onSuccess: () =>
      Promise.all([
        qc.invalidateQueries({ queryKey: localModelsKeys.overview }),
        qc.invalidateQueries({ queryKey: ["providers"] }),
        qc.invalidateQueries({ queryKey: ["proxyStatus"] }),
        qc.invalidateQueries({ queryKey: ["proxyTakeoverStatus"] }),
        qc.invalidateQueries({ queryKey: ["opencodeDefaultModel"] }),
      ]),
  });
}

export function useStartLocalServiceMutation() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (sourceId: string) => localModelsApi.startService(sourceId),
    onSuccess: () =>
      Promise.all([
        qc.invalidateQueries({ queryKey: localModelsKeys.overview }),
      ]),
  });
}

export function useStopLocalServiceMutation() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (sourceId: string) => localModelsApi.stopService(sourceId),
    onSuccess: () =>
      Promise.all([
        qc.invalidateQueries({ queryKey: localModelsKeys.overview }),
        qc.invalidateQueries({ queryKey: ["providers"] }),
        qc.invalidateQueries({ queryKey: ["proxyStatus"] }),
        qc.invalidateQueries({ queryKey: ["proxyTakeoverStatus"] }),
        qc.invalidateQueries({ queryKey: ["opencodeDefaultModel"] }),
      ]),
  });
}

export function useRemoveLocalServiceMutation() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (req: RemoveServiceRequest) =>
      localModelsApi.removeService(req),
    onSuccess: () =>
      Promise.all([
        qc.invalidateQueries({ queryKey: localModelsKeys.overview }),
        qc.invalidateQueries({ queryKey: ["providers"] }),
        qc.invalidateQueries({ queryKey: ["proxyStatus"] }),
        qc.invalidateQueries({ queryKey: ["proxyTakeoverStatus"] }),
        qc.invalidateQueries({ queryKey: ["opencodeDefaultModel"] }),
      ]),
  });
}

export function useSetKeepAliveMutation() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({
      sourceId,
      keepAlive,
    }: {
      sourceId: string;
      keepAlive: boolean;
    }) => localModelsApi.setKeepAlive(sourceId, keepAlive),
    onSuccess: () =>
      Promise.all([
        qc.invalidateQueries({ queryKey: localModelsKeys.overview }),
      ]),
  });
}

export function useTestLocalServiceMutation() {
  return useMutation({
    mutationFn: (sourceId: string) => localModelsApi.testService(sourceId),
  });
}
