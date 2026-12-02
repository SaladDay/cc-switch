import { invoke } from "@tauri-apps/api/core";

export type DeviceKind = "local" | "ssh";
export type HardwareVendor = "apple" | "nvidia" | "amd" | "intel" | "cpu";
export type OsFamily = "macos" | "linux" | "windows";
export type FitStatus = "fit" | "tight" | "noFit";
export type LocalEngine =
  | "ollama"
  | "mlx"
  | "llama_cpp"
  | "lm_studio"
  | "vllm"
  | "sglang";
export type ServiceStatus =
  | "running"
  | "stopped"
  | "external"
  | "tunnelDisconnected"
  | "error";
export type DeployStage =
  | "preparing"
  | "installingEngine"
  | "downloading"
  | "configuring"
  | "starting"
  | "verifying"
  | "ready"
  | "failed"
  | "cancelled";
export type BindableAppId = "claude" | "codex" | "opencode" | "gemini";

export interface GpuDescriptor {
  index: number;
  name: string;
  totalVramGb: number;
  freeVramGb: number;
  inUseByExternal?: boolean;
  gpuUuid?: string | null;
  driverVersion?: string | null;
}

export interface EngineAvailability {
  engine: LocalEngine;
  installed: boolean;
  running: boolean;
  version?: string | null;
  executablePath?: string | null;
}

export interface DeviceNode {
  deviceId: string;
  displayName: string;
  kind: DeviceKind;
  vendor: HardwareVendor;
  osFamily: OsFamily;
  matchedSkuId?: string | null;
  sshTarget?: string | null;
  reachable: boolean;
  errorMessage?: string | null;
  runtimeWarning?: string | null;
  memoryPoolGb: number;
  totalMemoryGb: number;
  memoryBandwidthGbps: number;
  gpus: GpuDescriptor[];
  engines: EngineAvailability[];
}

export interface ModelInstallOption {
  recipeId: string;
  engine: LocalEngine;
  quant: string;
  weightGb: number;
  artifactRepo: string;
  artifactSource: string;
  filePattern?: string | null;
  engineInstalled: boolean;
  recommended: boolean;
  fitStatus: FitStatus;
  safeContextTokens: number;
  estDecodeTokS: number;
  estVramGbAt64k: number;
  kvDtype: string;
}

export interface DiscoverModel {
  modelId: string;
  displayName: string;
  family: string;
  license: string;
  totalParamsB: number;
  activeParamsB: number;
  codingScore: number;
  benchmarkName: string;
  nativeMaxTokens: number;
  supports1mContext: boolean;
  toolCall: boolean;
  reasoning: boolean;
  tags: string[];
  fitStatus: FitStatus;
  recommendedEngine: LocalEngine;
  recommendedRecipeId: string;
  safeAutoContextTokens: number;
  estDecodeTokS: number;
  estVramGbAt64k: number;
  isPareto: boolean;
  isSweetSpot: boolean;
  isFeatured: boolean;
  hasVerifiedBenchmark: boolean;
  isInstalled: boolean;
  installedSourceId?: string | null;
  installOptions: ModelInstallOption[];
}

export interface ActiveBinding {
  appType: BindableAppId;
  providerId: string;
  isCurrent: boolean;
}

export interface LocalService {
  sourceId: string;
  deviceId: string;
  displayName: string;
  servedName: string;
  modelId?: string | null;
  engine: LocalEngine;
  engineVersion?: string | null;
  status: ServiceStatus;
  endpointUrl: string;
  effectiveContext: number;
  needsContextUpgrade: boolean;
  measuredTokS?: number | null;
  weightGb: number;
  managed: boolean;
  keepAlive: boolean;
  removable: boolean;
  supportsAnthropic: boolean;
  isRemote?: boolean;
  sshTarget?: string | null;
  gpuIndices?: number[] | null;
  boundTools: ActiveBinding[];
}

export interface LocalModelsOverview {
  activeDeviceId: string;
  devices: DeviceNode[];
  discoverModels: DiscoverModel[];
  services: LocalService[];
  activeDeploys?: DeployProgressEvent[];
}

export interface DeployRequest {
  deviceId: string;
  modelId: string;
  recipeId: string;
  bindTools: BindableAppId[];
  keepAlive: boolean;
}

export interface DeployStartResponse {
  jobId: string;
  sourceId: string;
}

export interface DeployProgressEvent {
  jobId: string;
  modelId: string;
  recipeId: string;
  engine: LocalEngine;
  sourceId: string;
  stage: DeployStage;
  progressPct?: number | null;
  message?: string | null;
  error?: string | null;
  boundTools?: BindableAppId[];
  warnings?: string[];
}

export interface LocalServiceTestResult {
  ok: boolean;
  latencyMs: number;
  replyPreview?: string | null;
  error?: string | null;
}

export interface BindToolsRequest {
  sourceId: string;
  targetApps: BindableAppId[];
}

export interface BindToolsResult {
  sourceId: string;
  upgradedContext: boolean;
  effectiveSourceId: string;
  boundTools: ActiveBinding[];
  warnings: string[];
}

export interface SshScanRequest {
  target: string;
  displayName?: string;
  cacheDir?: string;
  registryMirror?: string;
  hfEndpoint?: string;
}

export interface SshScanResult {
  device: DeviceNode;
}

export interface RemoveServiceRequest {
  sourceId: string;
  deleteWeights: boolean;
}

export const localModelsApi = {
  getOverview: (): Promise<LocalModelsOverview> =>
    invoke("local_models_get_overview"),
  selectDevice: (deviceId: string): Promise<void> =>
    invoke("local_models_select_device", { deviceId }),
  scanSshDevice: (request: SshScanRequest): Promise<SshScanResult> =>
    invoke("local_models_scan_ssh_device", { request }),
  addSshDevice: (request: SshScanRequest): Promise<DeviceNode> =>
    invoke("local_models_add_ssh_device", { request }),
  removeSshDevice: (deviceId: string): Promise<void> =>
    invoke("local_models_remove_ssh_device", { deviceId }),
  startDeploy: (request: DeployRequest): Promise<DeployStartResponse> =>
    invoke("local_models_start_deploy", { request }),
  cancelDeploy: (jobId: string): Promise<boolean> =>
    invoke("local_models_cancel_deploy", { jobId }),
  startService: (sourceId: string): Promise<void> =>
    invoke("local_models_start_service", { sourceId }),
  stopService: (sourceId: string): Promise<void> =>
    invoke("local_models_stop_service", { sourceId }),
  removeService: (request: RemoveServiceRequest): Promise<void> =>
    invoke("local_models_remove_service", { request }),
  setKeepAlive: (sourceId: string, keepAlive: boolean): Promise<void> =>
    invoke("local_models_set_keep_alive", { sourceId, keepAlive }),
  bindTools: (request: BindToolsRequest): Promise<BindToolsResult> =>
    invoke("local_models_bind_tools", { request }),
  testService: (sourceId: string): Promise<LocalServiceTestResult> =>
    invoke("local_models_test_service", { sourceId }),
};
