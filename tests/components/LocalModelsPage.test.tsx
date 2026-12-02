import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { BindToolsDialog } from "@/components/local-models/BindToolsDialog";
import { DeployProgressSheet } from "@/components/local-models/DeployProgressSheet";
import { DevicePicker } from "@/components/local-models/DevicePicker";
import { DiscoverModelsList } from "@/components/local-models/DiscoverModelsList";
import { InstallRecipeSheet } from "@/components/local-models/InstallRecipeSheet";
import { LocalModelsPage } from "@/components/local-models/LocalModelsPage";
import { MoreModelsSheet } from "@/components/local-models/MoreModelsSheet";
import { MyModelsList } from "@/components/local-models/MyModelsList";
import { ParetoChart } from "@/components/local-models/ParetoChart";
import { RemoveModelDialog } from "@/components/local-models/RemoveModelDialog";
import { ServiceDetailSheet } from "@/components/local-models/ServiceDetailSheet";
import deLocale from "@/i18n/locales/de.json";
import enLocale from "@/i18n/locales/en.json";
import jaLocale from "@/i18n/locales/ja.json";
import koLocale from "@/i18n/locales/ko.json";
import ruLocale from "@/i18n/locales/ru.json";
import trLocale from "@/i18n/locales/tr.json";
import zhTwLocale from "@/i18n/locales/zh-TW.json";
import zhLocale from "@/i18n/locales/zh.json";
import {
  localModelsApi,
  type DeployProgressEvent,
  type DiscoverModel,
  type LocalModelsOverview,
  type LocalService,
} from "@/lib/api/localModels";
import {
  resetDeployStore,
  useLocalModelsDeployEvents,
} from "@/lib/localModels/deployStore";
import { CLOUD_BASELINE } from "@/lib/localModels/pareto";
import { toast } from "sonner";
import { emitTauriEvent } from "../msw/tauriMocks";

vi.mock("sonner", () => ({
  toast: {
    success: vi.fn(),
    error: vi.fn(),
    warning: vi.fn(),
  },
}));

function makeInstallOption(
  recipeId: string,
  engine: DiscoverModel["recommendedEngine"],
  quant: string,
  weightGb: number,
  estDecodeTokS: number,
  fitStatus: DiscoverModel["fitStatus"] = "fit",
) {
  return {
    recipeId,
    engine,
    quant,
    weightGb,
    artifactRepo: `mlx-community/${recipeId}`,
    artifactSource: "huggingface",
    filePattern: null,
    engineInstalled: true,
    recommended: true,
    fitStatus,
    safeContextTokens: 65536,
    estDecodeTokS,
    estVramGbAt64k: weightGb,
    kvDtype: "q8",
  };
}

const MOCK_OVERVIEW: LocalModelsOverview = {
  activeDeviceId: "local",
  devices: [
    {
      deviceId: "local",
      displayName: "本机 M3 Pro",
      kind: "local",
      vendor: "apple",
      osFamily: "macos",
      matchedSkuId: "apple-m3-pro-18g",
      sshTarget: null,
      reachable: true,
      errorMessage: null,
      memoryPoolGb: 14.3,
      totalMemoryGb: 18,
      memoryBandwidthGbps: 150,
      gpus: [],
      engines: [
        { engine: "ollama", installed: true, running: true, version: "0.6.4" },
        { engine: "mlx", installed: true, running: true, version: "0.24.0" },
      ],
    },
  ],
  services: [
    {
      sourceId: "ccs-local:ollama-local-qwen2-5-coder-7b",
      deviceId: "local",
      displayName: "qwen2.5-coder:7b",
      servedName: "qwen2.5-coder:7b",
      modelId: "qwen25-coder-7b",
      engine: "ollama",
      engineVersion: "0.6.4",
      status: "running",
      endpointUrl: "http://127.0.0.1:11434",
      effectiveContext: 4096,
      needsContextUpgrade: true,
      measuredTokS: 22.6,
      weightGb: 4.6,
      managed: false,
      keepAlive: true,
      removable: true,
      supportsAnthropic: true,
      boundTools: [],
    },
  ],
  discoverModels: [
    {
      modelId: "gemma-3-12b",
      displayName: "Gemma-3-12B",
      family: "gemma3",
      license: "Gemma",
      totalParamsB: 12,
      activeParamsB: 12,
      codingScore: 68.6,
      benchmarkName: "LiveCodeBench",
      nativeMaxTokens: 131072,
      supports1mContext: false,
      toolCall: true,
      reasoning: false,
      tags: [],
      fitStatus: "fit",
      recommendedEngine: "mlx",
      recommendedRecipeId: "mlx-4bit",
      safeAutoContextTokens: 65536,
      estDecodeTokS: 16.8,
      estVramGbAt64k: 7.2,
      isPareto: true,
      isSweetSpot: false,
      isFeatured: true,
      hasVerifiedBenchmark: true,
      isInstalled: false,
      installedSourceId: null,
      installOptions: [
        makeInstallOption("mlx-4bit", "mlx", "4-bit", 7.2, 16.8),
      ],
    },
    {
      modelId: "qwen3-8b",
      displayName: "Qwen3-8B",
      family: "qwen3",
      license: "Apache-2.0",
      totalParamsB: 8,
      activeParamsB: 8,
      codingScore: 64.2,
      benchmarkName: "LiveCodeBench",
      nativeMaxTokens: 131072,
      supports1mContext: false,
      toolCall: true,
      reasoning: true,
      tags: [],
      fitStatus: "fit",
      recommendedEngine: "mlx",
      recommendedRecipeId: "mlx-4bit",
      safeAutoContextTokens: 65536,
      estDecodeTokS: 25.8,
      estVramGbAt64k: 5.0,
      isPareto: true,
      isSweetSpot: true,
      isFeatured: true,
      hasVerifiedBenchmark: true,
      isInstalled: false,
      installedSourceId: null,
      installOptions: [
        makeInstallOption("mlx-4bit", "mlx", "4-bit", 5.0, 25.8),
      ],
    },
    {
      modelId: "qwen3-4b",
      displayName: "Qwen3-4B",
      family: "qwen3",
      license: "Apache-2.0",
      totalParamsB: 4,
      activeParamsB: 4,
      codingScore: 54.0,
      benchmarkName: "LiveCodeBench",
      nativeMaxTokens: 131072,
      supports1mContext: false,
      toolCall: true,
      reasoning: true,
      tags: [],
      fitStatus: "fit",
      recommendedEngine: "mlx",
      recommendedRecipeId: "mlx-4bit",
      safeAutoContextTokens: 65536,
      estDecodeTokS: 34.0,
      estVramGbAt64k: 2.6,
      isPareto: true,
      isSweetSpot: false,
      isFeatured: true,
      hasVerifiedBenchmark: true,
      isInstalled: false,
      installedSourceId: null,
      installOptions: [
        makeInstallOption("mlx-4bit", "mlx", "4-bit", 2.6, 34.0),
      ],
    },
    {
      modelId: "qwen25-coder-7b",
      displayName: "Qwen2.5-Coder-7B",
      family: "qwen2.5",
      license: "Apache-2.0",
      totalParamsB: 7,
      activeParamsB: 7,
      codingScore: 61.5,
      benchmarkName: "LiveCodeBench",
      nativeMaxTokens: 131072,
      supports1mContext: false,
      toolCall: true,
      reasoning: false,
      tags: [],
      fitStatus: "fit",
      recommendedEngine: "ollama",
      recommendedRecipeId: "ollama-q4",
      safeAutoContextTokens: 65536,
      estDecodeTokS: 22.6,
      estVramGbAt64k: 4.6,
      isPareto: false,
      isSweetSpot: false,
      isFeatured: true,
      hasVerifiedBenchmark: true,
      isInstalled: true,
      installedSourceId: "ccs-local:ollama-local-qwen2-5-coder-7b",
      installOptions: [
        makeInstallOption("ollama-q4", "ollama", "Q4_K_M", 4.6, 22.6),
      ],
    },
    {
      modelId: "qwen3-72b",
      displayName: "Qwen3-72B",
      family: "qwen3",
      license: "Apache-2.0",
      totalParamsB: 72,
      activeParamsB: 72,
      codingScore: 81.0,
      benchmarkName: "LiveCodeBench",
      nativeMaxTokens: 131072,
      supports1mContext: false,
      toolCall: true,
      reasoning: true,
      tags: [],
      fitStatus: "noFit",
      recommendedEngine: "mlx",
      recommendedRecipeId: "mlx-4bit",
      safeAutoContextTokens: 32768,
      estDecodeTokS: 4.0,
      estVramGbAt64k: 44.0,
      isPareto: false,
      isSweetSpot: false,
      isFeatured: false,
      hasVerifiedBenchmark: true,
      isInstalled: false,
      installedSourceId: null,
      installOptions: [
        makeInstallOption("mlx-4bit", "mlx", "4-bit", 44.0, 4.0, "noFit"),
      ],
    },
  ],
};

function renderPage() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <LocalModelsPage onNavigateToApp={vi.fn()} />
    </QueryClientProvider>,
  );
}

describe("LocalModelsPage", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    resetDeployStore();
    vi.spyOn(localModelsApi, "getOverview").mockResolvedValue(MOCK_OVERVIEW);
  });

  it("renders cloud baseline, single sweet-spot solid CTA, tab switching, and zero manual context knobs", async () => {
    renderPage();

    expect(await screen.findByText("本机 M3 Pro")).toBeInTheDocument();

    const discoverTab = screen.getByRole("tab", {
      name: "localModels.tabs.discover",
    });
    const modelsTab = screen.getByRole("tab", {
      name: /localModels\.tabs\.myModels/,
    });
    expect(discoverTab).toHaveAttribute("aria-selected", "true");
    expect(modelsTab).toHaveAttribute("aria-selected", "false");
    expect(modelsTab.textContent).toContain("1");

    const baseline = screen.getByTestId("cloud-baseline");
    expect(baseline).toHaveTextContent(CLOUD_BASELINE.label);
    expect(baseline).toHaveTextContent("GPT-5");
    expect(baseline).toHaveTextContent("Claude Haiku 4.5");
    expect(baseline).toHaveTextContent("GPT-4o mini");

    const fitsSection = screen.getByRole("region", {
      name: "localModels.discover.fitsTitle",
    });
    expect(within(fitsSection).queryByText("Qwen3-72B")).toBeNull();

    const discoverButtons = within(fitsSection)
      .getAllByRole("button")
      .filter((btn) => btn.dataset.testid !== "more-models-btn");
    const solidButtons = discoverButtons.filter((btn) =>
      btn.className.includes("bg-action"),
    );
    expect(solidButtons).toHaveLength(1);
    expect(solidButtons[0]).toHaveAttribute(
      "data-testid",
      "install-model-qwen3-8b",
    );

    expect(screen.queryByRole("combobox", { name: /context/i })).toBeNull();
    expect(document.body.textContent).not.toMatch(/\b64k\b|\b128k\b|\b1M\b/i);

    fireEvent.click(modelsTab);
    expect(modelsTab).toHaveAttribute("aria-selected", "true");
    expect(await screen.findByText("qwen2.5-coder:7b")).toBeInTheDocument();
    expect(screen.queryByTestId("cloud-baseline")).toBeNull();

    fireEvent.click(discoverTab);
    expect(discoverTab).toHaveAttribute("aria-selected", "true");
    expect(await screen.findByTestId("cloud-baseline")).toBeInTheDocument();
  });

  it("highlights bidirectionally on hover and starts deploy when clicking a Pareto point", async () => {
    const startDeploySpy = vi
      .spyOn(localModelsApi, "startDeploy")
      .mockResolvedValue({
        jobId: "deploy-123",
        sourceId: "ccs-local:mlx-local-qwen3-8b",
      });

    renderPage();

    const sweetRow = await screen.findByTestId("discover-row-qwen3-8b");
    const sweetPoint = screen.getByTestId("pareto-point-qwen3-8b");
    const otherPoint = screen.getByTestId("pareto-point-gemma-3-12b");
    const otherRow = screen.getByTestId("discover-row-gemma-3-12b");

    fireEvent.mouseEnter(sweetRow);
    expect(sweetPoint).toHaveAttribute("data-hovered", "true");
    expect(otherPoint).toHaveAttribute("data-dimmed", "true");
    fireEvent.mouseLeave(sweetRow);
    expect(sweetPoint).toHaveAttribute("data-hovered", "false");
    expect(otherPoint).toHaveAttribute("data-dimmed", "false");

    fireEvent.mouseEnter(otherPoint);
    expect(otherRow).toHaveAttribute("data-hovered", "true");
    expect(otherRow.className).toContain("bg-subtle");

    fireEvent.click(sweetPoint);
    const deployBtn = await screen.findByTestId("confirm-deploy-btn");
    fireEvent.click(deployBtn);

    await waitFor(() => {
      expect(startDeploySpy).toHaveBeenCalledWith(
        expect.objectContaining({
          deviceId: "local",
          modelId: "qwen3-8b",
          recipeId: "mlx-4bit",
          bindTools: ["claude"],
        }),
      );
    });
  });

  it("switches to My Models tab, opens BindToolsDialog, and confirms tool binding", async () => {
    const bindSpy = vi.spyOn(localModelsApi, "bindTools").mockResolvedValue({
      sourceId: "ccs-local:ollama-local-qwen2-5-coder-7b",
      upgradedContext: true,
      effectiveSourceId: "ccs-local:ollama-local-qwen2-5-coder-7b-64k",
      boundTools: [
        {
          appType: "claude",
          providerId: "local-ollama",
          isCurrent: true,
        },
      ],
      warnings: [],
    });

    renderPage();

    const modelsTab = await screen.findByRole("tab", {
      name: /localModels\.tabs\.myModels/,
    });
    fireEvent.click(modelsTab);

    const bindBtn = await screen.findByTestId(
      "bind-service-ccs-local:ollama-local-qwen2-5-coder-7b",
    );
    fireEvent.click(bindBtn);

    const claudeCb = await screen.findByTestId("bind-tool-checkbox-claude");
    const geminiCb = await screen.findByTestId("bind-tool-checkbox-gemini");
    expect(geminiCb).toBeDisabled();
    fireEvent.click(claudeCb);

    const confirmBtn = await screen.findByTestId("confirm-bind-tools-btn");
    fireEvent.click(confirmBtn);

    await waitFor(() => {
      expect(bindSpy).toHaveBeenCalledWith({
        sourceId: "ccs-local:ollama-local-qwen2-5-coder-7b",
        targetApps: ["claude"],
      });
    });
  });

  it("renders installingEngine stage in DeployProgressSheet", () => {
    render(
      <DeployProgressSheet
        open
        onOpenChange={vi.fn()}
        progress={{
          jobId: "job-1",
          modelId: "qwen3-8b",
          recipeId: "ollama-q4",
          engine: "ollama",
          sourceId: "ccs-local:ollama-local-qwen3-8b",
          stage: "installingEngine",
          progressPct: 18,
          message: null,
          error: null,
        }}
        onCancelDeploy={vi.fn()}
        onBindAfterReady={vi.fn()}
      />,
    );

    const stageLabels = screen.getAllByText(
      "localModels.deploy.stageInstallingEngine",
    );
    expect(stageLabels.length).toBeGreaterThanOrEqual(2);
    expect(
      screen.getByText("localModels.deploy.stagePreparing"),
    ).toBeInTheDocument();
    expect(screen.getByText("18%")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "localModels.deploy.cancel" }),
    ).toBeEnabled();
  });

  it("shows auto-install engine hint without blocking deploy on local recipes, and shows SSH container hint on remote devices", () => {
    const onConfirmDeploy = vi.fn();
    const model: DiscoverModel = {
      ...MOCK_OVERVIEW.discoverModels[1],
      recommendedEngine: "llama_cpp",
      recommendedRecipeId: "llamacpp-q4km",
      installOptions: [
        {
          ...makeInstallOption(
            "llamacpp-q4km",
            "llama_cpp",
            "Q4_K_M",
            4.7,
            32.0,
          ),
          engineInstalled: false,
        },
        {
          ...makeInstallOption("ollama-q4", "ollama", "Q4_K_M", 5.0, 25.8),
          engineInstalled: false,
          recommended: false,
        },
        {
          ...makeInstallOption("lmstudio-q4", "lm_studio", "Q4_K_M", 5.0, 22.0),
          engineInstalled: false,
          recommended: false,
        },
      ],
    };

    const { rerender } = render(
      <InstallRecipeSheet
        open
        onOpenChange={vi.fn()}
        model={model}
        deviceId="local"
        deviceKind="local"
        isSubmitting={false}
        onConfirmDeploy={onConfirmDeploy}
      />,
    );

    expect(
      screen.getByTestId("auto-install-hint-llamacpp-q4km"),
    ).toHaveTextContent("localModels.install.autoInstallEngine");
    expect(screen.queryByTestId("auto-install-hint-ollama-q4")).toBeNull();
    expect(screen.queryByTestId("auto-install-hint-lmstudio-q4")).toBeNull();
    expect(screen.queryByTestId("ssh-remote-deploy-note")).toBeNull();

    const deployBtn = screen.getByTestId("confirm-deploy-btn");
    expect(deployBtn).toBeEnabled();
    fireEvent.click(deployBtn);

    expect(onConfirmDeploy).toHaveBeenCalledWith({
      deviceId: "local",
      modelId: "qwen3-8b",
      recipeId: "llamacpp-q4km",
      bindTools: ["claude"],
      keepAlive: true,
    });

    const remoteModel: DiscoverModel = {
      ...MOCK_OVERVIEW.discoverModels[1],
      recommendedEngine: "sglang",
      recommendedRecipeId: "sglang-fp8",
      installOptions: [
        {
          ...makeInstallOption("sglang-fp8", "sglang", "FP8", 8.5, 92.0),
          engineInstalled: false,
        },
      ],
    };

    rerender(
      <InstallRecipeSheet
        open
        onOpenChange={vi.fn()}
        model={remoteModel}
        deviceId="ssh-lab-1"
        deviceKind="ssh"
        isSubmitting={false}
        onConfirmDeploy={onConfirmDeploy}
      />,
    );

    expect(screen.queryByTestId("auto-install-hint-sglang-fp8")).toBeNull();
    expect(screen.getByTestId("ssh-remote-deploy-note")).toHaveTextContent(
      "localModels.install.sshContainerHint",
    );
  });

  it("renders SSH badge in MyModelsList and remote sshTarget/GPU indices inside ServiceDetailSheet advanced details", () => {
    const localService: LocalService = {
      ...MOCK_OVERVIEW.services[0],
      isRemote: false,
      sshTarget: null,
      gpuIndices: null,
    };
    const remoteService: LocalService = {
      ...MOCK_OVERVIEW.services[0],
      sourceId: "ccs-local:sglang-ssh-1-qwen3-32b",
      deviceId: "ssh-1",
      displayName: "Qwen3-32B",
      servedName: "Qwen/Qwen3-32B",
      engine: "sglang",
      endpointUrl: "http://127.0.0.1:18432/v1",
      isRemote: true,
      sshTarget: "alice@gpu-box",
      gpuIndices: [0, 1],
    };

    render(
      <>
        <MyModelsList
          services={[localService, remoteService]}
          onBindTools={vi.fn()}
          onStartService={vi.fn()}
          onOpenDetail={vi.fn()}
          onNavigateToApp={vi.fn()}
        />
        <ServiceDetailSheet
          open
          onOpenChange={vi.fn()}
          service={remoteService}
          gpus={[
            {
              index: 0,
              name: "NVIDIA RTX 4090",
              totalVramGb: 24,
              freeVramGb: 18,
              inUseByExternal: true,
            },
            {
              index: 1,
              name: "NVIDIA RTX 4090",
              totalVramGb: 24,
              freeVramGb: 23,
              inUseByExternal: false,
            },
          ]}
          onBindTools={vi.fn()}
          onToggleKeepAlive={vi.fn()}
          onStartService={vi.fn()}
          onStopService={vi.fn()}
          onRequestRemove={vi.fn()}
        />
      </>,
    );

    expect(
      screen.getByTestId(`remote-badge-${remoteService.sourceId}`),
    ).toHaveTextContent("localModels.ssh.badge");
    expect(
      screen.queryByTestId(`remote-badge-${localService.sourceId}`),
    ).toBeNull();

    expect(screen.queryByText("alice@gpu-box")).toBeNull();
    expect(screen.queryByText("GPU 0, 1")).toBeNull();

    fireEvent.click(
      screen.getByRole("button", { name: "localModels.detail.advanced" }),
    );

    expect(
      screen.getByText("localModels.detail.sshTarget"),
    ).toBeInTheDocument();
    expect(screen.getByText("alice@gpu-box")).toBeInTheDocument();
    expect(
      screen.getByText("localModels.detail.gpuIndices"),
    ).toBeInTheDocument();
    expect(screen.getByText("GPU 0, 1")).toBeInTheDocument();
    expect(
      screen.getByText("localModels.detail.externalGpuInUse"),
    ).toBeInTheDocument();
    expect(screen.getByText("GPU 0")).toBeInTheDocument();
  });

  it("hydrates activeDeploys banner, disables invalid install options, shows deploy retry/bound chips, supports local llama.cpp weight removal, and shows Reconnect tunnel", async () => {
    vi.spyOn(localModelsApi, "getOverview").mockResolvedValue({
      ...MOCK_OVERVIEW,
      activeDeploys: [
        {
          jobId: "bg-job-1",
          modelId: "qwen3-8b",
          recipeId: "llamacpp-q4km",
          engine: "llama_cpp",
          sourceId: "ccs-local:llama_cpp-local-qwen3-8b",
          stage: "downloading",
          progressPct: 48,
          message: "2.3 / 4.8 GB",
          error: null,
        },
      ],
    });

    renderPage();
    const banner = await screen.findByTestId("active-deploy-banner");
    expect(banner).toHaveTextContent("Qwen3-8B");
    expect(banner).toHaveTextContent("48%");

    const noFitModel: DiscoverModel = {
      ...MOCK_OVERVIEW.discoverModels[1],
      recommendedRecipeId: "ollama-q4",
      installOptions: [
        {
          ...makeInstallOption(
            "ollama-q4",
            "ollama",
            "Q4_K_M",
            5.0,
            25.8,
            "noFit",
          ),
          engineInstalled: false,
        },
      ],
    };

    const { rerender } = render(
      <InstallRecipeSheet
        open
        onOpenChange={vi.fn()}
        model={noFitModel}
        deviceId="local"
        deviceKind="local"
        isSubmitting={false}
        onConfirmDeploy={vi.fn()}
      />,
    );
    expect(screen.getByTestId("confirm-deploy-btn")).toBeDisabled();
    expect(
      screen.getByText("localModels.install.noFitDisabledHint"),
    ).toBeInTheDocument();

    const manualModel: DiscoverModel = {
      ...MOCK_OVERVIEW.discoverModels[1],
      recommendedRecipeId: "ollama-q4",
      installOptions: [
        {
          ...makeInstallOption(
            "ollama-q4",
            "ollama",
            "Q4_K_M",
            5.0,
            25.8,
            "fit",
          ),
          engineInstalled: false,
        },
      ],
    };
    rerender(
      <InstallRecipeSheet
        open
        onOpenChange={vi.fn()}
        model={manualModel}
        deviceId="local"
        deviceKind="local"
        isSubmitting={false}
        onConfirmDeploy={vi.fn()}
      />,
    );
    expect(screen.getByTestId("confirm-deploy-btn")).toBeDisabled();
    expect(
      screen.getByText("localModels.install.requiresManualEngineHint"),
    ).toBeInTheDocument();

    const onRetryDeploy = vi.fn();
    const onTestService = vi.fn().mockResolvedValue({
      ok: true,
      latencyMs: 31,
      replyPreview: "hello",
    });

    const deployView = render(
      <DeployProgressSheet
        open
        onOpenChange={vi.fn()}
        progress={{
          jobId: "job-fail-1",
          modelId: "qwen3-8b",
          recipeId: "llamacpp-q4km",
          engine: "llama_cpp",
          sourceId: "ccs-local:llama_cpp-local-qwen3-8b",
          stage: "failed",
          progressPct: 42,
          message: null,
          error: "Disk full",
        }}
        onCancelDeploy={vi.fn()}
        onBindAfterReady={vi.fn()}
        onRetryDeploy={onRetryDeploy}
        onTestService={onTestService}
      />,
    );
    expect(screen.getByText("42%")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("retry-deploy-btn"));
    expect(onRetryDeploy).toHaveBeenCalledTimes(1);

    deployView.rerender(
      <DeployProgressSheet
        open
        onOpenChange={vi.fn()}
        progress={{
          jobId: "job-ready-1",
          modelId: "qwen3-8b",
          recipeId: "llamacpp-q4km",
          engine: "llama_cpp",
          sourceId: "ccs-local:llama_cpp-local-qwen3-8b",
          stage: "ready",
          progressPct: 100,
          message: null,
          error: null,
          boundTools: ["claude"],
        }}
        onCancelDeploy={vi.fn()}
        onBindAfterReady={vi.fn()}
        onViewMyModels={vi.fn()}
        onTestService={onTestService}
      />,
    );
    expect(
      screen.getByText("localModels.deploy.autoBoundLabel"),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("deploy-test-service-btn"));
    await waitFor(() => {
      expect(onTestService).toHaveBeenCalledWith(
        "ccs-local:llama_cpp-local-qwen3-8b",
      );
    });
    expect(await screen.findByText("hello")).toBeInTheDocument();

    const localLlamaService: LocalService = {
      ...MOCK_OVERVIEW.services[0],
      sourceId: "ccs-local:llamacpp-local-qwen3-8b",
      engine: "llama_cpp",
      managed: true,
      isRemote: false,
      status: "tunnelDisconnected",
      boundTools: [
        { appType: "claude", providerId: "local-claude", isCurrent: true },
      ],
    };
    render(
      <>
        <RemoveModelDialog
          open
          onOpenChange={vi.fn()}
          service={localLlamaService}
          isSubmitting={false}
          onConfirm={vi.fn()}
        />
        <BindToolsDialog
          open
          onOpenChange={vi.fn()}
          service={localLlamaService}
          isSubmitting={false}
          onConfirm={vi.fn()}
        />
        <MyModelsList
          services={[localLlamaService]}
          onBindTools={vi.fn()}
          onStartService={vi.fn()}
          onOpenDetail={vi.fn()}
          onNavigateToApp={vi.fn()}
        />
      </>,
    );
    expect(
      screen.getByText("localModels.remove.deleteWeights"),
    ).toBeInTheDocument();
    expect(screen.getByTestId("confirm-bind-tools-btn")).toBeDisabled();
    expect(
      screen.getByTestId(`start-service-${localLlamaService.sourceId}`),
    ).toHaveTextContent("localModels.actions.reconnectTunnel");
  });

  it("handles ParetoChart 0->N hooks transition, alert z-index, BindTools unsaved preservation, MoreModels empty state, and background deploy persistence", async () => {
    const paretoView = render(
      <ParetoChart
        models={[]}
        hoveredModelId={null}
        onHoverModel={vi.fn()}
        onSelectModel={vi.fn()}
      />,
    );
    expect(screen.getByText("localModels.discover.empty")).toBeInTheDocument();
    paretoView.rerender(
      <ParetoChart
        models={MOCK_OVERVIEW.discoverModels}
        hoveredModelId={null}
        onHoverModel={vi.fn()}
        onSelectModel={vi.fn()}
      />,
    );
    expect(paretoView.container.querySelector("svg")).toBeInTheDocument();
    paretoView.unmount();

    const baseService = {
      ...MOCK_OVERVIEW.services[0],
      managed: true,
      engine: "llama_cpp" as const,
      sourceId: "ccs-local:llamacpp-local-test",
    };
    const removeView = render(
      <RemoveModelDialog
        open
        onOpenChange={vi.fn()}
        service={baseService}
        isSubmitting={false}
        onConfirm={vi.fn()}
      />,
    );
    expect(screen.getByRole("dialog")).toHaveClass("z-[60]");
    removeView.unmount();

    const bindView = render(
      <BindToolsDialog
        open
        onOpenChange={vi.fn()}
        service={baseService}
        isSubmitting={false}
        onConfirm={vi.fn()}
      />,
    );
    const claudeBox = screen.getByTestId("bind-tool-checkbox-claude");
    expect(claudeBox).not.toBeChecked();
    fireEvent.click(claudeBox);
    expect(claudeBox).toBeChecked();
    bindView.rerender(
      <BindToolsDialog
        open
        onOpenChange={vi.fn()}
        service={{ ...baseService }}
        isSubmitting={false}
        onConfirm={vi.fn()}
      />,
    );
    expect(screen.getByTestId("bind-tool-checkbox-claude")).toBeChecked();
    bindView.unmount();

    const moreView = render(
      <MoreModelsSheet
        open
        onOpenChange={vi.fn()}
        models={MOCK_OVERVIEW.discoverModels}
        onSelectInstall={vi.fn()}
        onManageInstalled={vi.fn()}
      />,
    );
    const searchInput = screen.getByPlaceholderText(
      "localModels.more.searchPlaceholder",
    );
    fireEvent.change(searchInput, {
      target: { value: "non-existent-model-xyz" },
    });
    expect(
      screen.getByText("localModels.more.emptySearch"),
    ).toBeInTheDocument();
    moreView.rerender(
      <MoreModelsSheet
        open={false}
        onOpenChange={vi.fn()}
        models={MOCK_OVERVIEW.discoverModels}
        onSelectInstall={vi.fn()}
        onManageInstalled={vi.fn()}
      />,
    );
    moreView.rerender(
      <MoreModelsSheet
        open
        onOpenChange={vi.fn()}
        models={MOCK_OVERVIEW.discoverModels}
        onSelectInstall={vi.fn()}
        onManageInstalled={vi.fn()}
      />,
    );
    expect(
      screen.getByPlaceholderText("localModels.more.searchPlaceholder"),
    ).toHaveValue("");
    moreView.unmount();

    vi.spyOn(localModelsApi, "startDeploy").mockResolvedValue({
      jobId: "bg-job-1",
      sourceId: "ccs-local:llamacpp-local-qwen3-8b",
    });

    function AppDeployShell({ showPage }: { showPage: boolean }) {
      useLocalModelsDeployEvents();
      return showPage ? <LocalModelsPage onNavigateToApp={vi.fn()} /> : null;
    }

    const shellClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const shell = render(
      <QueryClientProvider client={shellClient}>
        <AppDeployShell showPage />
      </QueryClientProvider>,
    );
    fireEvent.click(await screen.findByTestId("install-model-qwen3-8b"));
    fireEvent.click(screen.getByTestId("confirm-deploy-btn"));
    await waitFor(() => {
      expect(screen.getByText("localModels.deploy.title")).toBeInTheDocument();
    });

    const closeBtn = screen.getByLabelText("common.close");
    fireEvent.click(closeBtn);
    expect(await screen.findByTestId("active-deploy-banner")).toHaveTextContent(
      "Qwen3-8B",
    );

    shell.rerender(
      <QueryClientProvider client={shellClient}>
        <AppDeployShell showPage={false} />
      </QueryClientProvider>,
    );

    const readyPayload: DeployProgressEvent = {
      jobId: "bg-job-1",
      modelId: "qwen3-8b",
      recipeId: "llamacpp-q4km",
      engine: "llama_cpp",
      sourceId: "ccs-local:llamacpp-local-qwen3-8b",
      stage: "ready",
      progressPct: 100,
      message: "Ready",
      error: null,
      boundTools: ["claude"],
    };
    emitTauriEvent("local-models://deploy-progress", readyPayload);

    await waitFor(() => {
      expect(vi.mocked(toast.success)).toHaveBeenCalledWith(
        "localModels.deploy.backgroundReadyToast",
      );
    });
    shell.unmount();
  });

  it("covers cancelled/failed/ready deploy UX, offline binding, bound stop confirmation, SSH removal & 8-locale parity", async () => {
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });

    // 1. DeployProgressSheet cancelled vs failed vs ready + bound pills
    const onNavigate = vi.fn();
    const sheetView = render(
      <DeployProgressSheet
        open
        onOpenChange={vi.fn()}
        progress={{
          jobId: "job-cancel",
          modelId: "qwen3-8b",
          recipeId: "llamacpp-q4km",
          engine: "llama_cpp",
          sourceId: "ccs-local:llamacpp-local-qwen3-8b",
          stage: "cancelled",
          progressPct: 45,
          message: "Cancelled",
          error: null,
          boundTools: [],
        }}
        modelDisplayName="Qwen3-8B"
        onCancelDeploy={vi.fn()}
        onBindAfterReady={vi.fn()}
        onNavigateToApp={onNavigate}
      />,
    );
    const cancelledNotice = screen.getByTestId("deploy-cancelled-notice");
    expect(cancelledNotice).toBeInTheDocument();
    expect(cancelledNotice.className).not.toContain("bg-danger");
    expect(screen.queryByTestId("deploy-error-guidance")).toBeNull();

    sheetView.rerender(
      <DeployProgressSheet
        open
        onOpenChange={vi.fn()}
        progress={{
          jobId: "job-fail",
          modelId: "qwen3-8b",
          recipeId: "llamacpp-q4km",
          engine: "llama_cpp",
          sourceId: "ccs-local:llamacpp-local-qwen3-8b",
          stage: "failed",
          progressPct: 30,
          message: "Failed",
          error: "Permission denied (publickey) connecting to host",
          boundTools: [],
        }}
        modelDisplayName="Qwen3-8B"
        onCancelDeploy={vi.fn()}
        onBindAfterReady={vi.fn()}
        onNavigateToApp={onNavigate}
      />,
    );
    const guidance = screen.getByTestId("deploy-error-guidance");
    expect(guidance).toHaveTextContent("localModels.errorGuide.sshTitle");
    expect(guidance).toHaveTextContent(
      "localModels.errorGuide.technicalDetails",
    );

    sheetView.rerender(
      <DeployProgressSheet
        open
        onOpenChange={vi.fn()}
        progress={{
          jobId: "job-ready-unbound",
          modelId: "qwen3-8b",
          recipeId: "llamacpp-q4km",
          engine: "llama_cpp",
          sourceId: "ccs-local:llamacpp-local-qwen3-8b",
          stage: "ready",
          progressPct: 100,
          message: "Ready",
          error: null,
          boundTools: [],
        }}
        modelDisplayName="Qwen3-8B"
        onCancelDeploy={vi.fn()}
        onBindAfterReady={vi.fn()}
        onNavigateToApp={onNavigate}
      />,
    );
    expect(screen.getByTestId("deploy-bind-tools-btn").className).toContain(
      "bg-action",
    );

    sheetView.rerender(
      <DeployProgressSheet
        open
        onOpenChange={vi.fn()}
        progress={{
          jobId: "job-ready-bound",
          modelId: "qwen3-8b",
          recipeId: "llamacpp-q4km",
          engine: "llama_cpp",
          sourceId: "ccs-local:llamacpp-local-qwen3-8b",
          stage: "ready",
          progressPct: 100,
          message: "Ready",
          error: null,
          boundTools: ["claude", "codex"],
        }}
        modelDisplayName="Qwen3-8B"
        onCancelDeploy={vi.fn()}
        onBindAfterReady={vi.fn()}
        onNavigateToApp={onNavigate}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Claude Code" }));
    expect(onNavigate).toHaveBeenCalledWith("claude");
    sheetView.unmount();

    // 2. Offline BindToolsDialog allows unbinding bound tool and blocks enabling new tools
    const stoppedBoundService: LocalService = {
      ...MOCK_OVERVIEW.services[0],
      status: "stopped",
      boundTools: [
        { appType: "claude", providerId: "local-1", isCurrent: true },
      ],
    };
    const bindView = render(
      <BindToolsDialog
        open
        onOpenChange={vi.fn()}
        service={stoppedBoundService}
        isSubmitting={false}
        onConfirm={vi.fn()}
      />,
    );
    expect(screen.getByTestId("bind-offline-notice")).toBeInTheDocument();
    expect(screen.getByTestId("bind-tool-checkbox-codex")).toBeDisabled();
    expect(screen.getByTestId("bind-tool-checkbox-claude")).not.toBeDisabled();
    bindView.unmount();

    // 3. DiscoverModelsList unreachable SSH & non-NVIDIA SSH empty states
    const unreachableDevice = {
      ...MOCK_OVERVIEW.devices[0],
      deviceId: "ssh-down",
      kind: "ssh" as const,
      vendor: "nvidia" as const,
      reachable: false,
      errorMessage: "ssh connection refused",
    };
    const discoverView = render(
      <DiscoverModelsList
        models={[]}
        activeDevice={unreachableDevice}
        hoveredModelId={null}
        onHoverModel={vi.fn()}
        onSelectInstall={vi.fn()}
        onManageInstalled={vi.fn()}
        onOpenMore={vi.fn()}
      />,
    );
    expect(
      screen.getByText("localModels.discover.emptyUnreachable"),
    ).toBeInTheDocument();
    discoverView.rerender(
      <DiscoverModelsList
        models={[]}
        activeDevice={{
          ...unreachableDevice,
          reachable: true,
          vendor: "cpu",
        }}
        hoveredModelId={null}
        onHoverModel={vi.fn()}
        onSelectInstall={vi.fn()}
        onManageInstalled={vi.fn()}
        onOpenMore={vi.fn()}
      />,
    );
    expect(
      screen.getByText("localModels.discover.emptySshNonNvidia"),
    ).toBeInTheDocument();
    discoverView.unmount();

    // 4. InstallRecipeSheet disables confirm-deploy-btn when SSH container engine is missing
    const sshModelMissingDocker: DiscoverModel = {
      ...MOCK_OVERVIEW.discoverModels[0],
      modelId: "qwen3-32b",
      displayName: "Qwen3-32B",
      recommendedEngine: "vllm",
      installOptions: [
        {
          ...makeInstallOption("vllm-4bit", "vllm", "AWQ-4bit", 18, 95),
          engineInstalled: false,
        },
      ],
    };
    const installView = render(
      <InstallRecipeSheet
        open
        onOpenChange={vi.fn()}
        model={sshModelMissingDocker}
        deviceId="ssh-1"
        deviceKind="ssh"
        isSubmitting={false}
        onConfirmDeploy={vi.fn()}
      />,
    );
    expect(screen.getByTestId("confirm-deploy-btn")).toBeDisabled();
    installView.unmount();

    // 5. DevicePicker closes menu on remove SSH + LocalModelsPage confirms bound stop & lists affected SSH services
    const onRemoveSsh = vi.fn();
    const pickerView = render(
      <DevicePicker
        devices={[
          MOCK_OVERVIEW.devices[0],
          {
            ...MOCK_OVERVIEW.devices[0],
            deviceId: "ssh-gpu-box",
            displayName: "Lab GPU",
            kind: "ssh",
            vendor: "nvidia",
            sshTarget: "alice@gpu-box",
          },
        ]}
        activeDeviceId="local"
        onSelectDevice={vi.fn()}
        onOpenAddSsh={vi.fn()}
        onRemoveSshDevice={onRemoveSsh}
      />,
    );
    const user = userEvent.setup();
    const pickerTrigger = screen.getByTestId("device-picker-trigger");
    await user.click(pickerTrigger);
    const removeBtn = await screen.findByLabelText("localModels.ssh.remove");
    await user.click(removeBtn);
    expect(onRemoveSsh).toHaveBeenCalledWith("ssh-gpu-box");
    await waitFor(() => {
      expect(screen.queryByLabelText("localModels.ssh.remove")).toBeNull();
    });
    pickerView.unmount();

    const stopMock = vi
      .spyOn(localModelsApi, "stopService")
      .mockResolvedValue(undefined);
    vi.spyOn(localModelsApi, "getOverview").mockResolvedValue({
      ...MOCK_OVERVIEW,
      devices: [
        MOCK_OVERVIEW.devices[0],
        {
          ...MOCK_OVERVIEW.devices[0],
          deviceId: "ssh-gpu-box",
          displayName: "Lab GPU",
          kind: "ssh",
          vendor: "nvidia",
          sshTarget: "alice@gpu-box",
        },
      ],
      services: [
        {
          ...MOCK_OVERVIEW.services[0],
          sourceId: "ccs-local:llamacpp-local-bound",
          displayName: "Qwen3-8B",
          engine: "llama_cpp",
          managed: true,
          boundTools: [
            { appType: "claude", providerId: "local-bound", isCurrent: true },
          ],
        },
        {
          ...MOCK_OVERVIEW.services[0],
          sourceId: "ccs-local:vllm-ssh-gpu-box-qwen",
          deviceId: "ssh-gpu-box",
          displayName: "Remote Qwen",
          engine: "vllm",
          managed: true,
          isRemote: true,
          sshTarget: "alice@gpu-box",
          boundTools: [],
        },
      ],
    });

    const pageView = render(
      <QueryClientProvider client={queryClient}>
        <LocalModelsPage onNavigateToApp={vi.fn()} />
      </QueryClientProvider>,
    );
    const modelsTab = await screen.findByRole("tab", {
      name: /localModels\.tabs\.myModels/,
    });
    fireEvent.click(modelsTab);
    fireEvent.click(
      await screen.findByTestId(
        "detail-service-ccs-local:llamacpp-local-bound",
      ),
    );
    fireEvent.click(
      await screen.findByRole("button", { name: "localModels.actions.stop" }),
    );
    const confirmStopBtn = await screen.findByTestId("confirm-stop-bound-btn");
    fireEvent.click(confirmStopBtn);
    await waitFor(() => {
      expect(stopMock).toHaveBeenCalledWith("ccs-local:llamacpp-local-bound");
      expect(vi.mocked(toast.success)).toHaveBeenCalledWith(
        "localModels.stop.disconnectedSuccess",
      );
    });

    // Close ServiceDetailSheet and switch back to Discover tab where DevicePicker lives
    await user.click(screen.getByLabelText("common.close"));
    await user.click(
      screen.getByRole("tab", { name: /localModels\.tabs\.discover/ }),
    );
    const pageTrigger = await screen.findByTestId("device-picker-trigger");
    await user.click(pageTrigger);
    await user.click(await screen.findByLabelText("localModels.ssh.remove"));
    expect(
      await screen.findByText("localModels.ssh.removeAffectedServices"),
    ).toBeInTheDocument();
    expect(
      screen.getByText("localModels.ssh.removeConfirmMessage"),
    ).toBeInTheDocument();
    pageView.unmount();

    // 6. Verify 8-locale JSON parity under localModels
    const flattenKeys = (obj: unknown, prefix = ""): string[] => {
      if (!obj || typeof obj !== "object" || Array.isArray(obj)) {
        return prefix ? [prefix] : [];
      }
      return Object.entries(obj).flatMap(([k, v]) =>
        flattenKeys(v, prefix ? `${prefix}.${k}` : k),
      );
    };
    const baseKeys = flattenKeys(enLocale.localModels).sort();
    for (const loc of [
      zhLocale,
      zhTwLocale,
      jaLocale,
      koLocale,
      deLocale,
      ruLocale,
      trLocale,
    ]) {
      expect(flattenKeys(loc.localModels).sort()).toEqual(baseKeys);
    }
    expect("windowsDllTitle" in koLocale.localModels.errorGuide).toBe(true);
    expect("technicalDetails" in koLocale.localModels.errorGuide).toBe(true);
  });
});
