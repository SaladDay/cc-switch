import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { LocalModelsPage } from "@/components/local-models/LocalModelsPage";
import {
  localModelsApi,
  type DiscoverModel,
  type LocalModelsOverview,
} from "@/lib/api/localModels";
import { CLOUD_BASELINE } from "@/lib/localModels/pareto";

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
      installOptions: [makeInstallOption("mlx-4bit", "mlx", "4-bit", 7.2, 16.8)],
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
      installOptions: [makeInstallOption("mlx-4bit", "mlx", "4-bit", 5.0, 25.8)],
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
      installOptions: [makeInstallOption("mlx-4bit", "mlx", "4-bit", 2.6, 34.0)],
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
});
