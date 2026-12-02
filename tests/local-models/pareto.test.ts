import { describe, expect, it } from "vitest";
import type { DiscoverModel } from "@/lib/api/localModels";
import {
  buildParetoGeometry,
  buildSmoothCurvePath,
  CLOUD_BASELINE,
  CLOUD_BASELINES,
  extractParetoFrontier,
  getVisibleCloudBaselines,
} from "@/lib/localModels/pareto";

function makeModel(
  modelId: string,
  estDecodeTokS: number,
  codingScore: number,
  options: {
    fitStatus?: DiscoverModel["fitStatus"];
    isSweetSpot?: boolean;
    isInstalled?: boolean;
  } = {},
): DiscoverModel {
  return {
    modelId,
    displayName: modelId,
    family: "qwen",
    license: "Apache-2.0",
    totalParamsB: 7,
    activeParamsB: 7,
    codingScore,
    benchmarkName: "LiveCodeBench",
    nativeMaxTokens: 131072,
    supports1mContext: false,
    toolCall: true,
    reasoning: false,
    tags: [],
    fitStatus: options.fitStatus ?? "fit",
    recommendedEngine: "ollama",
    recommendedRecipeId: "ollama-q4",
    safeAutoContextTokens: 65536,
    estDecodeTokS,
    estVramGbAt64k: 6.2,
    isPareto: false,
    isSweetSpot: options.isSweetSpot ?? false,
    isFeatured: true,
    hasVerifiedBenchmark: true,
    isInstalled: options.isInstalled ?? false,
    installedSourceId: null,
    installOptions: [],
  };
}

describe("Pareto frontier geometry", () => {
  it("keeps strictly non-dominated models sorted by ascending speed", () => {
    const models = [
      makeModel("slow-strong", 28, 86),
      makeModel("balanced", 64, 80, { isSweetSpot: true }),
      makeModel("fast-light", 110, 68),
      makeModel("dominated-inner", 55, 76),
      makeModel("too-large-ignored", 200, 99, { fitStatus: "noFit" }),
    ];

    const frontier = extractParetoFrontier(models);
    expect(frontier.map((p) => p.modelId)).toEqual([
      "slow-strong",
      "balanced",
      "fast-light",
    ]);
    expect(frontier.find((p) => p.modelId === "balanced")?.isSweetSpot).toBe(
      true,
    );
    for (let i = 1; i < frontier.length; i++) {
      expect(frontier[i].speedTokS).toBeGreaterThanOrEqual(
        frontier[i - 1].speedTokS,
      );
      expect(frontier[i].codingScore).toBeLessThanOrEqual(
        frontier[i - 1].codingScore,
      );
    }
  });

  it("expands Y bounds to include the Claude Sonnet 4.5 cloud baseline", () => {
    const models = [
      makeModel("gemma-3-12b", 16.8, 68.6),
      makeModel("qwen3-8b", 25.8, 64.2, { isSweetSpot: true }),
      makeModel("qwen3-4b", 34, 54),
      makeModel("qwen25-coder-7b", 22.6, 61.5, { isInstalled: true }),
    ];

    const geometry = buildParetoGeometry(models);
    const highestCloudScore = Math.max(
      ...CLOUD_BASELINES.map((anchor) => anchor.codingScore),
    );
    expect(geometry.yMax).toBeGreaterThanOrEqual(Math.ceil(highestCloudScore));
    expect(geometry.yMax).toBeGreaterThanOrEqual(
      Math.ceil(CLOUD_BASELINE.codingScore),
    );
    expect(geometry.xTicks).toEqual([10, 15, 20, 25, 30, 35, 40]);
    expect(geometry.yTicks).toEqual([50, 60, 70, 80, 90, 100]);
    expect(
      CLOUD_BASELINES.some((anchor) => anchor.vendor === "anthropic"),
    ).toBe(true);
    expect(CLOUD_BASELINES.some((anchor) => anchor.vendor === "openai")).toBe(
      true,
    );
    const filtered = getVisibleCloudBaselines(70, 90);
    expect(filtered.map((anchor) => anchor.id)).toEqual([
      "gpt-5",
      "claude-sonnet-4-5",
      "claude-haiku-4-5",
    ]);
    expect(
      geometry.points.find((p) => p.modelId === "qwen3-8b")?.isSweetSpot,
    ).toBe(true);
    expect(
      geometry.points.find((p) => p.modelId === "qwen25-coder-7b")?.isPareto,
    ).toBe(false);
  });

  it("handles empty and single-point datasets cleanly", () => {
    const empty = buildParetoGeometry([]);
    expect(empty.points).toHaveLength(0);
    expect(empty.frontier).toHaveLength(0);
    expect(buildSmoothCurvePath([])).toBe("");

    const single = buildParetoGeometry([makeModel("solo", 42, 75)]);
    expect(single.frontier).toHaveLength(1);
    expect(buildSmoothCurvePath([{ x: 10, y: 20 }])).toBe("M 10 20");
  });

  it("builds valid SVG cubic spline path for 3+ frontier points", () => {
    const path = buildSmoothCurvePath([
      { x: 50, y: 20 },
      { x: 150, y: 60 },
      { x: 260, y: 120 },
    ]);
    expect(path.startsWith("M 50.00 20.00")).toBe(true);
    expect(path).toContain(" C ");
  });
});
