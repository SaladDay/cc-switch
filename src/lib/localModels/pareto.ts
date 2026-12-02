import type { DiscoverModel } from "@/lib/api/localModels";

export type CloudBaselineVendor = "anthropic" | "openai";

export interface CloudBaselineAnchor {
  id: string;
  label: string;
  shortLabel: string;
  codingScore: number;
  speedTokS: number;
  vendor: CloudBaselineVendor;
}

export const CLOUD_BASELINES: readonly CloudBaselineAnchor[] = [
  {
    id: "gpt-5",
    label: "GPT-5 (78 tok/s)",
    shortLabel: "GPT-5",
    codingScore: 89.2,
    speedTokS: 78,
    vendor: "openai",
  },
  {
    id: "claude-sonnet-4-5",
    label: "Claude Sonnet 4.5 (64 tok/s)",
    shortLabel: "Sonnet 4.5",
    codingScore: 84.8,
    speedTokS: 64,
    vendor: "anthropic",
  },
  {
    id: "claude-haiku-4-5",
    label: "Claude Haiku 4.5 (112 tok/s)",
    shortLabel: "Haiku 4.5",
    codingScore: 73.5,
    speedTokS: 112,
    vendor: "anthropic",
  },
  {
    id: "gpt-4o-mini",
    label: "GPT-4o mini (96 tok/s)",
    shortLabel: "GPT-4o mini",
    codingScore: 63.0,
    speedTokS: 96,
    vendor: "openai",
  },
] as const;

export const CLOUD_BASELINE: CloudBaselineAnchor = CLOUD_BASELINES[1];

export function getVisibleCloudBaselines(
  yMin: number,
  yMax: number,
): CloudBaselineAnchor[] {
  return CLOUD_BASELINES.filter(
    (anchor) => anchor.codingScore >= yMin && anchor.codingScore <= yMax,
  );
}

export interface ParetoPoint {
  modelId: string;
  displayName: string;
  speedTokS: number;
  codingScore: number;
  fitStatus: DiscoverModel["fitStatus"];
  isPareto: boolean;
  isSweetSpot: boolean;
  isInstalled: boolean;
}

export interface ParetoChartGeometry {
  points: ParetoPoint[];
  frontier: ParetoPoint[];
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  xTicks: number[];
  yTicks: number[];
}

function isChartCandidate(model: DiscoverModel): boolean {
  return (
    model.fitStatus !== "noFit" &&
    Number.isFinite(model.estDecodeTokS) &&
    model.estDecodeTokS > 0 &&
    Number.isFinite(model.codingScore) &&
    model.codingScore > 0
  );
}

function toParetoPoint(model: DiscoverModel, isPareto: boolean): ParetoPoint {
  return {
    modelId: model.modelId,
    displayName: model.displayName,
    speedTokS: model.estDecodeTokS,
    codingScore: model.codingScore,
    fitStatus: model.fitStatus,
    isPareto,
    isSweetSpot: model.isSweetSpot,
    isInstalled: model.isInstalled,
  };
}

export function extractParetoFrontier(models: DiscoverModel[]): ParetoPoint[] {
  const candidates = models
    .filter(isChartCandidate)
    .map((m) => toParetoPoint(m, false));

  const frontier: ParetoPoint[] = [];
  for (let i = 0; i < candidates.length; i++) {
    const a = candidates[i];
    const dominated = candidates.some((b, j) => {
      if (i === j) return false;
      return (
        b.speedTokS >= a.speedTokS &&
        b.codingScore >= a.codingScore &&
        (b.speedTokS > a.speedTokS || b.codingScore > a.codingScore)
      );
    });
    if (!dominated) {
      frontier.push({ ...a, isPareto: true });
    }
  }

  return frontier.sort(
    (a, b) => a.speedTokS - b.speedTokS || b.codingScore - a.codingScore,
  );
}

function buildTicks(min: number, max: number, step: number): number[] {
  const ticks: number[] = [];
  for (let value = min; value <= max; value += step) {
    ticks.push(value);
  }
  return ticks;
}

function pickXStep(span: number): number {
  if (span <= 35) return 5;
  if (span <= 80) return 10;
  if (span <= 160) return 20;
  return 50;
}

export function buildParetoGeometry(
  models: DiscoverModel[],
): ParetoChartGeometry {
  const runnable = models.filter(isChartCandidate);
  const frontier = extractParetoFrontier(runnable);
  const frontierIds = new Set(frontier.map((p) => p.modelId));

  const points: ParetoPoint[] = runnable.map((m) =>
    toParetoPoint(m, frontierIds.has(m.modelId)),
  );

  if (points.length === 0) {
    return {
      points: [],
      frontier: [],
      xMin: 0,
      xMax: 100,
      yMin: 50,
      yMax: 90,
      xTicks: [0, 20, 40, 60, 80, 100],
      yTicks: [50, 60, 70, 80, 90],
    };
  }

  const speeds = points.map((p) => p.speedTokS);
  const scores = points.map((p) => p.codingScore);
  const rawXMin = Math.min(...speeds);
  const rawXMax = Math.max(...speeds);
  const rawYMin = Math.min(...scores);
  const rawYMax = Math.max(
    ...scores,
    ...CLOUD_BASELINES.map((anchor) => anchor.codingScore),
  );

  const rawXSpan = Math.max(10, rawXMax - rawXMin);
  const xStep = pickXStep(rawXSpan);
  const xPad = Math.max(xStep, rawXSpan * 0.16);
  const xMin = Math.max(0, Math.floor((rawXMin - xPad) / xStep) * xStep);
  const xMax = Math.ceil((rawXMax + xPad) / xStep) * xStep;

  const yStep = 10;
  const yMin = Math.max(0, Math.floor((rawYMin - 2) / yStep) * yStep);
  const yMax = Math.min(100, Math.ceil((rawYMax + 2) / yStep) * yStep);

  return {
    points,
    frontier,
    xMin,
    xMax,
    yMin,
    yMax,
    xTicks: buildTicks(xMin, xMax, xStep),
    yTicks: buildTicks(yMin, yMax, yStep),
  };
}

export function buildSmoothCurvePath(
  coords: Array<{ x: number; y: number }>,
): string {
  if (coords.length === 0) return "";
  if (coords.length === 1) return `M ${coords[0].x} ${coords[0].y}`;
  if (coords.length === 2) {
    return `M ${coords[0].x} ${coords[0].y} L ${coords[1].x} ${coords[1].y}`;
  }

  const d: string[] = [`M ${coords[0].x.toFixed(2)} ${coords[0].y.toFixed(2)}`];
  for (let i = 0; i < coords.length - 1; i++) {
    const p0 = coords[Math.max(0, i - 1)];
    const p1 = coords[i];
    const p2 = coords[i + 1];
    const p3 = coords[Math.min(coords.length - 1, i + 2)];

    const cp1x = p1.x + (p2.x - p0.x) / 6;
    const cp1y = p1.y + (p2.y - p0.y) / 6;
    const cp2x = p2.x - (p3.x - p1.x) / 6;
    const cp2y = p2.y - (p3.y - p1.y) / 6;

    d.push(
      `C ${cp1x.toFixed(2)} ${cp1y.toFixed(2)}, ${cp2x.toFixed(2)} ${cp2y.toFixed(2)}, ${p2.x.toFixed(2)} ${p2.y.toFixed(2)}`,
    );
  }
  return d.join(" ");
}
