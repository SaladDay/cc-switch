import { useMemo } from "react";
import { useTranslation } from "react-i18next";
import type { DiscoverModel } from "@/lib/api/localModels";
import {
  buildParetoGeometry,
  buildSmoothCurvePath,
  getVisibleCloudBaselines,
  type ParetoPoint,
} from "@/lib/localModels/pareto";

interface ParetoChartProps {
  models: DiscoverModel[];
  selectedModelId?: string | null;
  hoveredModelId: string | null;
  hideEmpty?: boolean;
  onHoverModel: (modelId: string | null) => void;
  onSelectModel: (model: DiscoverModel) => void;
}

const SVG_W = 860;
const SVG_H = 264;
const PAD = { top: 28, right: 28, bottom: 38, left: 48 };

export function ParetoLegend() {
  const { t } = useTranslation();

  return (
    <div className="flex flex-wrap items-center gap-4 text-caption text-fg-2">
      <span className="inline-flex items-center gap-1.5">
        <span
          aria-hidden="true"
          className="inline-block h-0.5 w-3.5 rounded-full"
          style={{ backgroundColor: "var(--action-bg)" }}
        />
        {t("localModels.pareto.frontierLegend")}
      </span>
      <span className="inline-flex items-center gap-1.5">
        <span
          aria-hidden="true"
          className="inline-block h-2 w-2 rounded-full bg-fg-3 opacity-70"
        />
        {t("localModels.pareto.candidateLegend")}
      </span>
      <span className="inline-flex items-center gap-1.5">
        <span
          aria-hidden="true"
          className="inline-block w-3.5 border-t border-dashed border-fg-3"
        />
        {t("localModels.pareto.baselineLegend")}
      </span>
    </div>
  );
}

export function ParetoChart({
  models,
  selectedModelId,
  hoveredModelId,
  hideEmpty = false,
  onHoverModel,
  onSelectModel,
}: ParetoChartProps) {
  const { t } = useTranslation();

  const geometry = useMemo(() => buildParetoGeometry(models), [models]);
  const modelMap = useMemo(
    () => new Map(models.map((m) => [m.modelId, m])),
    [models],
  );

  const placedLabels = useMemo(() => {
    const placements = new Map<
      string,
      { x: number; y: number; anchor: "start" | "middle" | "end" }
    >();
    if (geometry.points.length === 0) {
      return placements;
    }
    const innerW = SVG_W - PAD.left - PAD.right;
    const innerH = SVG_H - PAD.top - PAD.bottom;
    const toX = (speed: number) => {
      const span = Math.max(1, geometry.xMax - geometry.xMin);
      return PAD.left + ((speed - geometry.xMin) / span) * innerW;
    };
    const toY = (score: number) => {
      const span = Math.max(1, geometry.yMax - geometry.yMin);
      return PAD.top + (1 - (score - geometry.yMin) / span) * innerH;
    };

    const allDots = geometry.points.map((p) => ({
      id: p.modelId,
      cx: toX(p.speedTokS),
      cy: toY(p.codingScore),
    }));

    const rectsOverlap = (
      a: { x1: number; y1: number; x2: number; y2: number },
      b: { x1: number; y1: number; x2: number; y2: number },
    ) => !(a.x2 < b.x1 || a.x1 > b.x2 || a.y2 < b.y1 || a.y1 > b.y2);

    const occupied: Array<{ x1: number; y1: number; x2: number; y2: number }> =
      getVisibleCloudBaselines(geometry.yMin, geometry.yMax).map((anchor) => {
        const y = toY(anchor.codingScore);
        const estLabelW = Math.max(88, anchor.label.length * 6.3);
        return {
          x1: SVG_W - PAD.right - estLabelW - 14,
          y1: y - 8,
          x2: SVG_W - PAD.right,
          y2: y + 6,
        };
      });

    const ordered = [...geometry.points].sort(
      (a, b) =>
        Number(b.isPareto) - Number(a.isPareto) ||
        b.codingScore - a.codingScore,
    );

    const recText = t("localModels.recommended");
    const recExtraWidth = ` · ${recText}`.length * 7.2 + 8;

    for (const pt of ordered) {
      const cx = toX(pt.speedTokS);
      const cy = toY(pt.codingScore);
      const labelW = Math.max(
        48,
        pt.displayName.length * 7.2 + (pt.isSweetSpot ? recExtraWidth : 0),
      );
      const labelH = 14;
      const nearRight = cx > SVG_W - PAD.right - 120;

      const candidates: Array<{
        x: number;
        y: number;
        anchor: "start" | "middle" | "end";
      }> = pt.isPareto
        ? [
            {
              x: nearRight ? cx - 8 : cx + 8,
              y: cy - 10,
              anchor: nearRight ? "end" : "start",
            },
            { x: cx, y: cy - 13, anchor: "middle" },
            { x: cx + 10, y: cy + 4, anchor: "start" },
          ]
        : [
            { x: cx, y: cy - 10, anchor: "middle" },
            { x: cx, y: cy + 16, anchor: "middle" },
            { x: cx + 8, y: cy + 4, anchor: "start" },
            { x: cx - 8, y: cy + 4, anchor: "end" },
          ];

      const clampCand = (cand: {
        x: number;
        y: number;
        anchor: "start" | "middle" | "end";
      }) => {
        const minX =
          cand.anchor === "start"
            ? PAD.left
            : cand.anchor === "end"
              ? PAD.left + labelW
              : PAD.left + labelW / 2;
        const maxX =
          cand.anchor === "start"
            ? SVG_W - PAD.right - labelW
            : cand.anchor === "end"
              ? SVG_W - PAD.right
              : SVG_W - PAD.right - labelW / 2;
        const clampedX =
          minX <= maxX ? Math.max(minX, Math.min(maxX, cand.x)) : cand.x;
        const clampedY = Math.max(
          PAD.top + labelH,
          Math.min(SVG_H - PAD.bottom - 3, cand.y),
        );
        return { x: clampedX, y: clampedY, anchor: cand.anchor };
      };

      const boxOf = (cand: {
        x: number;
        y: number;
        anchor: "start" | "middle" | "end";
      }) => {
        const x1 =
          cand.anchor === "start"
            ? cand.x
            : cand.anchor === "end"
              ? cand.x - labelW
              : cand.x - labelW / 2;
        return {
          x1,
          y1: cand.y - labelH,
          x2: x1 + labelW,
          y2: cand.y + 3,
        };
      };

      let chosen = clampCand(candidates[0]);
      let chosenBox = boxOf(chosen);

      for (const cand of candidates) {
        const box = boxOf(cand);
        const outOfBounds =
          box.x1 < PAD.left ||
          box.x2 > SVG_W - PAD.right ||
          box.y1 < PAD.top ||
          box.y2 > SVG_H - PAD.bottom;
        const hitsDot = allDots.some(
          (d) =>
            d.id !== pt.modelId &&
            rectsOverlap(box, {
              x1: d.cx - 8,
              y1: d.cy - 8,
              x2: d.cx + 8,
              y2: d.cy + 8,
            }),
        );
        const hitsLabel = occupied.some((o) => rectsOverlap(box, o));
        if (!outOfBounds && !hitsDot && !hitsLabel) {
          chosen = cand;
          chosenBox = box;
          break;
        }
      }

      occupied.push(chosenBox);
      placements.set(pt.modelId, chosen);
    }
    return placements;
  }, [geometry, t]);

  if (geometry.points.length === 0) {
    if (hideEmpty) return null;
    return (
      <div className="px-4 py-10 text-center text-body text-fg-2">
        {t("localModels.discover.empty")}
      </div>
    );
  }

  const innerW = SVG_W - PAD.left - PAD.right;
  const innerH = SVG_H - PAD.top - PAD.bottom;

  const toX = (speed: number) => {
    const span = Math.max(1, geometry.xMax - geometry.xMin);
    return PAD.left + ((speed - geometry.xMin) / span) * innerW;
  };
  const toY = (score: number) => {
    const span = Math.max(1, geometry.yMax - geometry.yMin);
    return PAD.top + (1 - (score - geometry.yMin) / span) * innerH;
  };

  const frontierCoords = geometry.frontier.map((p) => ({
    x: toX(p.speedTokS),
    y: toY(p.codingScore),
    point: p,
  }));
  const curvePath = buildSmoothCurvePath(frontierCoords);

  const visibleBaselines = getVisibleCloudBaselines(
    geometry.yMin,
    geometry.yMax,
  );
  const baselineRightX = SVG_W - PAD.right;

  const candidatePoints: ParetoPoint[] = [];
  const frontierPoints: ParetoPoint[] = [];
  for (const point of geometry.points) {
    if (point.isPareto) {
      frontierPoints.push(point);
    } else {
      candidatePoints.push(point);
    }
  }

  const triggerSelect = (modelId: string) => {
    const m = modelMap.get(modelId);
    if (m) onSelectModel(m);
  };

  const renderPoint = (pt: ParetoPoint) => {
    const cx = toX(pt.speedTokS);
    const cy = toY(pt.codingScore);
    const isHovered = pt.modelId === hoveredModelId;
    const isSelected = pt.modelId === selectedModelId;
    const isActive = isHovered || isSelected;
    const isDimmed = hoveredModelId !== null && !isHovered;

    const placed = placedLabels.get(pt.modelId) ?? {
      x: cx,
      y: pt.isPareto ? cy - 10 : cy + 16,
      anchor: "middle" as const,
    };

    return (
      <g
        key={pt.modelId}
        role="button"
        tabIndex={0}
        aria-label={t("localModels.pareto.pointAriaLabel", {
          name: pt.displayName,
          score: pt.codingScore.toFixed(1),
          speed: Math.round(pt.speedTokS),
        })}
        data-testid={`pareto-point-${pt.modelId}`}
        data-hovered={isHovered ? "true" : "false"}
        data-dimmed={isDimmed ? "true" : "false"}
        className="cursor-pointer transition-opacity duration-150 focus:outline-none focus-visible:outline-2 focus-visible:outline-[var(--action-bg)]"
        style={{ opacity: isDimmed ? 0.3 : 1 }}
        onMouseEnter={() => onHoverModel(pt.modelId)}
        onMouseLeave={() => onHoverModel(null)}
        onFocus={() => onHoverModel(pt.modelId)}
        onBlur={() => onHoverModel(null)}
        onClick={() => triggerSelect(pt.modelId)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            triggerSelect(pt.modelId);
          }
        }}
      >
        <circle cx={cx} cy={cy} r={14} fill="transparent" />

        {pt.isPareto ? (
          <>
            {(pt.isSweetSpot || isActive) && (
              <circle
                cx={cx}
                cy={cy}
                r={isActive ? 11 : 9.5}
                fill="var(--action-bg)"
                fillOpacity={0.16}
                stroke="var(--action-bg)"
                strokeOpacity={0.45}
                strokeWidth={1.25}
              />
            )}
            <circle
              cx={cx}
              cy={cy}
              r={isActive ? 6 : 5}
              fill="var(--action-bg)"
              stroke="var(--action-fg)"
              strokeWidth={1.75}
            />
            <text
              x={placed.x}
              y={placed.y}
              textAnchor={placed.anchor}
              fontSize={11.5}
              fontWeight={600}
            >
              <tspan fill="var(--text-1)">{pt.displayName}</tspan>
              {pt.isSweetSpot && (
                <tspan fill="var(--action-text)" fontWeight={500}>
                  {" "}
                  · {t("localModels.recommended")}
                </tspan>
              )}
            </text>
          </>
        ) : (
          <>
            {isActive && (
              <circle
                cx={cx}
                cy={cy}
                r={7.5}
                fill="var(--text-3)"
                fillOpacity={0.18}
              />
            )}
            <circle
              cx={cx}
              cy={cy}
              r={isActive ? 4.5 : 3.5}
              fill="var(--text-3)"
              fillOpacity={isActive ? 0.95 : 0.65}
            />
            <text
              x={placed.x}
              y={placed.y}
              textAnchor={placed.anchor}
              fill={isActive ? "var(--text-1)" : "var(--text-3)"}
              fontSize={11}
              fontWeight={isActive ? 500 : 400}
            >
              {pt.displayName}
            </text>
          </>
        )}
      </g>
    );
  };

  return (
    <div className="px-4 pb-3 pt-4">
      <svg
        viewBox={`0 0 ${SVG_W} ${SVG_H}`}
        className="h-[244px] w-full overflow-visible"
        role="img"
        aria-label={t("localModels.pareto.ariaLabel")}
      >
        <text x={PAD.left} y={12} fill="var(--text-3)" fontSize={11}>
          {t("localModels.pareto.yAxis")}
        </text>

        {geometry.yTicks.map((tick) => {
          const y = toY(tick);
          return (
            <g key={`y-${tick}`}>
              <line
                x1={PAD.left}
                y1={y}
                x2={SVG_W - PAD.right}
                y2={y}
                stroke="var(--chart-grid)"
                strokeWidth={1}
              />
              <text
                x={PAD.left - 10}
                y={y + 4}
                textAnchor="end"
                fill="var(--text-3)"
                fontSize={11}
                className="tabular-nums"
              >
                {tick}
              </text>
            </g>
          );
        })}

        {geometry.xTicks.map((tick) => {
          const x = toX(tick);
          return (
            <text
              key={`x-${tick}`}
              x={x}
              y={SVG_H - 18}
              textAnchor="middle"
              fill="var(--text-3)"
              fontSize={11}
              className="tabular-nums"
            >
              {tick}
            </text>
          );
        })}

        <text
          x={SVG_W - PAD.right}
          y={SVG_H - 2}
          textAnchor="end"
          fill="var(--text-3)"
          fontSize={11}
        >
          {t("localModels.pareto.xAxis")}
        </text>

        <g data-testid="cloud-baseline">
          {visibleBaselines.map((anchor) => {
            const baselineY = toY(anchor.codingScore);
            const estLabelW = Math.max(88, anchor.label.length * 6.3);
            const baselineLineEndX = Math.max(
              PAD.left,
              baselineRightX - estLabelW - 18,
            );
            return (
              <g key={anchor.id} data-testid={`cloud-baseline-${anchor.id}`}>
                <line
                  x1={PAD.left}
                  y1={baselineY}
                  x2={baselineLineEndX}
                  y2={baselineY}
                  stroke="var(--text-3)"
                  strokeOpacity={0.35}
                  strokeDasharray="3 3"
                />
                <text
                  x={baselineRightX}
                  y={baselineY + 3.5}
                  textAnchor="end"
                  fill="var(--text-3)"
                  fontSize={10.5}
                >
                  {anchor.label}
                </text>
              </g>
            );
          })}
        </g>

        {curvePath && (
          <path
            d={curvePath}
            fill="none"
            stroke="var(--action-bg)"
            strokeWidth={2}
            strokeLinecap="round"
            className="transition-opacity duration-150"
            style={{ opacity: hoveredModelId !== null ? 0.55 : 1 }}
          />
        )}

        {candidatePoints.map(renderPoint)}
        {frontierPoints.map(renderPoint)}
      </svg>
    </div>
  );
}
