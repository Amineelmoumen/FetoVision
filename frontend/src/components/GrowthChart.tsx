// Courbe de croissance : poids fœtal estimé de la patiente sur les percentiles de Hadlock (1991).
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { Growth } from "../api";
import { formatDate, gaLabel, grams, percentile } from "../format";

const TEAL = "#0f6e6a";
const INK = "#1b2a2f";

type PointRow = { ga_weeks: number; efw_g: number; efw_percentile: number | null; exam_date: string };

export default function GrowthChart({ growth }: { growth: Growth }) {
  const reference = growth.reference.map((r) => ({ ...r, band: [r.p10, r.p90] as [number, number] }));
  const points: PointRow[] = growth.points
    .filter((p) => p.ga_weeks != null && p.efw_g != null)
    .map((p) => ({
      ga_weeks: p.ga_weeks as number,
      efw_g: p.efw_g as number,
      efw_percentile: p.efw_percentile,
      exam_date: p.exam_date,
    }));

  return (
    <figure>
      <div className="h-80 w-full">
        <ResponsiveContainer>
          <ComposedChart margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
            <CartesianGrid stroke="#e3e9e7" vertical={false} />
            <XAxis type="number" dataKey="ga_weeks" domain={[14, 42]} ticks={[14, 18, 22, 26, 30, 34, 38, 42]}
              tick={{ fill: "#5b6b70", fontSize: 12 }} tickFormatter={(v) => `${v} SA`} />
            <YAxis tick={{ fill: "#5b6b70", fontSize: 12 }} width={56}
              tickFormatter={(v) => (v >= 1000 ? `${(v / 1000).toLocaleString("fr-FR")} kg` : `${v} g`)} />
            <Area data={reference} dataKey="band" stroke="none" fill={TEAL} fillOpacity={0.12}
              isAnimationActive={false} name="p10 à p90" />
            <Line data={reference} dataKey="p50" stroke={TEAL} strokeWidth={1.5} dot={false}
              isAnimationActive={false} name="Médiane" />
            <Line data={reference} dataKey="p3" stroke={TEAL} strokeDasharray="4 4" strokeWidth={1} dot={false}
              isAnimationActive={false} name="p3" />
            <Line data={reference} dataKey="p97" stroke={TEAL} strokeDasharray="4 4" strokeWidth={1} dot={false}
              isAnimationActive={false} name="p97" />
            <Scatter data={points} dataKey="efw_g" fill={INK} line={{ stroke: INK, strokeWidth: 1.5 }}
              isAnimationActive={false} name="Patiente" />
            <Tooltip content={<PointTooltip />} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <figcaption className="mt-2 text-xs text-muted">
        Poids fœtal estimé (Hadlock) sur les percentiles de référence de Hadlock 1991 : bande p10 à p90,
        trait plein pour la médiane, tirets pour p3 et p97.
        {points.length === 0 && " Ajoutez un examen avec PA et LF pour placer un premier point."}
      </figcaption>
    </figure>
  );
}

type TooltipProps = { active?: boolean; payload?: { payload: Partial<PointRow> }[] };

function PointTooltip({ active, payload }: TooltipProps) {
  const row = payload?.find((p) => p.payload.exam_date)?.payload;
  if (!active || !row) return null;
  return (
    <div className="tabular rounded-md border border-line bg-surface px-3 py-2 text-xs shadow-sm">
      <p className="font-semibold">Examen du {formatDate(row.exam_date)}</p>
      <p>{gaLabel(row.ga_weeks)}</p>
      <p>
        {grams(row.efw_g)} ({percentile(row.efw_percentile)})
      </p>
    </div>
  );
}
