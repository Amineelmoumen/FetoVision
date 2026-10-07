// Formats français pour les dates, mesures et âges gestationnels.

const number1 = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 1, minimumFractionDigits: 1 });
const number0 = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 0 });

/** "2026-06-01" -> "01/06/2026" (sans décalage de fuseau horaire). */
export function formatDate(iso: string | null | undefined): string {
  if (!iso) return "—";
  const [y, m, d] = iso.slice(0, 10).split("-");
  return `${d}/${m}/${y}`;
}

export function todayIso(): string {
  const now = new Date();
  const local = new Date(now.getTime() - now.getTimezoneOffset() * 60_000);
  return local.toISOString().slice(0, 10);
}

export const mm = (v: number | null | undefined) => (v == null ? "—" : `${number1.format(v)} mm`);
export const grams = (v: number | null | undefined) => (v == null ? "—" : `${number0.format(v)} g`);
export const percentile = (v: number | null | undefined) => (v == null ? "—" : `p${Math.round(v)}`);

/** 22.43 -> "22 SA + 3 j" */
export function gaLabel(weeks: number | null | undefined): string {
  if (weeks == null) return "—";
  const days = Math.round(weeks * 7);
  return `${Math.floor(days / 7)} SA + ${days % 7} j`;
}

export const MEASURE_LABELS: Record<string, string> = {
  hc: "PC",
  bpd: "BIP",
  ofd: "DFO",
  ac: "PA",
  fl: "LF",
};

export const MEASURE_NAMES: Record<string, string> = {
  hc: "Périmètre céphalique",
  bpd: "Diamètre bipariétal",
  ofd: "Diamètre fronto-occipital",
  ac: "Périmètre abdominal",
  fl: "Longueur fémorale",
};
