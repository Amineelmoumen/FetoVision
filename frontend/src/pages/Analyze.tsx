import { useEffect, useState, type FormEvent } from "react";
import { Link } from "react-router";

import { api, ApiError, type Analysis, type Patient } from "../api";
import { Button, Field, Notice, PageTitle } from "../components/ui";
import { mm, todayIso } from "../format";

const PLANE_FR: Record<string, string> = {
  "Fetal abdomen": "Abdomen fœtal",
  "Fetal brain": "Cerveau fœtal",
  "Fetal femur": "Fémur fœtal",
  "Fetal thorax": "Thorax fœtal",
  "Maternal cervix": "Col maternel",
  Other: "Autre",
};

export default function Analyze({ onModelsChanged }: { onModelsChanged: () => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [pixelSize, setPixelSize] = useState("");
  const [forceHead, setForceHead] = useState(false);
  const [result, setResult] = useState<Analysis | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!file || file.name.toLowerCase().endsWith(".dcm")) {
      setPreview(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!file) return;
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const px = pixelSize ? Number(pixelSize.replace(",", ".")) : null;
      setResult(await api.analyze(file, px, forceHead));
    } catch (err) {
      setError(err instanceof ApiError ? err : new ApiError(0, "Analyse impossible."));
    } finally {
      setBusy(false);
    }
  }

  async function reload() {
    await api.reloadModels();
    onModelsChanged();
    setError(null);
  }

  const image = result?.overlay_png_base64 ? `data:image/png;base64,${result.overlay_png_base64}` : preview;

  return (
    <>
      <PageTitle title="Analyser une échographie" />

      <div className="grid gap-8 lg:grid-cols-[20rem_1fr]">
        <form onSubmit={submit} className="space-y-5">
          <label className="flex flex-col gap-1 text-sm">
            <span className="font-semibold">Image</span>
            <input type="file" accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff,.dcm" required
              onChange={(e) => {
                setFile(e.target.files?.[0] ?? null);
                setResult(null);
              }}
              className="text-sm file:mr-3 file:rounded-md file:border file:border-line file:bg-surface file:px-3 file:py-2 file:font-semibold file:text-ink" />
            <span className="text-xs text-muted">PNG, JPG, BMP, TIFF ou DICOM (la taille de pixel est alors lue automatiquement).</span>
          </label>
          <Field label="Taille d'un pixel (mm)" inputMode="decimal" placeholder="ex. 0,12" value={pixelSize}
            onChange={(e) => setPixelSize(e.target.value)}
            hint="Sans elle, les mesures restent en pixels. HC18 fournit cette valeur pour chaque image." />
          <label className="flex items-start gap-2 text-sm">
            <input type="checkbox" checked={forceHead} onChange={(e) => setForceHead(e.target.checked)}
              className="mt-1 accent-teal" />
            <span>Mesurer la tête même si le plan détecté n'est pas cérébral</span>
          </label>
          <Button type="submit" disabled={!file || busy} className="w-full">
            {busy ? "Analyse en cours…" : "Analyser l'image"}
          </Button>
        </form>

        <div className="space-y-4">
          <Monitor image={image} result={result} />
          {error?.status === 503 && (
            <Notice>
              {error.message}{" "}
              <button className="font-semibold text-teal underline underline-offset-2" onClick={reload}>
                Recharger les modèles
              </button>
            </Notice>
          )}
          {error && error.status !== 503 && <Notice tone="error">{error.message}</Notice>}
          {result?.warnings.map((w) => <Notice key={w}>{w}</Notice>)}
          {result?.plane && <Probabilities probabilities={result.plane.probabilities} />}
          {result?.head?.unit === "mm" && <SaveToExam result={result} />}
        </div>
      </div>
    </>
  );
}

/** Le moniteur d'échographie : image annotée et repères de mesure façon calipers. */
function Monitor({ image, result }: { image: string | null; result: Analysis | null }) {
  const head = result?.head;
  const unit = head?.unit === "mm" ? "mm" : "px";
  const fmt = (v: number) => (unit === "mm" ? mm(v) : `${Math.round(v)} px`);
  return (
    <div className="relative grid aspect-[4/3] w-full place-items-center overflow-hidden rounded-lg border border-monitor-line bg-monitor">
      {image ? (
        <img src={image} alt="Échographie analysée" className="max-h-full max-w-full object-contain" />
      ) : (
        <p className="max-w-xs px-6 text-center text-sm text-[#8fa9ad]">
          Choisissez une image d'échographie : le plan détecté, le contour de la tête et les mesures s'afficheront ici.
        </p>
      )}
      {result?.plane && (
        <div className="tabular absolute top-3 left-3 rounded bg-monitor/80 px-3 py-2 text-sm text-caliper">
          <p className="font-semibold">{PLANE_FR[result.plane.label] ?? result.plane.label}</p>
          <p className="text-xs opacity-80">confiance {Math.round(result.plane.confidence * 100)} %</p>
        </div>
      )}
      {head && (
        <dl className="tabular absolute bottom-3 left-3 grid grid-cols-[auto_auto] gap-x-4 rounded bg-monitor/80 px-3 py-2 text-sm text-caliper">
          <dt>PC</dt><dd className="text-right font-semibold">{fmt(head.hc)}</dd>
          <dt>BIP</dt><dd className="text-right font-semibold">{fmt(head.bpd)}</dd>
          <dt>DFO</dt><dd className="text-right font-semibold">{fmt(head.ofd)}</dd>
          {head.ga_label && (<><dt>AG (PC)</dt><dd className="text-right font-semibold">{head.ga_label}</dd></>)}
        </dl>
      )}
    </div>
  );
}

function Probabilities({ probabilities }: { probabilities: Record<string, number> }) {
  const rows = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);
  return (
    <section aria-label="Probabilités par plan" className="space-y-1.5 text-sm">
      {rows.map(([label, p]) => (
        <div key={label} className="grid grid-cols-[9rem_1fr_3rem] items-center gap-3">
          <span>{PLANE_FR[label] ?? label}</span>
          <span className="h-2 rounded-full bg-line">
            <span className="block h-2 rounded-full bg-teal" style={{ width: `${Math.max(2, p * 100)}%` }} />
          </span>
          <span className="tabular text-right text-muted">{Math.round(p * 100)} %</span>
        </div>
      ))}
    </section>
  );
}

/** Ajoute les mesures de l'IA (PC, BIP, DFO) comme nouvel examen d'une patiente. */
function SaveToExam({ result }: { result: Analysis }) {
  const [patients, setPatients] = useState<Patient[]>([]);
  const [patientId, setPatientId] = useState("");
  const [date, setDate] = useState(todayIso());
  const [saved, setSaved] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.listPatients().then(setPatients).catch(() => setPatients([]));
  }, []);

  async function save(e: FormEvent) {
    e.preventDefault();
    const head = result.head!;
    try {
      await api.createExam(Number(patientId), {
        exam_date: date,
        notes: "Mesures céphaliques proposées par FetoVision (IA), à valider.",
        measurements: (["hc", "bpd", "ofd"] as const).map((kind) => ({
          kind, value_mm: Math.round(head[kind] * 10) / 10, source: "ia", model_version: head.model_version ?? null,
        })),
      });
      setSaved(Number(patientId));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Enregistrement impossible.");
    }
  }

  if (saved) {
    return <Notice>Mesures ajoutées. <Link className="font-semibold text-teal underline" to={`/patientes/${saved}`}>Voir le suivi de la patiente</Link></Notice>;
  }
  return (
    <form onSubmit={save} className="flex flex-wrap items-end gap-3 border-t border-line pt-4">
      <label className="flex flex-col gap-1 text-sm">
        <span className="font-semibold">Patiente</span>
        <select required value={patientId} onChange={(e) => setPatientId(e.target.value)}
          className="rounded-md border border-line bg-surface px-3 py-2 text-base">
          <option value="">Choisir…</option>
          {patients.map((p) => <option key={p.id} value={p.id}>{p.code}</option>)}
        </select>
      </label>
      <Field label="Date de l'examen" type="date" required value={date} onChange={(e) => setDate(e.target.value)} />
      <Button type="submit" variant="quiet" disabled={!patientId}>Ajouter à son suivi</Button>
      {error && <Notice tone="error">{error}</Notice>}
    </form>
  );
}
