import { useCallback, useEffect, useState, type FormEvent } from "react";
import { useNavigate, useParams } from "react-router";

import { api, ApiError, type Exam, type Growth, type MeasureKind, type Patient } from "../api";
import GrowthChart from "../components/GrowthChart";
import { Button, Field, Notice, PageTitle } from "../components/ui";
import { formatDate, gaLabel, grams, MEASURE_LABELS, MEASURE_NAMES, mm, percentile, todayIso } from "../format";

const FORM_KINDS: MeasureKind[] = ["hc", "bpd", "ac", "fl"];

export default function PatientDetail() {
  const id = Number(useParams().id);
  const navigate = useNavigate();
  const [patient, setPatient] = useState<Patient | null>(null);
  const [exams, setExams] = useState<Exam[]>([]);
  const [growth, setGrowth] = useState<Growth | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const [p, e, g] = await Promise.all([api.getPatient(id), api.listExams(id), api.growth(id)]);
      setPatient(p);
      setExams(e);
      setGrowth(g);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Chargement impossible.");
    }
  }, [id]);

  useEffect(() => {
    load();
  }, [load]);

  async function remove() {
    if (!patient || !window.confirm(`Supprimer ${patient.code} et tous ses examens ?`)) return;
    await api.deletePatient(id);
    navigate("/");
  }

  if (error) return <Notice tone="error">{error}</Notice>;
  if (!patient) return <p className="text-muted">Chargement…</p>;

  return (
    <>
      <PageTitle title={patient.code}>
        <Button variant="danger" onClick={remove}>Supprimer la patiente</Button>
      </PageTitle>

      <dl className="tabular mb-10 grid grid-cols-2 gap-x-8 gap-y-3 text-sm sm:grid-cols-3">
        <div>
          <dt className="text-muted">Dernières règles</dt>
          <dd className="text-lg font-semibold">{formatDate(patient.lmp_date)}</dd>
        </div>
        <div>
          <dt className="text-muted">Terme aujourd'hui</dt>
          <dd className="text-lg font-semibold">{patient.ga_today_label ?? "—"}</dd>
        </div>
        <div>
          <dt className="text-muted">Examens</dt>
          <dd className="text-lg font-semibold">{exams.length}</dd>
        </div>
      </dl>

      <section className="mb-12" aria-labelledby="croissance">
        <h2 id="croissance" className="mb-4 text-xl font-bold">Croissance</h2>
        {growth && <GrowthChart growth={growth} />}
      </section>

      <section className="mb-12" aria-labelledby="examens">
        <h2 id="examens" className="mb-4 text-xl font-bold">Examens</h2>
        {exams.length === 0 ? (
          <Notice>Aucun examen. Saisissez les mesures ci-dessous ou importez-les depuis l'analyse d'une échographie.</Notice>
        ) : (
          <ExamTable exams={exams} patientId={id} onChanged={load} />
        )}
      </section>

      <NewExamForm patientId={id} onCreated={load} />
    </>
  );
}

function ExamTable({ exams, patientId, onChanged }: { exams: Exam[]; patientId: number; onChanged: () => void }) {
  const value = (exam: Exam, kind: MeasureKind) => {
    const m = exam.measurements.find((x) => x.kind === kind);
    return m ? `${mm(m.value_mm)}${m.source === "ia" ? " (IA)" : ""}` : "—";
  };
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[56rem] text-left text-sm">
        <thead className="text-muted">
          <tr className="border-b border-line">
            <th className="py-2 pr-3 font-semibold">Date</th>
            <th className="py-2 pr-3 font-semibold">Terme</th>
            {FORM_KINDS.map((k) => (
              <th key={k} className="py-2 pr-3 font-semibold" title={MEASURE_NAMES[k]}>{MEASURE_LABELS[k]}</th>
            ))}
            <th className="py-2 pr-3 font-semibold" title="Poids fœtal estimé">EPF</th>
            <th className="py-2 pr-3 font-semibold">Interprétation</th>
            <th className="py-2 font-semibold"><span className="sr-only">Actions</span></th>
          </tr>
        </thead>
        <tbody className="tabular">
          {exams.map((e) => (
            <tr key={e.id} className="border-b border-line align-top">
              <td className="py-3 pr-3">{formatDate(e.exam_date)}</td>
              <td className="py-3 pr-3">{e.assessment.ga_reference_label !== "—" ? e.assessment.ga_reference_label : gaLabel(e.assessment.ga_biometry_weeks)}</td>
              {FORM_KINDS.map((k) => (
                <td key={k} className="py-3 pr-3">{value(e, k)}</td>
              ))}
              <td className="py-3 pr-3">
                {grams(e.assessment.efw_g)}
                <span className="block text-xs text-muted">{percentile(e.assessment.efw_percentile)}</span>
              </td>
              <td className={`py-3 pr-3 ${e.assessment.growth.alert ? "font-semibold text-alert" : "text-ok"}`}>
                {e.assessment.growth.label}
              </td>
              <td className="py-3 whitespace-nowrap">
                <button className="mr-3 text-teal underline-offset-2 hover:underline"
                  onClick={() => api.openReport(patientId, e.id)}>Compte rendu PDF</button>
                <button className="text-muted hover:text-alert" onClick={async () => {
                  if (window.confirm("Supprimer cet examen ?")) {
                    await api.deleteExam(patientId, e.id);
                    onChanged();
                  }
                }}>Supprimer</button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function NewExamForm({ patientId, onCreated }: { patientId: number; onCreated: () => void }) {
  const [date, setDate] = useState(todayIso());
  const [values, setValues] = useState<Record<string, string>>({});
  const [notes, setNotes] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setSaving(true);
    setError(null);
    try {
      const measurements = FORM_KINDS.filter((k) => values[k])
        .map((k) => ({ kind: k, value_mm: Number(values[k].replace(",", ".")) }));
      await api.createExam(patientId, { exam_date: date, notes, measurements });
      setValues({});
      setNotes("");
      onCreated();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Enregistrement impossible.");
    } finally {
      setSaving(false);
    }
  }

  return (
    <section aria-labelledby="nouvel-examen" className="rounded-lg border border-line bg-surface p-5 sm:p-6">
      <h2 id="nouvel-examen" className="mb-1 text-xl font-bold">Nouvel examen</h2>
      <p className="mb-5 text-sm text-muted">
        Mesures en millimètres. Le PA et la LF sont nécessaires pour estimer le poids fœtal.
      </p>
      <form onSubmit={submit} className="grid gap-4 sm:grid-cols-3 lg:grid-cols-6">
        <Field label="Date de l'examen" type="date" required value={date} onChange={(e) => setDate(e.target.value)} />
        {FORM_KINDS.map((k) => (
          <Field key={k} label={`${MEASURE_LABELS[k]} (mm)`} title={MEASURE_NAMES[k]} inputMode="decimal"
            placeholder="—" value={values[k] ?? ""} pattern="[0-9]+([.,][0-9]+)?"
            onChange={(e) => setValues((v) => ({ ...v, [k]: e.target.value }))} />
        ))}
        <div className="flex items-end">
          <Button type="submit" disabled={saving} className="w-full">Enregistrer l'examen</Button>
        </div>
        <label className="flex flex-col gap-1 text-sm sm:col-span-3 lg:col-span-6">
          <span className="font-semibold">Notes</span>
          <textarea value={notes} onChange={(e) => setNotes(e.target.value)} rows={2}
            className="rounded-md border border-line bg-surface px-3 py-2 text-base focus:border-teal" />
        </label>
      </form>
      {error && <div className="mt-4"><Notice tone="error">{error}</Notice></div>}
    </section>
  );
}
