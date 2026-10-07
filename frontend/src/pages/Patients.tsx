import { useEffect, useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router";

import { api, ApiError, type Patient } from "../api";
import { Button, Field, Notice, PageTitle } from "../components/ui";
import { formatDate } from "../format";

export default function Patients() {
  const [patients, setPatients] = useState<Patient[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [code, setCode] = useState("");
  const [lmp, setLmp] = useState("");
  const [saving, setSaving] = useState(false);
  const navigate = useNavigate();

  useEffect(() => {
    api.listPatients().then(setPatients).catch((e: ApiError) => setError(e.message));
  }, []);

  async function create(e: FormEvent) {
    e.preventDefault();
    setSaving(true);
    setError(null);
    try {
      const p = await api.createPatient({ code: code.trim(), lmp_date: lmp || null });
      navigate(`/patientes/${p.id}`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Création impossible.");
      setSaving(false);
    }
  }

  return (
    <>
      <PageTitle title="Patientes" />

      <form onSubmit={create} className="mb-10 grid gap-4 border-b border-line pb-8 sm:grid-cols-[1fr_1fr_auto] sm:items-end">
        <Field label="Code patiente" placeholder="P-0001" required maxLength={64} value={code}
          onChange={(e) => setCode(e.target.value)} hint="Pseudonyme uniquement : jamais de nom ni de CIN." />
        <Field label="Date des dernières règles" type="date" value={lmp} onChange={(e) => setLmp(e.target.value)}
          hint="Sert de référence pour l'âge gestationnel." />
        <Button type="submit" disabled={saving || !code.trim()} className="sm:mb-5">
          Ajouter la patiente
        </Button>
      </form>

      {error && <Notice tone="error">{error}</Notice>}

      {patients && patients.length === 0 && (
        <Notice>Aucune patiente pour l'instant. Ajoutez la première avec son code ci-dessus.</Notice>
      )}

      {patients && patients.length > 0 && (
        <div className="overflow-x-auto">
          <table className="w-full min-w-[32rem] text-left text-sm">
            <thead className="text-muted">
              <tr className="border-b border-line">
                <th className="py-2 pr-4 font-semibold">Code</th>
                <th className="py-2 pr-4 font-semibold">Dernières règles</th>
                <th className="py-2 pr-4 font-semibold">Terme aujourd'hui</th>
                <th className="py-2 font-semibold">Examens</th>
              </tr>
            </thead>
            <tbody className="tabular">
              {patients.map((p) => (
                <tr key={p.id} className="border-b border-line hover:bg-surface">
                  <td className="py-3 pr-4">
                    <Link to={`/patientes/${p.id}`} className="font-semibold text-teal underline-offset-2 hover:underline">
                      {p.code}
                    </Link>
                  </td>
                  <td className="py-3 pr-4">{formatDate(p.lmp_date)}</td>
                  <td className="py-3 pr-4">{p.ga_today_label ?? "—"}</td>
                  <td className="py-3">{p.exam_count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
