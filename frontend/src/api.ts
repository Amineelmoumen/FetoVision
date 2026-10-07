// Client de l'API FastAPI (relayée sur /api par Vite en développement, par nginx avec Docker).

export type MeasureKind = "hc" | "bpd" | "ofd" | "ac" | "fl";

export type Health = {
  status: string;
  version: string;
  database: string;
  database_backend: string;
  models: string[];
  auth_enabled: boolean;
  disclaimer: string;
};

export type Patient = {
  id: number;
  code: string;
  lmp_date: string | null;
  birth_year: number | null;
  notes: string;
  created_at: string;
  ga_today_weeks: number | null;
  ga_today_label: string | null;
  exam_count: number;
};

export type Measurement = {
  id: number;
  kind: MeasureKind;
  value_mm: number;
  source: "manuel" | "ia";
  model_version: string | null;
};

export type Assessment = {
  ga_reference_weeks: number | null;
  ga_reference_label: string;
  ga_biometry_weeks: number | null;
  ga_biometry_label: string;
  efw_g: number | null;
  efw_formula: string | null;
  efw_percentile: number | null;
  growth: { code: string; label: string; alert: boolean };
};

export type Exam = {
  id: number;
  patient_id: number;
  exam_date: string;
  notes: string;
  measurements: Measurement[];
  assessment: Assessment;
};

export type GrowthPoint = {
  exam_id: number;
  exam_date: string;
  ga_weeks: number | null;
  efw_g: number | null;
  efw_percentile: number | null;
};

export type ReferenceRow = { ga_weeks: number; p3: number; p10: number; p50: number; p90: number; p97: number };

export type Growth = { patient_id: number; points: GrowthPoint[]; reference: ReferenceRow[] };

export type HeadBiometry = {
  unit: "mm" | "px";
  hc: number;
  bpd: number;
  ofd: number;
  ga_weeks?: number;
  ga_label?: string;
  model_version?: string | null;
};

export type Analysis = {
  models_available: string[];
  pixel_size_mm: number | null;
  image_size: { height: number; width: number };
  plane: {
    label: string;
    label_fr: string;
    confidence: number;
    probabilities: Record<string, number>;
  } | null;
  head: HeadBiometry | null;
  overlay_png_base64: string | null;
  warnings: string[];
};

export type NewExam = {
  exam_date: string;
  notes?: string;
  measurements: { kind: MeasureKind; value_mm: number; source?: "manuel" | "ia"; model_version?: string | null }[];
};

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

const TOKEN_KEY = "fetovision.token";

export const session = {
  token: (): string | null => localStorage.getItem(TOKEN_KEY),
  save: (token: string) => localStorage.setItem(TOKEN_KEY, token),
  clear: () => localStorage.removeItem(TOKEN_KEY),
};

async function call(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  const token = session.token();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (typeof init.body === "string" && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  let res: Response;
  try {
    res = await fetch(`/api${path}`, { ...init, headers });
  } catch {
    throw new ApiError(0, "API injoignable. Lancez le backend (start_backend.bat) puis réessayez.");
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* réponse non JSON */
    }
    if (res.status === 401) session.clear();
    throw new ApiError(res.status, detail);
  }
  return res;
}

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await call(path, init);
  return (res.status === 204 ? undefined : await res.json()) as T;
}

export const api = {
  health: () => json<Health>("/health"),

  listPatients: () => json<Patient[]>("/patients"),
  createPatient: (body: { code: string; lmp_date: string | null }) =>
    json<Patient>("/patients", { method: "POST", body: JSON.stringify(body) }),
  getPatient: (id: number) => json<Patient>(`/patients/${id}`),
  deletePatient: (id: number) => json<void>(`/patients/${id}`, { method: "DELETE" }),

  listExams: (pid: number) => json<Exam[]>(`/patients/${pid}/exams`),
  createExam: (pid: number, body: NewExam) =>
    json<Exam>(`/patients/${pid}/exams`, { method: "POST", body: JSON.stringify(body) }),
  deleteExam: (pid: number, eid: number) => json<void>(`/patients/${pid}/exams/${eid}`, { method: "DELETE" }),
  growth: (pid: number) => json<Growth>(`/patients/${pid}/growth`),

  async openReport(pid: number, eid: number) {
    const res = await call(`/patients/${pid}/exams/${eid}/report.pdf`);
    const url = URL.createObjectURL(await res.blob());
    window.open(url, "_blank", "noopener");
    setTimeout(() => URL.revokeObjectURL(url), 60_000);
  },

  analyze: (file: File, pixelSizeMm: number | null, forceHead: boolean) => {
    const form = new FormData();
    form.append("file", file);
    if (pixelSizeMm) form.append("pixel_size_mm", String(pixelSizeMm));
    form.append("force_head", String(forceHead));
    return json<Analysis>("/analyze", { method: "POST", body: form });
  },
  reloadModels: () => json<Record<string, unknown>>("/models/reload", { method: "POST" }),

  async login(email: string, password: string) {
    const body = new URLSearchParams({ username: email, password });
    const res = await json<{ access_token: string }>("/auth/token", { method: "POST", body });
    session.save(res.access_token);
  },
  register: (email: string, password: string, fullName: string) =>
    json("/auth/register", {
      method: "POST",
      body: JSON.stringify({ email, password, full_name: fullName }),
    }),
};
