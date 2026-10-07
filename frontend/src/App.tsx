import { useCallback, useEffect, useState } from "react";
import { NavLink, Route, Routes } from "react-router";

import { api, session, type Health } from "./api";
import Analyze from "./pages/Analyze";
import Login from "./pages/Login";
import PatientDetail from "./pages/PatientDetail";
import Patients from "./pages/Patients";

const MODEL_NAMES: Record<string, string> = { planes: "plans", head: "tête" };

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);
  const [loggedIn, setLoggedIn] = useState(Boolean(session.token()));

  const refreshHealth = useCallback(() => {
    api
      .health()
      .then((h) => {
        setHealth(h);
        setOffline(false);
      })
      .catch(() => setOffline(true));
  }, []);

  useEffect(refreshHealth, [refreshHealth]);

  if (health?.auth_enabled && !loggedIn) {
    return <Login onLoggedIn={() => setLoggedIn(true)} />;
  }

  return (
    <div className="min-h-screen md:grid md:grid-cols-[15rem_1fr]">
      <aside className="flex items-center justify-between gap-4 border-b border-line bg-surface px-4 py-3 md:sticky md:top-0 md:h-screen md:flex-col md:items-stretch md:justify-start md:border-r md:border-b-0 md:px-5 md:py-6">
        <div className="flex items-center gap-2.5">
          <img src="/favicon.svg" alt="" className="size-8" />
          <span className="text-lg font-bold tracking-tight">FetoVision</span>
        </div>

        <nav className="flex gap-1 md:mt-8 md:flex-col" aria-label="Navigation principale">
          {[
            { to: "/", label: "Patientes" },
            { to: "/analyse", label: "Analyser une échographie" },
          ].map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === "/"}
              className={({ isActive }) =>
                `rounded-md px-3 py-2 text-sm font-semibold ${
                  isActive ? "bg-teal-soft text-teal" : "text-muted hover:bg-paper hover:text-ink"
                }`
              }
            >
              {item.label}
            </NavLink>
          ))}
        </nav>

        <div className="hidden text-xs leading-relaxed text-muted md:mt-auto md:block">
          {offline ? (
            <p className="text-alert">
              API injoignable.
              <br />
              Lancez start_backend.bat.
            </p>
          ) : health ? (
            <>
              <p>
                <span className="mr-1.5 inline-block size-2 rounded-full bg-ok align-middle" />
                API connectée ({health.database_backend})
              </p>
              <p className="mt-1">
                Modèles : {health.models.length ? health.models.map((m) => MODEL_NAMES[m] ?? m).join(", ") : "aucun"}
              </p>
            </>
          ) : (
            <p>Connexion à l'API…</p>
          )}
          <p className="mt-4 border-t border-line pt-3">Aide à la décision : validation médicale obligatoire.</p>
          {health?.auth_enabled && (
            <button
              className="mt-3 text-teal underline underline-offset-2"
              onClick={() => {
                session.clear();
                setLoggedIn(false);
              }}
            >
              Se déconnecter
            </button>
          )}
        </div>
      </aside>

      <main className="mx-auto w-full max-w-6xl px-4 py-6 md:px-10 md:py-10">
        <Routes>
          <Route path="/" element={<Patients />} />
          <Route path="/patientes/:id" element={<PatientDetail />} />
          <Route path="/analyse" element={<Analyze onModelsChanged={refreshHealth} />} />
          <Route path="*" element={<p className="text-muted">Page introuvable.</p>} />
        </Routes>
      </main>
    </div>
  );
}
