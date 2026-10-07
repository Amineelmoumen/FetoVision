import { useState } from "react";

import { api, ApiError } from "../api";
import { Button, Field, Notice } from "../components/ui";

export default function Login({ onLoggedIn }: { onLoggedIn: () => void }) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: { preventDefault(): void }, mode: "login" | "register") {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      if (mode === "register") await api.register(email, password, "");
      await api.login(email, password);
      onLoggedIn();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Connexion impossible.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="grid min-h-screen place-items-center px-4">
      <form onSubmit={(e) => submit(e, "login")} className="w-full max-w-sm space-y-4">
        <div className="mb-6 flex items-center gap-3">
          <img src="/favicon.svg" alt="" className="size-10" />
          <h1 className="text-2xl font-bold tracking-tight">FetoVision</h1>
        </div>
        <Field label="E-mail" type="email" autoComplete="username" required value={email}
          onChange={(e) => setEmail(e.target.value)} />
        <Field label="Mot de passe" type="password" autoComplete="current-password" required minLength={8}
          value={password} onChange={(e) => setPassword(e.target.value)} />
        {error && <Notice tone="error">{error}</Notice>}
        <div className="flex gap-3">
          <Button type="submit" disabled={busy}>Se connecter</Button>
          <Button type="button" variant="quiet" disabled={busy} onClick={(e) => submit(e, "register")}>
            Créer un compte
          </Button>
        </div>
      </form>
    </main>
  );
}
