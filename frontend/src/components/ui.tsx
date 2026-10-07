// Petits éléments d'interface partagés (champs, boutons, messages).
import type { ButtonHTMLAttributes, InputHTMLAttributes, ReactNode } from "react";

export function Field({
  label,
  hint,
  ...props
}: InputHTMLAttributes<HTMLInputElement> & { label: string; hint?: string }) {
  return (
    <label className="flex flex-col gap-1 text-sm">
      <span className="font-semibold">{label}</span>
      <input
        {...props}
        className="tabular rounded-md border border-line bg-surface px-3 py-2 text-base text-ink placeholder:text-muted/70 focus:border-teal"
      />
      {hint && <span className="text-xs text-muted">{hint}</span>}
    </label>
  );
}

export function Button({
  variant = "primary",
  className = "",
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "quiet" | "danger" }) {
  const styles = {
    primary: "bg-teal text-white hover:bg-teal/90 disabled:bg-muted/50",
    quiet: "border border-line bg-surface text-ink hover:border-teal hover:text-teal",
    danger: "border border-line bg-surface text-alert hover:border-alert",
  }[variant];
  return (
    <button
      {...props}
      className={`rounded-md px-4 py-2 text-sm font-semibold disabled:cursor-not-allowed ${styles} ${className}`}
    />
  );
}

export function Notice({ tone = "info", children }: { tone?: "info" | "error"; children: ReactNode }) {
  const styles = tone === "error" ? "border-alert/40 bg-alert-soft text-alert" : "border-line bg-surface text-muted";
  return (
    <p role={tone === "error" ? "alert" : "status"} className={`rounded-md border px-4 py-3 text-sm ${styles}`}>
      {children}
    </p>
  );
}

export function PageTitle({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <header className="mb-8 flex flex-wrap items-end justify-between gap-4">
      <h1 className="text-3xl font-bold tracking-tight">{title}</h1>
      {children}
    </header>
  );
}
