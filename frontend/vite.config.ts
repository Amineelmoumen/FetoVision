import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// L'API FastAPI tourne sur le port 8000 : en développement, Vite lui relaie /api.
// 127.0.0.1 plutôt que localhost : évite les soucis IPv6 de Node sous Windows.
const api = { "/api": "http://127.0.0.1:8000" };

export default defineConfig({
  plugins: [react(), tailwindcss()],
  // Config PostCSS vide : empêche Vite de reprendre celle d'un dossier parent
  // (ex. un projet Laravel/Tailwind 3 plus haut dans l'arborescence).
  css: { postcss: { plugins: [] } },
  build: { chunkSizeWarningLimit: 900 }, // Recharts pèse ~400 Ko : acceptable pour un outil interne
  server: { port: 5173, proxy: api },
  preview: { port: 4173, proxy: api },
});
