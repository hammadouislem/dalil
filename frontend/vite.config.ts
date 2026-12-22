import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In dev, /api is proxied to the FastAPI server. In production the built app is
// served by FastAPI itself (same origin), so no proxy or CORS is needed.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": { target: process.env.DALIL_API ?? "http://localhost:8000", changeOrigin: true } },
  },
});
