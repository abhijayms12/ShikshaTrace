import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In dev, /api calls are proxied to the FastAPI backend (uvicorn on port 8000).
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // allow importing ../data/q_matrix.json (shared with the backend)
    fs: { allow: [".."] },
    proxy: { "/api": "http://localhost:8000" },
  },
});
