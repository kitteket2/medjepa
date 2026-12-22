import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
        // Keep proxy timeout slightly above client ANALYZE_TIMEOUT_MS (180s) so
        // client-side AbortSignal.timeout fires deterministically instead of racing a proxy 504.
        timeout: 190000,
        proxyTimeout: 190000,
      },
    },
  },
});
