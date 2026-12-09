import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  base: "./",
  build: {
    outDir: "dist",
    sourcemap: true,
    // The snapshot is ~220KB of JSON and is the whole point of the page
    // loading instantly, so it is inlined rather than fetched.
    assetsInlineLimit: 0,
  },
  server: { port: 5173 },
});
