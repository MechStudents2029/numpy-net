import { defineConfig } from "vitest/config";

// Static site: index.html + src/ bundled, public/ (model.json, samples.json) copied as-is.
export default defineConfig({
  base: "./",
  build: { outDir: "dist", emptyOutDir: true },
  test: { include: ["test/**/*.test.ts"] },
});
