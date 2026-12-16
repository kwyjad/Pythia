import { defineConfig } from "vitest/config";

export default defineConfig({
  // Use the automatic JSX runtime (react/jsx-runtime), matching how Next builds
  // the app (tsconfig "jsx": "react-jsx"). Without this, esbuild defaults to the
  // classic transform (React.createElement), which throws "React is not defined"
  // when rendering components that don't import React — the app relies on the
  // automatic runtime, so components intentionally don't.
  //
  // Vitest 5 runs on Vite 8, which transforms with Oxc, not esbuild, so the
  // setting lives under `oxc` (an `esbuild` key is ignored there).
  oxc: { jsx: { runtime: "automatic" } },
  test: {
    environment: "jsdom",
    setupFiles: "./src/setupTests.ts",
  },
});
