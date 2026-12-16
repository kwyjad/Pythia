import { defineConfig, globalIgnores } from "eslint/config";
import nextCoreWebVitals from "eslint-config-next/core-web-vitals";

// Flat config (ESLint 9+): `next lint` no longer exists in Next.js 16, so
// `npm run lint` runs ESLint directly with Next's own rule set.
export default defineConfig([
  globalIgnores([".next/**", "node_modules/**", "next-env.d.ts"]),
  {
    extends: [...nextCoreWebVitals],
  },
  {
    // Two React Compiler rules new in eslint-plugin-react-hooks 7 (shipped
    // with eslint-config-next 16). The dashboard does not use the compiler,
    // and satisfying them means rewriting 21 effects, which would change
    // page behaviour; they report as warnings until that is done on purpose.
    rules: {
      "react-hooks/set-state-in-effect": "warn",
      "react-hooks/preserve-manual-memoization": "warn",
    },
  },
]);
