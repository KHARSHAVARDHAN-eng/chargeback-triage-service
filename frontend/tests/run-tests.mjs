import { spawnSync } from "node:child_process";
import { mkdirSync, rmSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import esbuild from "esbuild";

const frontendDir = path.resolve(fileURLToPath(new URL("..", import.meta.url)));
const entryFile = path.join(frontendDir, "tests", "frontend.test.tsx");
const outDir = path.join(frontendDir, ".vite");
const outFile = path.join(outDir, "frontend.test.cjs");

mkdirSync(outDir, { recursive: true });

try {
  await esbuild.build({
    entryPoints: [entryFile],
    outfile: outFile,
    bundle: true,
    platform: "node",
    format: "cjs",
    jsx: "automatic",
    packages: "external",
    define: {
      "import.meta.env.VITE_API_BASE_URL": "undefined",
    },
  });

  const result = spawnSync(process.execPath, ["--test", outFile], {
    cwd: frontendDir,
    stdio: "inherit",
  });

  process.exitCode = result.status ?? 1;
} finally {
  rmSync(outFile, { force: true });
}
