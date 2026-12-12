// Installed by just install-workflow. Durable multi-lane autoresearch loop across waves.
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

const { workflow, step, title, agent, tags } = T3;
const exec = promisify(execFile);

export default workflow(
  "nedo-autoresearch",
  {
    version: 1,
    payload: Schema.Struct({
      spec: Schema.String,
      stateDir: Schema.String,
      repoPath: Schema.String,
      projectPath: Schema.optional(Schema.String),
      maxWaves: Schema.Number,
      waveTrials: Schema.Number,
      allowOverflow: Schema.Boolean,
      politeFirstWave: Schema.Boolean,
      llmProposer: Schema.Boolean,
      dryRun: Schema.Boolean,
    }),
    concurrency: 1,
    resumeAfter: ["1 minute", "5 minutes", "15 minutes"],
  },
  Effect.fn(function* ({
    spec,
    stateDir,
    repoPath,
    projectPath,
    maxWaves,
    waveTrials,
    allowOverflow,
    politeFirstWave,
    llmProposer,
    dryRun,
  }) {
    const defaultProject = join(homedir(), "nedo");
    const root = repoPath || defaultProject;
    // T3 agent steps require a registered T3 project root (e.g. ~/nedo), never an ephemeral worktree path.
    const agentProject = projectPath || (root.includes("/.t3/worktrees/") ? defaultProject : root);
    const py = join(root, ".venv/bin/python");
    const script = join(root, "scripts/research/autoresearch.py");
    yield* title(`NeDO · autoresearch · ${maxWaves}w×${waveTrials}t`);
    yield* tags(["nedo", "autoresearch"]);

    let lastTelemetry: Record<string, unknown> = {};
    for (let wave = 1; wave <= maxWaves; wave++) {
      if (existsSync(join(stateDir, "STOP"))) {
        break;
      }

      const waveOverflow = allowOverflow && !(politeFirstWave && wave === 1);
      const raw = yield* step(
        `wave-${wave}`,
        { returns: Schema.String },
        Effect.tryPromise({
          try: async () => {
            const args = [
              script,
              "run-wave",
              "--spec",
              spec,
              "--state-dir",
              stateDir,
              "--wave-trials",
              String(waveTrials),
            ];
            if (!waveOverflow) args.push("--no-overflow");
            if (dryRun) args.push("--dry-run");
            const { stdout } = await exec(py, args, {
              cwd: root,
              env: { ...process.env, PYTHONPATH: join(root, "src") },
              maxBuffer: 8 * 1024 * 1024,
              timeout: 4 * 3600 * 1000,
            });
            const lines = stdout.trim().split("\n");
            const jsonLine = lines[lines.length - 1] ?? "{}";
            JSON.parse(jsonLine);
            return jsonLine;
          },
          catch: (error) => new Error(String(error)),
        }),
      );
      lastTelemetry = JSON.parse(raw);

      if (llmProposer && wave < maxWaves && !existsSync(join(stateDir, "STOP"))) {
        yield* agent(`propose-wave-${wave + 1}`, {
          project: agentProject,
          interactionMode: "default",
          timeout: "10 minutes",
          brief: [
            `Be fast and concise (GPUs are waiting for the next wave).`,
            `Inspect ${join(stateDir, "state.json")} and the campaign spec ${spec}.`,
            `Propose 2-3 falsifiable next hypotheses targeting Wave-1 Extended 10 Newton-Parity (especially friction_time, manip, nonlin_lowfreq).`,
            `Write each proposal as a JSON file into ${join(stateDir, "proposals")} with keys:`,
            `{ "tier": "config"|"code", "source": "llm-wave-${wave + 1}", "hypothesis": "...", "overrides": {...} }.`,
            `For tier="code", include a unified diff in "patch_text" touching ONLY src/nedo/train/multiphysics/** or non-fused src/nedo/nn/*.py.`,
            `NEVER touch src/nedo/nn/fused/**, src/nedo/eval/**, or src/nedo/bench_v2/**.`,
            `Do NOT edit repository files directly; write only the JSON files into ${join(stateDir, "proposals")} and return a short summary.`,
          ].join(" "),
          returns: Schema.Struct({ summary: Schema.String }),
        });
      }
    }

    return lastTelemetry;
  }),
);
