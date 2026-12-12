// Installed by just install-workflow. Wait on the cluster worker's lock, never on an LLM.
import { execFile } from "node:child_process";
import { homedir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

const { workflow, step, title, tags } = T3;
const exec = promisify(execFile);
const runner = join(homedir(), ".local/share/nedo/runtime", "follow.py");

export default workflow(
  "nedo-checkpoints",
  { version: 1, payload: Schema.Struct({ name: Schema.String }), resumeAfter: ["30 seconds", "2 minutes", "10 minutes"] },
  Effect.fn(function* ({ name }) {
    yield* title(`NeDO · checkpoints · ${name}`);
    yield* tags(["nedo", "training"]);
    const result = yield* step("collect", { returns: Schema.String }, Effect.tryPromise({
      try: async () => {
        const { stdout } = await exec("/usr/bin/python3", [runner, "collect", name]);
        const report = JSON.parse(stdout);
        if (report.status !== "complete") throw new Error(`Check the training evidence and retry-bench for ${name}`);
        return stdout;
      },
      catch: (error) => new Error(String(error)),
    }));
    return JSON.parse(result);
  }),
);
