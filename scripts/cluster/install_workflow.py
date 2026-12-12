"""Install a worktree-independent T3 driver. Never edit server settings or restart T3."""

import os
import shutil
import subprocess
from pathlib import Path

src = Path(__file__).resolve().parent
runtime = Path.home() / ".local/share/nedo/runtime"
workflows = Path(os.environ.get("T3CODE_WORKFLOWS", Path.home() / ".t3/workflows"))


def install(source, dest):
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if dest.exists() and dest.read_bytes() == source.read_bytes():
        return
    if (
        dest.suffix == ".ts"
        and dest.exists()
        and not dest.read_text().startswith("// Installed by just install-workflow.")
    ):
        raise FileExistsError(f"Unmanaged workflow already exists: {dest}")
    temp = dest.with_name(f".{dest.name}.{os.getpid()}")
    shutil.copyfile(source, temp)
    temp.replace(dest)


if __name__ == "__main__":
    subprocess.run(["t3", "workflow", "list", "--json"], stdout=subprocess.DEVNULL, check=True)
    for name in ("board.py", "submit.py", "preflight.py", "sweep.py", "follow.py"):
        install(src / name, runtime / name)
    for file in ("nedo-sweep.ts", "nedo-checkpoints.ts", "nedo-autoresearch.ts"):
        install(src.parent / "workflows" / file, workflows / file)
        print(workflows / file)
