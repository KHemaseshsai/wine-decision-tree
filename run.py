from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
for script in ["baseline", "evaluate", "regression", "checks"]:
    result = subprocess.run([sys.executable, script + ".py"], cwd=root,
                            stdout=subprocess.PIPE, text=True, check=True)
    print(result.stdout)
    if script == "evaluate":
        (root / "outputs/results.txt").write_text(result.stdout, encoding="utf-8")
