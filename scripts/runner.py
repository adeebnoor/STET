"""Run job files in order with N parallel workers; skip jobs whose result .json exists (resumable).
Usage: python scripts/runner.py results/jobs/v2_phase1.txt [more files...]   (env WORKERS, default 4)"""
import sys, os, re, subprocess, time
from concurrent.futures import ThreadPoolExecutor
W = int(os.environ.get("WORKERS", 4))
def go(line):
    out = re.search(r"--out (\S+)\.pt", line).group(1)
    if os.path.exists(out + ".json"): return out, "skip"
    t = time.time()
    with open(out + ".log", "w") as f:
        r = subprocess.run([sys.executable, "scripts/train.py", "--threads", "1"] + line.split(), stdout=f, stderr=subprocess.STDOUT)
    print(f"{time.strftime('%H:%M:%S')} {out} rc={r.returncode} {time.time()-t:.0f}s", flush=True)
    return out, r.returncode
for jf in sys.argv[1:]:
    lines = [l.strip() for l in open(jf) if l.strip()]
    print(f"== {jf}: {len(lines)} jobs", flush=True)
    with ThreadPoolExecutor(W) as ex: list(ex.map(go, lines))
