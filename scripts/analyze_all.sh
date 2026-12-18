#!/bin/bash
# Wait for the runner, run a second resumable pass (re-does any failed job), then analyse every
# (dataset, model) directory whose result json is missing or older than its newest run.
cd "$(dirname "$0")/.."; . ../venv/bin/activate
while pgrep -f "scripts/runner.py" >/dev/null; do sleep 60; done
python scripts/runner.py $(cat results/jobs/ORDER) >> runs2/runner.log 2>&1
for d in $(ls -d runs2/*/* | grep -v cal); do
  out="results/v2/$(echo $d | cut -d/ -f2)__$(echo $d | cut -d/ -f3).json"
  newest=$(ls -t $d/*.json | head -1)
  if [ ! -f "$out" ] || [ "$newest" -nt "$out" ]; then echo $d; fi
done | xargs -P 2 -I{} sh -c 'THREADS=2 python scripts/analyze_v2.py {} > results/v2/$(echo {} | tr / _).log 2>&1; echo "$(date +%H:%M) done {}"'
for m in elem box2el; do THREADS=4 python scripts/analyze_ensemble.py runs2/go_syn_s0/$m > results/v2/ensemble_$m.log 2>&1; done
echo ALL_DONE
