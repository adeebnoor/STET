#!/bin/bash
# usage: run_queue.sh jobs.txt   (one train.py argument line per job; P in parallel; jobs whose .json exists are skipped)
cd "$(dirname "$0")/.."; . /home/claude/venv/bin/activate
grep -v '^\s*$' "$1" | while read -r l; do o=$(echo "$l" | sed 's/.*--out \([^ ]*\)\.pt.*/\1/'); [ -f "$o.json" ] || echo "$l"; done |
xargs -P ${P:-4} -I{} sh -c 'python scripts/train.py --threads 1 {} > "$(echo {} | sed "s/.*--out \([^ ]*\)\.pt.*/\1/").log" 2>&1'
