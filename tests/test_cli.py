"""The command-line interface gives the same lists as the Python API."""
import json

from stet import percentile_utility, update
from stet.cli import main


def test_cli_matches_api(tmp_path, capsys):
    scores = {"GO:1": 0.1, "GO:2": 0.2, "GO:3": 0.3, "GO:4": 0.4, "GO:5": 0.5, "GO:6": 0.6}
    rec = {"query": "GO:0000001", "deployed": ["GO:5", "GO:6", "GO:4", "GO:3"],
           "scores": scores, "mandatory": ["GO:1"], "forbidden": ["GO:6"]}
    inp = tmp_path / "q.jsonl"
    inp.write_text(json.dumps(rec) + "\n")
    out = tmp_path / "o.jsonl"
    assert main(["update", str(inp), "-K", "3", "--eta", "0.05", "-o", str(out)]) == 0
    got = json.loads(out.read_text())
    ref = update(rec["deployed"], percentile_utility(scores), 3, rec["mandatory"], rec["forbidden"], 0.05)
    assert got["published"] == ref.selected and got["turnover"] == ref.turnover
    assert "GO:1" in got["published"] and "GO:6" not in got["published"]
