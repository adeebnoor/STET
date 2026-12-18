"""Re-evaluate a saved run with the current ranking function (rewrites its .json metrics and _lists.npz)."""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from stet.data import GOData
from stet.models import MODELS
from stet.evaluate import rank_eval, known_sets
data = GOData(); known = known_sets(data.closure("train"))
torch.set_num_threads(int(os.environ.get("THREADS", "4")))
for path in sys.argv[1:]:
    ck = torch.load(path, weights_only=False); a = ck["args"]
    m = MODELS[a["model"]](data.n_classes, data.n_rel, a["dim"], margin=a.get("margin", 0.1), **({"reg": a["reg"]} if a.get("reg") is not None else {}))
    m.load_state_dict(ck["state"])
    mt, lists = rank_eval(m, data, data.test[~data.test_entailed], known)
    mv, _ = rank_eval(m, data, data.valid, known, K_save=10)
    rs = np.random.RandomState(123); clos = data.closure(a["onto"]); samp = clos[rs.choice(len(clos), 2000, replace=False)]
    md, _ = rank_eval(m, data, samp, {}, K_save=10)
    j = json.load(open(path.replace(".pt", ".json"))); j.update(test=mt, valid=mv, deductive=md)
    json.dump(j, open(path.replace(".pt", ".json"), "w")); np.savez_compressed(path.replace(".pt", "_lists.npz"), **lists)
    print(path, {k: {x: round(j[k][x], 4) for x in ("MRR", "H10", "H100")} for k in ("test", "valid", "deductive")}, flush=True)
