import numpy as np, torch
from collections import defaultdict

def known_sets(pairs):
    s = defaultdict(set)
    for a, b in pairs.tolist(): s[a].add(b)
    return s

@torch.no_grad()
def rank_eval(model, data, pairs, known, K_save=200, chunk=512):
    """Filtered subsumption-prediction ranking (mOWL style).

    For a test axiom C ⊑ D the candidates are live GO classes, minus C itself and minus
    superclasses of C already entailed by the training ontology (`known`).
    Returns metrics and per-query decision lists:
      raw_top  : top-K_save over *all* candidates (deployment list; includes entailed ones)
      filt_top : top-K_save over candidates not entailed by `known` (the inductive list a curator reads)
    """
    model.eval()
    cand = torch.as_tensor(data.cand); pos = {int(c): i for i, c in enumerate(data.cand)}
    Q = np.unique(pairs[:, 0]); qpos = {int(q): i for i, q in enumerate(Q)}
    raw_top = np.zeros((len(Q), K_save), np.int32); filt_top = np.zeros((len(Q), K_save), np.int32)
    ranks = np.zeros(len(pairs))
    by_q = defaultdict(list)
    for j, (a, b) in enumerate(pairs.tolist()): by_q[a].append((j, b))
    for s in range(0, len(Q), chunk):
        qs = Q[s:s+chunk]
        S = model.score_matrix(torch.as_tensor(qs), cand)
        for i, q in enumerate(qs.tolist()):
            row = S[i].clone()
            if q in pos: row[pos[q]] = float("inf")
            raw_top[qpos[q]] = data.cand[torch.topk(-row, K_save).indices.numpy()]
            kn = [pos[x] for x in known.get(q, ()) if x in pos]
            frow = row.clone()
            if kn: frow[kn] = float("inf")
            filt_top[qpos[q]] = data.cand[torch.topk(-frow, K_save).indices.numpy()]
            for j, b in by_q[q]:
                if b not in pos: ranks[j] = len(cand); continue
                v = row[pos[b]]
                fr = frow.clone(); fr[pos[b]] = v
                ranks[j] = 1 + int((fr < v).sum()) + 0.5 * int((fr == v).sum() - 1)
    m = {"MRR": float(np.mean(1 / ranks)), "H1": float(np.mean(ranks <= 1)), "H10": float(np.mean(ranks <= 10)),
         "H100": float(np.mean(ranks <= 100)), "MR": float(np.mean(ranks)), "n": int(len(pairs))}
    model.train()
    return m, {"Q": Q, "raw_top": raw_top, "filt_top": filt_top, "ranks": ranks}
