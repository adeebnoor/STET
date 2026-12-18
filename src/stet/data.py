import numpy as np, torch

class GOData:
    """Loads data/go_split.npz produced by scripts/prepare_go.py."""
    def __init__(self, path="data/go_split.npz"):
        d = np.load(path)
        self.d = d
        self.n_classes = len(d["go_mask"])
        self.n_rel = int(max(d["train_gci2"][:, 1].max(), d["train_gci3"][:, 0].max())) + 1
        used = set()
        for pre in ("train_", "upd_"):
            for k in ("gci0", "gci1", "gci2", "gci3"):
                a = d[pre + k]
                cols = [0, 1] if k == "gci0" else ([0, 1, 2] if k == "gci1" else ([0, 2] if k == "gci2" else [1, 2]))
                used.update(np.unique(a[:, cols]).tolist())
        go = d["go_mask"]
        # candidate superclasses: live GO classes (appear in some axiom); excludes obsolete terms
        self.cand = np.array(sorted(i for i in used if i >= 0 and go[i]), dtype=np.int64)
        self.test, self.valid, self.delta = d["test"], d["valid"], d["delta"]
        self.test_entailed = d["test_entailed"]

    def gcis(self, which="train"):
        pre = which + "_"
        return {k: torch.as_tensor(self.d[pre + k]) for k in ("gci0", "gci1", "gci2", "gci3", "gci1_bot")}

    def closure(self, which="train"):
        return self.d["clos_" + which]
