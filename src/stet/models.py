"""EL++ geometric embeddings: ELEm (balls; Kulmanov et al. 2019) and ELBE (boxes; Peng et al. 2020).

Both expose `score(C, D)`: a subsumption violation score for C ⊑ D (lower = more plausible),
which is the ranking function used for subsumption prediction in mOWL.
"""
import torch, torch.nn as nn
relu = torch.relu
TIE = 1e-4  # deterministic tie-break weight (see score_matrix)

class ELEm(nn.Module):
    def __init__(self, n_classes, n_rel, dim=100, margin=0.1, reg=1.0):
        super().__init__()
        self.c = nn.Embedding(n_classes, dim); self.r = nn.Embedding(n_classes, 1); self.t = nn.Embedding(n_rel, dim)
        for e in (self.c, self.t): nn.init.uniform_(e.weight, -1, 1)
        nn.init.uniform_(self.r.weight, 0, 1)
        self.m, self.reg = margin, reg
    def _cr(self, i):
        return self.c(i), self.r(i).abs().squeeze(-1)
    def _regn(self, x):
        return (x.norm(dim=-1) - 1).abs()
    def gci0(self, C, D):
        c, rc = self._cr(C); d, rd = self._cr(D)
        return relu((c - d).norm(dim=-1) + rc - rd - self.m) + self.reg * (self._regn(c) + self._regn(d))
    def gci1(self, C, D, E):
        c, rc = self._cr(C); d, rd = self._cr(D); e, re = self._cr(E)
        return (relu((c - d).norm(dim=-1) - rc - rd - self.m) + relu((c - e).norm(dim=-1) - rc - self.m)
                + relu((d - e).norm(dim=-1) - rd - self.m) + relu(torch.minimum(rc, rd) - re - self.m)
                + self.reg * (self._regn(c) + self._regn(d) + self._regn(e)))
    def gci2(self, C, R, D, neg=False):
        c, rc = self._cr(C); d, rd = self._cr(D); t = self.t(R)
        dist = (c + t - d).norm(dim=-1)
        core = relu(rc + rd - dist + self.m) if neg else relu(dist + rc - rd - self.m)
        return core + self.reg * (self._regn(c) + self._regn(d))
    def gci3(self, R, C, D):
        c, rc = self._cr(C); d, rd = self._cr(D); t = self.t(R)
        return relu((c - t - d).norm(dim=-1) - rc - rd - self.m) + self.reg * (self._regn(c) + self._regn(d))
    def bot1(self, C, D):
        c, rc = self._cr(C); d, rd = self._cr(D)
        return relu(rc + rd - (c - d).norm(dim=-1) + self.m)
    def gci0_neg(self, C, D):
        c, rc = self._cr(C); d, rd = self._cr(D)
        return relu(rc + rd - (c - d).norm(dim=-1) + self.m)
    @torch.no_grad()
    def score_matrix(self, Q, cand):
        """(len(Q), len(cand)) violation scores for Q[i] ⊑ cand[j]."""
        c, rc = self._cr(Q); d, rd = self._cr(cand)
        # violation, ties (many superclasses fully contain C) broken toward the most specific (smallest) region
        return relu(torch.cdist(c, d) + rc[:, None] - rd[None, :] - self.m) + TIE * rd[None, :]
    def params_for_gauge(self):
        return torch.cat([self.c.weight, self.r.weight.abs()], 1).detach()

class ELBE(nn.Module):
    def __init__(self, n_classes, n_rel, dim=100, margin=0.1, reg=0.0):
        super().__init__()
        self.c = nn.Embedding(n_classes, dim); self.o = nn.Embedding(n_classes, dim); self.t = nn.Embedding(n_rel, dim)
        for e in (self.c, self.t): nn.init.uniform_(e.weight, -1, 1)
        nn.init.uniform_(self.o.weight, 0, 0.5)
        self.m = margin
    def _co(self, i):
        return self.c(i), self.o(i).abs()
    @staticmethod
    def _incl(c1, o1, c2, o2, m):  # box1 ⊆ box2
        return relu((c1 - c2).abs() + o1 - o2 - m).norm(dim=-1)
    def gci0(self, C, D):
        c, o = self._co(C); d, p = self._co(D); return self._incl(c, o, d, p, self.m)
    def gci1(self, C, D, E):
        c, o = self._co(C); d, p = self._co(D); e, q = self._co(E)
        lo = torch.maximum(c - o, d - p); hi = torch.minimum(c + o, d + p)
        ic, io = (lo + hi) / 2, relu(hi - lo) / 2
        return self._incl(ic, io, e, q, self.m)
    def gci2(self, C, R, D, neg=False):
        c, o = self._co(C); d, p = self._co(D); t = self.t(R)
        if neg:
            return relu(o + p - (c + t - d).abs() + self.m).min(dim=-1).values  # disjoint in >=1 dim
        return self._incl(c + t, o, d, p, self.m)
    def gci3(self, R, C, D):
        c, o = self._co(C); d, p = self._co(D); t = self.t(R)
        return self._incl(c - t, o, d, p, self.m)
    def bot1(self, C, D):
        c, o = self._co(C); d, p = self._co(D)
        return relu(o + p - (c - d).abs() + self.m).min(dim=-1).values
    def gci0_neg(self, C, D):
        return self.bot1(C, D)
    @torch.no_grad()
    def score_matrix(self, Q, cand, chunk=24):  # 24 x |V| x d floats: keeps 4 parallel workers well under RAM
        c, o = self._co(Q); d, p = self._co(cand)
        out = []
        for i in range(0, len(Q), chunk):
            cc, oo = c[i:i+chunk, None, :], o[i:i+chunk, None, :]
            out.append(relu((cc - d[None]).abs() + oo - p[None] - self.m).norm(dim=-1))
        return torch.cat(out) + TIE * p.mean(-1)[None, :]
    def params_for_gauge(self):
        return torch.cat([self.c.weight, self.o.weight.abs()], 1).detach()

MODELS = {"elem": ELEm, "elbe": ELBE}

def smooth_scores(model, C, D):
    """Differentiable subsumption score s(C ⊑ D) used for decision-level distillation (softplus instead of relu)."""
    sp = lambda x: torch.nn.functional.softplus(x, beta=10.0)
    if isinstance(model, ELEm):
        c, rc = model._cr(C); d, rd = model._cr(D)
        return sp((c - d).norm(dim=-1) + rc - rd - model.m)
    c, o = model._co(C); d, p = model._co(D)
    return sp((c - d).abs() + o - p - model.m).norm(dim=-1)  # ELBE and Box2EL share the box inclusion form


def _mowl_box2el_losses():
    """Load mOWL's reference Box²EL loss file directly (mowl/nn/el/boxsquaredel/losses.py, unchanged);
    importing the mowl package itself would start the JVM."""
    import importlib.util
    from . import mowl_path
    spec = importlib.util.spec_from_file_location("mowl_box2el_losses", mowl_path.BOX2EL_LOSSES)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

class _Box2ELModule(nn.Module):
    """Line-by-line mirror of mowl.nn.el.boxsquaredel.module.BoxSquaredELModule (mOWL 2.1.0, no individuals)."""
    def __init__(self, nc, nr, dim, gamma, delta, reg_factor):
        super().__init__()
        self.L = _mowl_box2el_losses()
        def emb(n):
            e = nn.Embedding(n, dim); nn.init.uniform_(e.weight, -1, 1)
            e.weight.data /= torch.linalg.norm(e.weight.data, axis=1).reshape(-1, 1); return e
        self.class_center, self.class_offset = emb(nc), emb(nc)
        self.head_center, self.head_offset, self.tail_center, self.tail_offset = emb(nr), emb(nr), emb(nr), emb(nr)
        self.bump_classes = emb(nc)
        self.gamma, self.delta, self.reg_factor = gamma, delta, reg_factor
    def gci0_loss(self, d, neg=False): return self.L.gci0_loss(d, self.class_center, self.class_offset, self.gamma, neg=neg)
    def gci1_loss(self, d, neg=False): return self.L.gci1_loss(d, self.class_center, self.class_offset, self.gamma, neg=neg)
    def gci1_bot_loss(self, d, neg=False): return self.L.gci1_bot_loss(d, self.class_center, self.class_offset, self.gamma, neg=neg)
    def gci2_loss(self, d, neg=False):
        return self.L.gci2_loss(d, self.class_center, self.class_offset, self.head_center, self.head_offset, self.tail_center,
                                self.tail_offset, self.bump_classes, self.gamma, self.delta, neg=neg)
    def gci3_loss(self, d, neg=False):
        return self.L.gci3_loss(d, self.class_center, self.class_offset, self.head_center, self.head_offset, self.tail_center,
                                self.tail_offset, self.bump_classes, self.gamma, neg=neg)
    def regularization_loss(self): return self.L.reg_loss(self.bump_classes, self.reg_factor)

class Box2EL(nn.Module):
    """Box²EL (Jackermeier et al., WWW 2024) using mOWL's reference `BoxSquaredELModule` losses unchanged.
    Subsumption score = mOWL gci0 inclusion score (box C inside box D), plus the deterministic tie-break."""
    def __init__(self, n_classes, n_rel, dim=100, margin=0.02, reg=None, delta=2.5, reg_factor=0.2):
        super().__init__()
        self.mod = _Box2ELModule(n_classes, n_rel, dim, margin, delta, reg_factor)
        self.m = margin
        self.c, self.o = self.mod.class_center, self.mod.class_offset  # for gauge / analysis code
    def _co(self, i):
        return self.mod.class_center(i), self.mod.class_offset(i).abs()
    def gci0(self, C, D): return self.mod.gci0_loss(torch.stack([C, D], 1))
    def gci1(self, C, D, E): return self.mod.gci1_loss(torch.stack([C, D, E], 1))
    def gci2(self, C, R, D, neg=False): return self.mod.gci2_loss(torch.stack([C, R, D], 1), neg=neg)
    def gci3(self, R, C, D): return self.mod.gci3_loss(torch.stack([R, C, D], 1))
    def bot1(self, C, D): return self.mod.gci1_bot_loss(torch.stack([C, D], 1))
    gci0_neg = None
    def extra_reg(self): return self.mod.regularization_loss()
    @torch.no_grad()
    def score_matrix(self, Q, cand, chunk=24):  # 24 x |V| x d floats: keeps 4 parallel workers well under RAM
        c, o = self._co(Q); d, p = self._co(cand)
        out = []
        for i in range(0, len(Q), chunk):
            cc, oo = c[i:i+chunk, None, :], o[i:i+chunk, None, :]
            out.append(relu((cc - d[None]).abs() + oo - p[None] - self.m).norm(dim=-1))
        return torch.cat(out) + TIE * p.mean(-1)[None, :]

MODELS["box2el"] = Box2EL
