"""Decision-churn measures for ranked subsumption-prediction lists."""
import numpy as np

def topk_jaccard(A, B, K):
    """Mean Jaccard distance between per-query top-K sets; A, B: (nQ, >=K) int arrays aligned by query."""
    d = np.empty(len(A))
    for i in range(len(A)):
        a, b = set(A[i, :K].tolist()), set(B[i, :K].tolist())
        d[i] = 1 - len(a & b) / len(a | b)
    return d

def changed_frac(A, B, K):
    return np.array([len(set(A[i, :K].tolist()) - set(B[i, :K].tolist())) / K for i in range(len(A))])

def split_churn(A, B, K, Q, ent):
    """Turnover of A's top-K split by logical status of the item for its query.
    Returns (entailed: n_items, n_dropped), (undetermined: n_items, n_dropped)."""
    e_n = e_d = u_n = u_d = 0
    for i, q in enumerate(Q.tolist()):
        Es = ent.get(q, set()); b = set(B[i, :K].tolist())
        for x in A[i, :K].tolist():
            if x in Es:
                e_n += 1; e_d += x not in b
            else:
                u_n += 1; u_d += x not in b
    return (e_n, e_d), (u_n, u_d)

def hits_vector(ranks, K=10):
    return (np.asarray(ranks) <= K).astype(int)

def procrustes_residual(X, Y):
    """Relative Frobenius distance ||X-Y|| / ||Y|| before and after optimal rotation + translation of X onto Y."""
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    raw = np.linalg.norm(X - Y) / np.linalg.norm(Y)
    U, _, Vt = np.linalg.svd(Xc.T @ Yc)
    R = U @ Vt
    aligned = np.linalg.norm(Xc @ R - Yc) / np.linalg.norm(Yc)
    return float(raw), float(aligned)
