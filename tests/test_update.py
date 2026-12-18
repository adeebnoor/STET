"""Brute-force checks of the STET update rule (Theorem 'exact' and the dominance corollary)."""
import itertools
import random

import pytest

from stet.update import update, update_cplus


def brute(B, u, K, F, X, eta):
    V = [c for c in u if c not in X]
    feas = [S for S in itertools.combinations(V, K) if set(F) <= set(S)]
    Ustar = max(sum(u[c] for c in S) for S in feas)
    ok = [S for S in feas if sum(u[c] for c in S) >= (1 - eta) * Ustar - 1e-12]
    return min(len(set(S) - set(B[:K])) for S in ok), Ustar


def instance(rng, n=9, K=4):
    items = [f"c{i}" for i in range(n)]
    u = {c: rng.random() for c in items}
    ranked = rng.sample(items, n)
    B = ranked[:K + 2]
    top2 = sorted(items, key=lambda c: -u[c])[:K]
    F = [c for c in top2 if rng.random() < 0.4 and c not in B[:K]]
    X = [c for c in items if c not in F and rng.random() < 0.15]
    return B, u, K, F, X


@pytest.mark.parametrize("eta", [0.0, 0.0005, 0.01, 0.05, 0.3])
def test_exact_matches_brute_force(eta):
    rng = random.Random(7)
    for _ in range(300):
        B, u, K, F, X = instance(rng)
        if len([c for c in u if c not in X]) < K:
            continue
        r = update(B, u, K, F, X, eta)
        BX = [c for c in B if c not in X][:K]     # refuted deployed items leave, next deployed items are the defaults
        t, Ustar = brute(BX, u, K, F, X, eta)
        assert len(r.selected) == K and set(F) <= set(r.selected) and not set(X) & set(r.selected)
        assert r.utility >= (1 - eta) * Ustar - 1e-9
        assert len(set(r.selected) - set(BX)) == t
        if not set(X) & set(B[:K]):
            assert r.turnover == t
        assert abs(r.best_utility - Ustar) < 1e-9


@pytest.mark.parametrize("eta", [0.0, 0.01, 0.05])
def test_dominance_over_retrained_list(eta):
    """Corollary: with F = new entailments in theta2's top-K and no forbidden set, the update
    changes no more than theta2's own list, keeps all of F, and loses at most eta of its utility."""
    rng = random.Random(11)
    for _ in range(300):
        items = [f"c{i}" for i in range(10)]
        u = {c: rng.random() for c in items}
        K = 4
        B = rng.sample(items, K)
        T2 = sorted(items, key=lambda c: (-u[c], c))[:K]
        new = set(rng.sample(items, 3))
        F = [c for c in T2 if c in new]
        for sel in (update, update_cplus):
            r = sel(B, u, K, F, (), eta)
            assert r.turnover <= len(set(T2) - set(B))
            assert set(F) <= set(r.selected)
        r = update(B, u, K, F, (), eta)
        assert r.utility >= (1 - eta) * sum(u[c] for c in T2) - 1e-9


def test_eta_one_is_freeze_plus_F():
    u = {"a": .9, "b": .8, "c": .7, "d": .1, "e": .05}
    r = update(["d", "e"], u, 2, ["a"], (), 1.0)
    assert r.selected == ["a", "d"] and r.turnover == 1
