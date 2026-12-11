import numpy as np


# ---------------------------------------------------------------------------
# Pivot selection rules
# Each rule takes:
#   d      : current residual diagonal, diag(A^(i-1)), length N
#   chosen : boolean mask of pivots already selected
#   rng    : numpy random Generator
# and returns the index of the next pivot.
# ---------------------------------------------------------------------------

def greedy_rule(d, chosen, rng):
    """Pick the largest residual diagonal entry (Cholesky with complete pivoting).
    Ties are broken by the first index, so shuffle the data beforehand
    (the paper does this for Smile/Spiral, Appendix A)."""
    return int(np.argmax(d))


def uniform_rule(d, chosen, rng):
    """Pick uniformly at random among columns not yet chosen (no replacement).
    Ignores d entirely."""
    candidates = np.flatnonzero(~chosen)
    return int(rng.choice(candidates))


def rpcholesky_rule(d, chosen, rng):
    """Sample j with probability d[j] / sum(d)   (eq. 2.6).
    Already-chosen pivots have d[j] = 0, so they are never re-picked."""
    return int(rng.choice(len(d), p=d / d.sum()))


def gibbs_rule(beta):
    """Optional: P(j) proportional to d[j]**beta   (eq. 2.7).
    beta=1 is RPCholesky, beta->inf is greedy, beta->0 is uniform."""
    def rule(d, chosen, rng):
        w = d ** beta
        return int(rng.choice(len(d), p=w / w.sum()))
    return rule


# Which rules need the diagonal of A (costs N extra entry evaluations)
NEEDS_DIAG = {greedy_rule: True, rpcholesky_rule: True, uniform_rule: False}


# ---------------------------------------------------------------------------
# Pivoted partial Cholesky (Algorithm 2, with the diagonal tracking of Alg. 1)
# ---------------------------------------------------------------------------

def pivoted_cholesky(get_col, diag, k, rule, rng=None):
    """
    get_col(j) : returns column j of the psd matrix A as a length-N array
    diag       : diag(A) as a length-N array
    k          : approximation rank
    rule       : one of the pivot rules above

    Returns F (N x k) with A_hat = F @ F.T, the pivot list S,
    and the number of entries of A that were evaluated.
    """
    rng = np.random.default_rng() if rng is None else rng
    N = len(diag)
    F = np.zeros((N, k))
    d = np.array(diag, dtype=float)          # residual diagonal, diag(A^(0)) = diag(A)
    chosen = np.zeros(N, dtype=bool)
    S = []
    entries = N if NEEDS_DIAG.get(rule, True) else 0

    tol = 1e-14 * max(diag.max(), 1.0)
    for i in range(k):
        if d.sum() <= tol:                            # residual is zero: A has rank < k
            break
        s = rule(d, chosen, rng)
        chosen[s] = True
        g = get_col(s).astype(float)                  # evaluate column s of A
        entries += N
        g = g - F[:, :i] @ F[s, :i]                   # remove previously chosen columns
        if g[s] <= tol:
            # Column s adds nothing new (e.g. a duplicate of a point already chosen).
            # Only uniform can pick such a column; it is wasted, as in the paper's
            # uniform sampler. Leave F[:, i] = 0 and move on.
            continue
        F[:, i] = g / np.sqrt(g[s])
        d = np.maximum(d - F[:, i] ** 2, 0.0)         # track residual diagonal (eq. 2.4)
        S.append(s)

    return F, S, entries


def relative_trace_error(diag, F):
    """tr(A - F F^T) / tr(A), using only diag(A) and the factor F."""
    return (diag.sum() - np.sum(F ** 2)) / diag.sum()


# ---------------------------------------------------------------------------
# Quick checks
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # 1) The 3x3 example: pivot 1 alone should give trace error 3
    A = np.array([[4., 2, 2], [2, 2, 1], [2, 1, 3]])
    F, S, _ = pivoted_cholesky(lambda j: A[:, j], np.diag(A).copy(), 1, greedy_rule)
    print("3x3, pivot", S, "trace error", np.trace(A - F @ F.T))   # expect [0], 3.0

    # 2) F F^T equals the Nystrom formula A(:,S) A(S,S)^+ A(S,:)
    X = rng.standard_normal((500, 2))
    sq = np.sum(X ** 2, 1)
    K = np.exp(-(sq[:, None] + sq[None, :] - 2 * X @ X.T) / (2 * 1.0 ** 2))
    for rule in (greedy_rule, uniform_rule, rpcholesky_rule):
        F, S, entries = pivoted_cholesky(lambda j: K[:, j], np.diag(K).copy(), 20, rule, rng)
        nys = K[:, S] @ np.linalg.pinv(K[np.ix_(S, S)]) @ K[S, :]
        print(f"{rule.__name__:16s} max|FF^T - Nystrom| = {np.abs(F @ F.T - nys).max():.1e}"
              f"   rel. trace err = {relative_trace_error(np.diag(K), F):.2e}"
              f"   entries = {entries}")