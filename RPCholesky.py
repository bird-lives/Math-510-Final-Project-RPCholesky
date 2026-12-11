"""
RPCholesky.py

Pivoted partial Cholesky with three pivot selection rules:
uniform, greedy, and randomly pivoted Cholesky (RPCholesky).

Reference: Chen, Epperly, Tropp, Webber, "Randomly pivoted Cholesky:
Practical approximation of a kernel matrix with few entry evaluations,"
Comm. Pure Appl. Math. 78 (2025). Equation and algorithm numbers in the
comments below refer to that paper.

THE BIG PICTURE
---------------
We want a low-rank approximation of an N x N positive semidefinite (psd)
kernel matrix A, written as

    A_hat = F @ F.T          where F is N x k  (k much smaller than N).

A_hat is the Nystrom approximation built from k chosen columns of A
(the "pivots"). We build F one column at a time. At each step we:
  1. pick a pivot column s using a pivot RULE,
  2. compute column s of A,
  3. remove the part of that column that earlier pivots already explain,
  4. scale it and store it as the next column of F,
  5. update the "residual diagonal" d, which records how poorly each data
     point is represented so far.

The three methods differ ONLY in step 1, so each rule is a small separate
function, and the main routine takes the rule as an input.
"""

import numpy as np


# ===========================================================================
# PIVOT SELECTION RULES
#
# Every rule has the same inputs so the main routine can call any of them:
#   d      : the current residual diagonal, diag(A^(i-1)), an array of length N.
#            d[j] is how much of point j is NOT yet captured by the
#            approximation (0 = fully captured).
#   chosen : an array of True/False of length N; chosen[j] is True if column j
#            has already been picked as a pivot.
#   rng    : a numpy random number generator (used by the random rules).
#
# Every rule returns one integer: the index of the next pivot column.
# Not every rule uses every input (greedy ignores rng, uniform ignores d),
# but keeping the inputs identical lets us swap rules freely.
# ===========================================================================

def greedy_rule(d, chosen, rng):
    """Greedy: pick the point that is currently the WORST represented,
    i.e. the largest entry of the residual diagonal.
    (This is Cholesky with complete pivoting.)"""

    # np.argmax returns the index of the largest entry. If several entries
    # tie for largest, it returns the first one. At the very start all
    # entries of d are equal for a Gaussian kernel (all 1's), so greedy would
    # always start at index 0. That is why the experiments shuffle the data
    # first: so the starting point is not determined by how the file was
    # ordered.
    #
    # int(...) turns numpy's integer type into a plain Python integer.
    return int(np.argmax(d))


def uniform_rule(d, chosen, rng):
    """Uniform: pick a column uniformly at random from the columns that have
    not been chosen yet (sampling WITHOUT replacement). This rule ignores d,
    so it does not use any information about the data."""

    # ~chosen flips True <-> False, so ~chosen is True for columns NOT yet
    # chosen. np.flatnonzero returns the indices where that is True,
    # i.e. the list of columns still available.
    candidates = np.flatnonzero(~chosen)

    # Pick one of the available columns, each with equal probability.
    return int(rng.choice(candidates))


def rpcholesky_rule(d, chosen, rng):
    """RPCholesky: pick column j at random with probability

        P(j) = d[j] / sum(d)            (eq. 2.6)

    Poorly represented points (large d[j]) are more likely to be picked, but
    every point with d[j] > 0 still has some chance. This balances greedy
    (always take the worst point) and uniform (ignore d entirely)."""

    # Dividing d by its sum turns it into probabilities that add up to 1.
    probabilities = d / d.sum()

    # rng.choice(N, p=probabilities) picks an index from 0, ..., N-1 using
    # those probabilities. Columns already chosen have d[j] = 0, so their
    # probability is 0 and they can never be picked again.
    return int(rng.choice(len(d), p=probabilities))


# ===========================================================================
# PIVOTED PARTIAL CHOLESKY
# (Algorithm 2 of the paper, plus the residual-diagonal update of Algorithm 1)
# ===========================================================================

def pivoted_cholesky(get_col, diag, k, rule, rng=None):
    """
    Build a rank-k Nystrom approximation A_hat = F @ F.T of a psd matrix A.

    Inputs
    ------
    get_col : a FUNCTION; get_col(j) returns column j of A as an array of
              length N. We pass a function instead of the matrix A itself so
              that only the columns we actually need are ever computed. This
              is what makes the method cheap: A has N^2 entries, but we only
              evaluate about k*N of them.
    diag    : the diagonal of A, an array of length N. (For a Gaussian kernel
              this is all 1's.)
    k       : the number of pivots, i.e. the rank of the approximation.
    rule    : which pivot rule to use: greedy_rule, uniform_rule, or
              rpcholesky_rule (the function itself, not its name in quotes).
    rng     : optional numpy random number generator. Passing the same
              generator to every run makes the experiments reproducible.

    Outputs
    -------
    F       : N x k array with A_hat = F @ F.T.
    S       : list of the pivot indices that were actually used, in the
              order they were chosen.
    entries : how many entries of A were evaluated (our cost measure).
    """

    # If no random generator was given, make a new one.
    if rng is None:
        rng = np.random.default_rng()

    N = len(diag)                        # number of data points

    # F will hold the k columns of the factor. We start it at all zeros.
    # (np.zeros, not np.empty: np.empty leaves whatever garbage was in
    # memory, which would be a problem if we ever read a column before
    # writing it.)
    F = np.zeros((N, k))

    # d is the residual diagonal: d = diag(A - A_hat). Before any pivots,
    # A_hat = 0, so d starts as diag(A). We make a copy (np.array(...)) so
    # that updating d later does not change the caller's diag array.
    d = np.array(diag, dtype=float)

    # chosen[j] becomes True once column j has been picked.
    chosen = np.zeros(N, dtype=bool)

    # S records the pivots that were used.
    S = []

    # ---- Counting entry evaluations (our cost measure) ----
    # Greedy and RPCholesky need diag(A) to make their first choice, which
    # costs N entry evaluations. Uniform never looks at the diagonal, so it
    # does not pay that cost.
    if rule is uniform_rule:
        entries = 0
    else:
        entries = N

    # ---- Tolerance for "numerically zero" ----
    # Floating-point arithmetic leaves tiny rounding errors (around 1e-16),
    # so a quantity that should be exactly 0 may come out as 1e-17 instead.
    # Anything smaller than tol is treated as zero. It is scaled by the size
    # of the diagonal so it works no matter how large A's entries are.
    tol = 1e-14 * max(diag.max(), 1.0)

    # ---- Main loop: choose one pivot per step ----
    for i in range(k):

        # If the whole residual diagonal is (numerically) zero, A_hat already
        # equals A: A has rank less than k and there is nothing left to
        # capture. Stop early; the remaining columns of F stay zero.
        if d.sum() <= tol:
            break

        # Step 1: ask the pivot rule which column to use next.
        s = rule(d, chosen, rng)
        chosen[s] = True

        # Step 2: compute column s of A. This is the expensive part, and it
        # costs N entry evaluations.
        g = get_col(s).astype(float)
        entries += N

        # Step 3: remove what the earlier pivots already explain.
        # F[:, :i] is the first i columns of F (the ones built so far; Python
        # counts from 0, so these are columns 0, 1, ..., i-1).
        # F[s, :i] is row s of those columns.
        # Their product is column s of the current approximation A_hat, so
        # after the subtraction g is column s of the residual A - A_hat.
        # (In the paper's 1-based notation this is F(:, 1:i-1) F(s, 1:i-1)*.)
        g = g - F[:, :i] @ F[s, :i]

        # g[s] is the residual diagonal entry at the pivot itself, i.e. how
        # much new information column s brings. If it is (numerically) zero,
        # column s adds nothing new. That can only happen with the uniform
        # rule, which may pick an exact duplicate of a point it has already
        # chosen (the Letter dataset has many duplicates). Greedy and
        # RPCholesky never pick a point with d[s] = 0.
        # We skip such a column: it counts as a wasted column (we still paid
        # for evaluating it), F[:, i] stays zero, and we move on. This matches
        # the paper's uniform sampler, which uses k columns no matter what.
        if g[s] <= tol:
            continue

        # Step 4: scale the residual column and store it as column i of F.
        # Dividing by sqrt(g[s]) is one step of Cholesky elimination: it makes
        # F[:, i] @ F[:, i].T exactly the part of A this pivot accounts for.
        F[:, i] = g / np.sqrt(g[s])

        # Step 5: update the residual diagonal (eq. 2.4).
        # Adding F[:, i] to the approximation captures F[j, i]**2 more of
        # each diagonal entry, so we subtract that from d. This keeps d up to
        # date without ever forming the N x N matrix A - A_hat.
        # np.maximum(..., 0.0) replaces any tiny negative values (rounding
        # error) with 0. Exactly, d can never be negative because A - A_hat
        # is psd, and a negative entry would break the RPCholesky
        # probabilities.
        d = np.maximum(d - F[:, i] ** 2, 0.0)

        # Record that pivot s was used.
        S.append(s)

    return F, S, entries


def relative_trace_error(diag, F):
    """The error measure used throughout the project:

        tr(A - A_hat) / tr(A)

    tr(A) is the sum of A's diagonal entries, and tr(A_hat) = tr(F @ F.T) is
    the sum of the squares of all entries of F. So we never need to form the
    N x N matrices A or A_hat."""
    trace_A = diag.sum()
    trace_A_hat = np.sum(F ** 2)
    return (trace_A - trace_A_hat) / trace_A


# ===========================================================================
# QUICK CHECKS
# This part runs only when the file is run directly ("python RPCholesky.py"),
# not when another script imports these functions.
# ===========================================================================
if __name__ == "__main__":
    rng = np.random.default_rng(0)       # fixed seed: the same output each run

    # ---- Check 1: the 3x3 example worked out by hand ----
    # With pivot 1 (index 0 in Python), the residual is diag(0, 1, 2),
    # so the trace error should be exactly 3.
    A = np.array([[4.0, 2.0, 2.0],
                  [2.0, 2.0, 1.0],
                  [2.0, 1.0, 3.0]])

    def get_col_3x3(j):
        return A[:, j]

    F, S, _ = pivoted_cholesky(get_col_3x3, np.diag(A).copy(), 1, greedy_rule)
    print("3x3 example: pivot", S, "trace error", np.trace(A - F @ F.T))   # expect [0], 3.0

    # ---- Check 2: F @ F.T should equal the Nystrom formula ----
    # The Nystrom approximation from pivot set S is
    #     A(:, S) A(S, S)^+ A(S, :)      (^+ = pseudoinverse)
    # Pivoted Cholesky should produce exactly this matrix, up to rounding
    # error, for every pivot rule.
    X = rng.standard_normal((500, 2))                   # 500 random points in 2D
    sq = np.sum(X ** 2, axis=1)                         # squared length of each point
    # Squared distances: ||x_i - x_j||^2 = ||x_i||^2 + ||x_j||^2 - 2 x_i . x_j
    sq_dist = sq[:, None] + sq[None, :] - 2 * X @ X.T
    K = np.exp(-sq_dist / (2 * 1.0 ** 2))               # Gaussian kernel matrix, sigma = 1

    def get_col_K(j):
        return K[:, j]

    for rule in (greedy_rule, uniform_rule, rpcholesky_rule):
        F, S, entries = pivoted_cholesky(get_col_K, np.diag(K).copy(), 20, rule, rng)
        nystrom = K[:, S] @ np.linalg.pinv(K[np.ix_(S, S)]) @ K[S, :]
        max_difference = np.abs(F @ F.T - nystrom).max()
        print(f"{rule.__name__:16s} max|FF^T - Nystrom| = {max_difference:.1e}"
              f"   rel. trace err = {relative_trace_error(np.diag(K), F):.2e}"
              f"   entries = {entries}")