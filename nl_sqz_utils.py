import numpy as np
from scipy.optimize import minimize

from scipy.optimize import minimize_scalar


# --- Fock-basis quadratures (ħ = 1) ---
def fock_quadratures(N: int):
    """
    Return X, P in the N-dim Fock basis.
    X = (a + a†)/√2,  P = (a - a†)/(i√2)
    """
    a = np.zeros((N, N), dtype=np.complex128)
    a[np.arange(N - 1), np.arange(1, N)] = np.sqrt(np.arange(1, N, dtype=float))
    adag = a.conj().T
    X = (a + adag) / np.sqrt(2.0)
    P = (a - adag) / (1j * np.sqrt(2.0))
    return X, P


# --- Parity operator bias: eps * sgn * Π ---
def parity_operator(eps: float, N: int, sgn: int):
    """
    Π = diag(1, -1, 1, -1, ...)
    Adds a tiny bias to prefer even (sgn=+1) or odd (sgn=-1) parity.
    """
    parity = np.ones(N, dtype=np.float64)
    parity[1::2] = -1.0
    return (eps * float(sgn)) * np.diag(parity.astype(np.complex128))


# --- Slice operator (top-left ND×ND) ---
def slice_operator(O: np.ndarray, ND: int):
    return O[:ND, :ND]


# --- x2_squeezing_operator ---
def x2_squeezing_operator(aa: float, X: np.ndarray, sgn: int, eps: float = 1e-10):
    """
    pom = (X/aa)^2 - I   [i.e., (1/aa^2) * X^2 - I]
    O = pom^† pom + parity_operator(eps, ·, sgn)
    """
    N = X.shape[0]
    I = np.eye(N, dtype=np.complex128)
    X2 = X @ X
    pom = (X2 / (aa**2)) - I
    O = pom.conj().T @ pom
    O += parity_operator(eps, N, sgn)
    return O


# --- Main routine: checkX2Sqz_opt ---
def checkX2Sqz_opt(rho: np.ndarray, normalize: bool = True, sgn: int = +1):
    """
    Minimize xi(rr) = Re Tr[rho * slice( x2_squeezing_operator(10^(rr/10), X, sgn), ND )]
    over rr, with optional normalization of the initial guess via <X^2>.

    Parameters
    ----------
    rho : (ND, ND) complex ndarray   # density matrix in Fock basis (truncated)
    normalize : bool                 # if True, set rr0 from <X^2>
    sgn : int                        # +1 for even bias, -1 for odd bias

    Returns
    -------
    min_xi : float   # minimum value of xi(rr) achieved
    a_opt  : float   # optimal squeezing parameter a = 10^(rr_opt/10) that achieves min_xi
    """
    rho = np.asarray(rho, dtype=np.complex128)
    ND = rho.shape[0]

    # Build a sufficiently large X (to mimic xp_op(300)), but we only need ND×ND slice in the objective.
    N_big = max(300, ND)
    Xg, _ = fock_quadratures(N_big)

    # Initial guess rr0
    if normalize:
        X2 = Xg @ Xg
        X2_N = X2[:ND, :ND]
        X2_exp = float(np.real(np.trace(rho @ X2_N)))
        a0 = np.sqrt(X2_exp) if X2_exp > 0 else 1.0
        rr0 = 10.0 * np.log10(a0)
    else:
        rr0 = 0.0

    # Objective in terms of rr
    def objective(rr_scalar):
        rr = float(rr_scalar[0])  # minimize expects an array
        aa = 10.0 ** (rr / 10.0)
        O_full = x2_squeezing_operator(aa, Xg, sgn)
        O_N = slice_operator(O_full, ND)
        return float(np.real(np.trace(rho @ O_N)))

    res = minimize(objective, np.array([rr0]))
    rr_opt = float(res.x[0])
    a_opt = 10.0 ** (rr_opt / 10.0)
    min_xi = float(res.fun)

    return min_xi, a_opt


def cps_operator(lambda_, d, X, P):
    """
    O = pom^† pom,  with  pom = P*lambda - X^2/sqrt(2)/lambda^2 - d*I
    """
    N = X.shape[0]
    I = np.eye(N, dtype=np.complex128)
    X2 = X @ X
    pom = (P * lambda_) - (X2 / np.sqrt(2.0)) / (lambda_**2) - d * I
    return pom.conj().T @ pom


def checkNLS_opt(rho, X=None, P=None, verbose=False):
    """
    Minimize xi = Re Tr[rho * O(lambda, d)] over (lambda, d),
    where O = cps_operator(lambda, d, X, P).

    Parameters
    ----------
    rho : (N,N) complex ndarray (Fock basis, truncated)
    X,P : optional quadrature operators; if None, built for N = rho.shape[0]
    verbose : bool

    Returns
    -------
    min_xi : float
    lambda_opt : float
    d_opt : float
    """
    rho = np.asarray(rho, dtype=np.complex128)
    N = rho.shape[0]

    # Quadratures
    if X is None or P is None:
        X, P = fock_quadratures(N)

    # Moments for initial guess
    X2 = X @ X
    # P2 = P @ P
    X2_exp = float(np.real(np.trace(rho @ X2)))
    # P2_exp = float(np.real(np.trace(rho @ P2)))
    P_exp = float(np.real(np.trace(rho @ P)))

    lambda0 = ((X2_exp / P_exp) ** (1 / 3)).real if abs(P_exp) > 0 else 1.0
    if not np.isfinite(lambda0) or lambda0 == 0:
        lambda0 = 1.0
    d0 = (P_exp * lambda0) - (X2_exp / np.sqrt(2.0)) / (lambda0**2)
    print(lambda0, d0)
    x0 = np.array([lambda0, d0], dtype=float)

    # Objective (guard lambda ≈ 0 to avoid 1/lambda^2 blow-ups)
    def objective(params):
        lam, d = float(params[0]), float(params[1])
        if not np.isfinite(lam) or abs(lam) < 1e-12:
            return 1e12
        O = cps_operator(lam, d, X, P)
        return float(np.real(np.trace(rho @ O)))

    res = minimize(objective, x0)  # default method

    lam_opt, d_opt = map(float, res.x)
    min_xi = float(res.fun)

    if verbose:
        print(
            f"lambda0={lambda0:.6g}, d0={d0:.6g} -> "
            f"lambda={lam_opt:.6g}, d={d_opt:.6g}, xi={min_xi:.6g}"
        )

    return min_xi, lam_opt, d_opt


def _prep_eigen_reduction(N_big: int, rho: np.ndarray):
    ND = rho.shape[0]
    Xg, Pg = fock_quadratures(N_big)

    lx, UX = np.linalg.eigh(Xg)  # (N_big,), (N_big,N_big)
    lp, UP = np.linalg.eigh(Pg)

    UX_N = UX[:ND, :]  # (ND, N_big)
    UP_N = UP[:ND, :]  # (ND, N_big)

    # diag( UX_N^T* @ rho @ UX_N ) and diag( UP_N^T* @ rho @ UP_N )
    RX_diag = np.einsum("ip,ij,jp->p", UX_N.conj(), rho, UX_N).real
    RP_diag = np.einsum("ip,ij,jp->p", UP_N.conj(), rho, UP_N).real

    return lx, RX_diag, lp, RP_diag


def minimize_gkp_expectation(
    rho: np.ndarray, type_op: str, grid_size: int = 100, a_init: float | None = None
):
    """
    Minimize Re Tr[rho * O(a, 1/a)] over a > 0 using spectral reduction.
    Much faster than repeated matrix exponentials.
    """
    rho = np.asarray(rho, dtype=np.complex128)
    ND = rho.shape[0]
    N_big = max(grid_size, ND)

    # Precompute eigen spectra and diagonal weights for X and P terms
    lx, RX_diag, lp, RP_diag = _prep_eigen_reduction(N_big, rho)
    s_const = np.sqrt(np.pi / 2.0)

    typ = type_op.strip().lower()
    if typ not in {"cos sin", "sin sin", "sin cos", "cos cos"}:
        raise ValueError(
            "Invalid type_op. Use: 'cos sin', 'sin sin', 'sin cos', or 'cos cos'."
        )

    # Build fast objective in s = log(a) (so a = e^s, b = e^{-s})
    def objective_s(s):
        a = np.exp(s)
        b = 1.0 / a
        ax = a * s_const * lx  # shape (N_big,)
        bp = b * s_const * lp

        # Evaluate needed squares on eigenvalues WITHOUT building matrices
        if "cos" in typ.split()[0]:
            fx = np.cos(ax) ** 2
        else:
            fx = np.sin(ax) ** 2

        if "cos" in typ.split()[1]:
            fp = np.cos(bp) ** 2
        else:
            fp = np.sin(bp) ** 2

        # O = 2*( f(X) + g(P) ), and trace becomes weighted sums:
        # Tr[rho * O]_ND = 2*( Σ_i fx_i * RX_diag_i + Σ_i fp_i * RP_diag_i )
        return 2.0 * (np.dot(fx, RX_diag) + np.dot(fp, RP_diag))

    # Initial guess and 1D scalar minimization (Brent on an interval of s)
    s0 = (
        0.0
        if (a_init is None or not np.isfinite(a_init) or a_init <= 0)
        else float(np.log(a_init))
    )

    # In practice, a in [e^{-4}, e^{+4}] usually covers wide optima; adjust if needed
    bracket_lo, bracket_hi = s0 - 2.0, s0 + 2.0
    res = minimize_scalar(
        objective_s, bounds=(bracket_lo, bracket_hi), method="bounded"
    )

    s_opt = float(res.x)
    a_opt = float(np.exp(s_opt))
    b_opt = float(1.0 / a_opt)
    min_exp = float(res.fun)

    return min_exp, a_opt, b_opt
