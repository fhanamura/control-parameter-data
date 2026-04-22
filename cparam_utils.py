from thewalrus.symplectic import sympmat, xpxp_to_xxpp
import numpy as np
import scipy as sp
from mrmustard.lab import (
    State,
    TMSV,
    Sgate,
    Dgate,
    Rgate,
)  # v0.7.3
from mrmustard import settings
import sympy as sy


def solve_cubic(a_n, b_n):  # solve x^3-ax^2-b=0
    if not hasattr(solve_cubic, "root_f"):
        a_s = sy.Symbol("a", positive=True)
        b_s = sy.Symbol("b", positive=True)
        x_s = sy.Symbol("x", real=True)
        all_roots = sy.solve(x_s**3 - a_s * x_s**2 - b_s, x_s)
        root_s = next(r for r in all_roots if sy.im(r).simplify() == 0)
        solve_cubic.root_f = sy.lambdify((a_s, b_s), root_s)
    result = np.real(solve_cubic.root_f(a_n + 0j, b_n + 0j))
    result = np.where(np.abs(a_n) < 1e-10, b_n ** (1 / 3), result)
    return result


def find_all_roots(f, xmin, xmax, delta):
    xs = np.arange(xmin, xmax, delta)
    fxs = [f(x) for x in xs]
    roots = []
    for i in range(len(xs) - 1):
        if fxs[i] * fxs[i + 1] < 0:
            roots.append(sp.optimize.bisect(f, xs[i], xs[i + 1]))
    return roots


def bloch_messaiah(C):
    V, O = np.linalg.eigh(C)
    return V, O


def d_to_D(d):
    return np.diag(np.concatenate([d, d]))


def williamson_decomp(V, treat_real=True):  # Returns (d,S) s.t. V = S d_to_D(d) S^T
    (n, m) = V.shape
    eps = 1e-10
    if n != m:
        raise ValueError("The input matrix is not square")
    diffn = np.linalg.norm(V - np.transpose(V))
    if diffn >= eps:
        raise ValueError("The input matrix is not symmetric")

    if n % 2 != 0:
        raise ValueError("The input matrix must have an even number of rows/columns")

    n = n // 2

    if treat_real:
        Vxx = V[:n, :n]
        Vxp = V[:n, n:]
        Vpp = V[n:, n:]
        if np.sum(np.abs(Vxp) ** 2) < eps:
            # Orthogonal diagonalization of Vxx and Vpp
            lambda_x, Ox = np.linalg.eigh(Vxx)  # Vxx = Ox @ diag(lambda_x) @ Ox.T

            sqrt_Lx = np.diag(np.sqrt(lambda_x))
            inv_sqrt_Lx = np.diag(1 / np.sqrt(lambda_x))

            M = (
                sqrt_Lx @ Ox.T @ Vpp @ Ox @ sqrt_Lx
            )  # A symmetric positive-definite matrix

            # Diagonalize M to get squared symplectic eigenvalues
            nu2, U = np.linalg.eigh(M)
            d = np.sqrt(nu2)  # Symplectic eigenvalues

            sqrt_Lambda = np.diag(np.sqrt(d))  # = diag(d^{1/2})
            inv_sqrt_Lambda = np.diag(1 / np.sqrt(d))  # = diag(d^{-1/2})

            # Construct the symplectic matrix
            Sx = Ox @ sqrt_Lx @ U @ inv_sqrt_Lambda
            Sp = Ox @ inv_sqrt_Lx @ U @ sqrt_Lambda

            # Combine into full 2n × 2n symplectic matrix
            S = np.block([[Sx, np.zeros_like(Sx)], [np.zeros_like(Sp), Sp]])
            sort_indices = np.argsort(d)[::-1]
            sort_indices_xp = np.concatenate([sort_indices, sort_indices + n])
            d = d[sort_indices]
            S = S[:, sort_indices_xp]
            return d, S

    omega = sympmat(n)

    Mm12 = sp.linalg.sqrtm(np.linalg.inv(V)).real
    r1 = Mm12 @ omega @ Mm12
    s1, K = sp.linalg.schur(r1)
    X = np.array([[0, 1], [1, 0]])
    I = np.identity(2)
    seq = []

    # In what follows I construct a permutation matrix p  so that the Schur matrix has
    # only positive elements above the diagonal
    # Also the Schur matrix uses the x_1,p_1, ..., x_n,p_n  ordering thus I use rotmat to
    # go to the ordering x_1, ..., x_n, p_1, ... , p_n

    for i in range(n):
        if s1[2 * i, 2 * i + 1] > 0:
            seq.append(I)
        else:
            seq.append(X)

    p = sp.linalg.block_diag(*seq)
    Kt = K @ p
    s1t = p @ s1 @ p
    dd = xpxp_to_xxpp(s1t)
    perm_indices = xpxp_to_xxpp(np.arange(2 * n))
    Ktt = Kt[:, perm_indices]
    d = np.array([1 / dd[i, i + n] for i in range(n)])
    Db = d_to_D(d)
    S = Mm12 @ Ktt @ sp.linalg.sqrtm(Db)
    sort_indices = np.argsort(d)[::-1]
    sort_indices_xp = np.concatenate([sort_indices, sort_indices + n])
    d = d[sort_indices]
    S = S[:, sort_indices_xp]
    return d, np.linalg.inv(S).T


## Example of matrix whose Williamson eigenvalues has a non-descending order.
## array([[ 0.63, -0.45,  0.  ,  0.  ],
##        [-0.45,  0.63,  0.  ,  0.  ],
##        [ 0.  ,  0.  ,  5.39, -0.  ],
##        [ 0.  ,  0.  , -0.  ,  5.39]])
def williamson_decomp_inv(d, S):
    return S @ d_to_D(d) @ S.T


def damping_state(t):
    return TMSV(r=np.arccosh(t) / 2)


def copy_state(state):
    return State(np.array(state.cov), np.array(state.means))


def cayley_trans(X):
    X = np.array(X)
    if len(X.shape) == 2:
        I = np.eye(X.shape[0])
        return np.linalg.solve(X + I, X - I)
    else:
        return (X - 1) / (X + 1)


def cayley_trans_inv(X):
    if len(X.shape) == 2:
        I = np.eye(X.shape[0])
        return np.linalg.solve(I - X, I + X)
    else:
        return (1 + X) / (1 - X)


def is_positive_definite(matrix):
    # Check if the matrix is square
    if matrix.shape[0] != matrix.shape[1]:
        return False

    # Check if the matrix is symmetric
    if not np.allclose(matrix, matrix.T):
        return False

    # Check if all eigenvalues are positive
    eigenvalues = np.linalg.eigvalsh(matrix)
    if np.all(eigenvalues > 0):
        return True
    else:
        return False


def dB_to_r(dB):
    return -0.5 * np.log(10 ** (-dB / 10))


def R_to_theta(R):
    return np.arccos(np.sqrt(R))


def x_mat(cutoff=settings.AUTOCUTOFF_MIN_CUTOFF):
    mat = np.zeros([cutoff] * 2)
    for i in range(cutoff - 1):
        mat[i, i + 1] = np.sqrt(i + 1)
        mat[i + 1, i] = np.sqrt(i + 1)
    return mat


def p_mat(cutoff=settings.AUTOCUTOFF_MIN_CUTOFF):
    mat = np.zeros([cutoff] * 2, dtype=complex)
    for i in range(cutoff - 1):
        mat[i, i + 1] = -1j * np.sqrt(i + 1)
        mat[i + 1, i] = 1j * np.sqrt(i + 1)
    return mat


def cov_and_means(state):
    dm = state.dm()
    xm = x_mat(dm.shape[0])
    pm = p_mat(dm.shape[0])
    xmean = np.real(np.trace(xm @ dm))
    pmean = np.real(np.trace(pm @ dm))
    x2mean = np.real(np.trace(xm @ xm @ dm))
    p2mean = np.real(np.trace(pm @ pm @ dm))
    xpmean = np.real(np.trace((xm @ pm + pm @ xm) / 2 @ dm))
    cov_mat = np.zeros((2, 2))
    cov_mat[0, 0] = x2mean - xmean**2
    cov_mat[1, 1] = p2mean - pmean**2
    cov_mat[1, 0] = cov_mat[0, 1] = xpmean - xmean * pmean
    return cov_mat, np.array([xmean, pmean])


from mrmustard.physics import fidelity, normalize


def standardize(state):
    C, m = cov_and_means(normalize(state))
    p, O = np.linalg.eigh(C)
    theta = np.arctan2(O[0, 1], O[0, 0])
    sqz = p[0] / p[1]
    state_new = state
    state_new = state_new >> Dgate(x=-m[0] / 2, y=-m[1] / 2)
    state_new = state_new >> Rgate(-theta)[0] >> Sgate(r=np.log(sqz) / 4)[0]
    return state_new


def maximize_global(func, bounds, n=30):
    xmin, xmax = bounds
    start_points = np.linspace(xmin, xmax, n)
    xs = []
    vals = []
    for x0 in start_points:
        opt_res = sp.optimize.minimize(lambda x: -func(x[0]), bounds=[bounds], x0=[x0])
        xs.append(opt_res.x)
        vals.append(func(opt_res.x))
    max_ind = np.argmax(vals)
    return xs[max_ind], vals[max_ind]


def put_probability(A, prob):
    if A.is_gaussian:
        A._norm = prob
        return A
    if A.is_mixed:
        return A.__class__(dm=A.dm() * prob)
    return A.__class__(ket=A.ket() * np.sqrt(prob))


def fidelity_with_gaussian(state1, state2):
    prob1 = state1.probability
    prob2 = state2.probability
    std_state1 = standardize(normalize(state1))
    std_state2 = standardize(normalize(state2))

    def fidelity_func(theta):
        state1_rot = std_state1 >> Rgate(theta)
        fid = fidelity(state1_rot, std_state2)
        # print(theta,fid)
        return fid

    opt_theta, fid = maximize_global(fidelity_func, bounds=(-np.pi, np.pi + 0.1))
    std_state1 = std_state1 >> Rgate(opt_theta)
    std_state1 = put_probability(std_state1, prob1)
    std_state2 = put_probability(std_state2, prob2)
    return std_state1, std_state2, fid


def matrix_to_latex(matrix, precision=3):
    format_str = f"{{:.{precision}f}}"
    latex_rows = []
    for row in matrix:
        formatted_row = []
        for x in row:
            formatted_number = format_str.format(x)
            if x >= 0:
                # Add a space before positive numbers to align with negative numbers
                formatted_number = f"\\phantom{{-}}{formatted_number}"
            formatted_row.append(formatted_number)
        latex_rows.append(" & ".join(formatted_row))

    latex_matrix = " \\\\\n".join(latex_rows)

    return f"\\begin{{bmatrix}}\n{latex_matrix}\n\\end{{bmatrix}}"
