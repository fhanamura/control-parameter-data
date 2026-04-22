# from thewalrus.symplectic import sympmat, xpxp_to_xxpp
import numpy as np
import scipy as sp
from mrmustard.lab import (
    State,
    Vacuum,
    Sgate,
    Dgate,
    Rgate,
    Ggate,
    Gaussian,
    Fock,
)  # v0.7.3
from cparam_utils import (
    bloch_messaiah,
    solve_cubic,
    williamson_decomp,
    damping_state,
    copy_state,
    find_all_roots,
    cayley_trans,
    matrix_to_latex,
)


def fock_psi(x, n):
    return (
        sp.special.eval_hermite(n, x)
        * np.exp(-(x**2) / 2)
        / np.sqrt(sp.special.factorial(n) * 2**n)
    )


def fock_psi_diff(x, n):
    return -x * fock_psi(x, n) + np.sqrt(2 * n) * fock_psi(x, n - 1)


def hermite_disp_squeeze(n, d, k, x):  # Hn(kx-d)
    return fock_psi(k * x - d, n) / np.sqrt(k)


def hermite_disp_squeeze_diff(n, d, k, x):  # d/dx Hn(kx-d)
    return k * fock_psi_diff(k * x - d, n) / np.sqrt(k)


def potential_disp_squeeze(n, d, k, x):  # pn(kx-d)
    return k**2 * (k * x - d) ** 2 - k**2 * (2 * n + 1)


def potential_disp_squeeze_diff(n, d, k, x):  # d/dx pn(kx-d)
    return 2 * k**3 * (k * x - d)


def squeeze_matching(n, d, p):  # k s.t pn(0)=pn'(0) when d is fixed
    k2 = p / potential_disp_squeeze(n, d, 1, 0)
    if k2 > 0:
        k = np.sqrt(k2)
    else:
        k = np.nan
    return k


def calc_fit_kd(n, npp, d):
    a = (2 * n + 1 - d**2) / (2 * npp + 1)  # x^3-ax^2-b=0
    b = d**2 / (2 * npp + 1)
    k = np.sqrt(solve_cubic(a, b))
    dp = d / k**3
    return k, dp


def fock_mean(n, c0inv, b):
    xmax_fock = np.sqrt(2 * n + 1) * 2
    xmin_fock = -xmax_fock
    xmax = xmax_fock
    xmin = xmin_fock
    if xmax < xmin:
        xmax = 3
        xmin = -3
    xs = np.linspace(xmin, xmax, 100)
    psi = hermite_disp_squeeze(n, 0, 1, xs)
    psi *= np.exp(-c0inv / 2 * xs**2 + b * xs)
    return np.sum(psi**2 * xs) / np.sum(psi**2)


def cond_state(s, ns):
    return s << Fock(ns, modes=[i for i in s.modes[1:]])


def fock_approximation(n, npp, k, b, c0inv):
    d = b / c0inv
    d_norm = d
    psi0s = sp.special.roots_hermite(n)[0]
    edge_zero = psi0s[-1]
    turning_point = np.sqrt(2 * n + 1)

    if np.abs(d_norm) > edge_zero:
        if np.abs(d_norm) > turning_point:
            kp, dp = calc_fit_kd(n, npp, d_norm)
        else:
            kp, dp = calc_fit_kd(n, npp, turning_point * np.sign(d_norm))
            dp += kp * (d_norm - turning_point * np.sign(d_norm))
        if d_norm < 0:
            wf_sgn = 1
        else:
            wf_sgn = 1 if (n - npp) % 2 == 0 else -1
    else:
        p0 = hermite_disp_squeeze(n, d_norm, 1, 0)  # Hn(0)
        pd0 = hermite_disp_squeeze_diff(n, d_norm, 1, 0)  # Hn'(0)
        poten_0 = potential_disp_squeeze(n, d_norm, 1, 0)  # p(0)

        def wf_diff(dp):  # d'->(k',d')-> (p(0),p'(0))×(pt(0),pt'(0))
            kp = squeeze_matching(npp, dp, poten_0)  # k'

            pp = hermite_disp_squeeze(npp, dp, kp, 0)
            pdp = hermite_disp_squeeze_diff(npp, dp, kp, 0)
            return p0 * pdp - pp * pd0

        step = 0.1 / (2 * n + 1)
        # print("n",n)
        dps = np.array(find_all_roots(wf_diff, -np.sqrt(2 * n), np.sqrt(2 * n), step))
        kps = np.array(
            [squeeze_matching(npp, d, poten_0) for d in dps]
        )  # (k',d') s.t. initial condition matches at x=0

        poten_diff0 = potential_disp_squeeze_diff(n, d_norm, 1, 0)
        poten_diffp = potential_disp_squeeze_diff(npp, dps, kps, 0)
        opt_ind = np.nanargmin(np.abs(poten_diff0 - poten_diffp))
        kp = kps[opt_ind]
        dp = dps[opt_ind]
        pp = hermite_disp_squeeze(npp, dp, kp, 0)
        pdp = hermite_disp_squeeze_diff(npp, dp, kp, 0)
        wf_sgn = 1 if (p0 * pp + pd0 * pdp > 0) else -1
    return dp, kp * k, wf_sgn


def fock_approximation_with_variable_center(n, npp, k, b, c0inv):
    d0 = fock_mean(n, c0inv, b)
    # print("fock_mean", d0)
    d_new, k_new, wf_sgn = fock_approximation(n, npp, k, d0 * c0inv, c0inv)
    # print(d_new, k_new)
    return d_new + (b / c0inv - d0) * k_new, k_new, wf_sgn


class SingleModeGaussianMap:
    def __init__(self, P, Q, R, alpha, beta):
        self.P = P
        self.Q = Q
        self.R = R
        self.alpha = alpha
        self.beta = beta

    @staticmethod
    def damping(a):
        P = np.diag([a] * 2)
        Q = np.diag([a] * 2)
        R = np.diag([np.sqrt(a**2 - 1)] * 2)
        if a < 0:
            R *= -1
        alpha = np.zeros(2)
        beta = np.zeros(2)
        return SingleModeGaussianMap(P, Q, R, alpha, beta)

    @staticmethod
    def from_state(state):
        cov = state.cov
        means = state.means
        ind_s = [0, 2]
        ind_i = [1, 3]
        Z = np.diag([1, -1])
        P = Z @ cov[ind_s][:, ind_s] @ Z
        Q = cov[ind_i][:, ind_i]
        R = cov[ind_i][:, ind_s] @ Z
        alpha = Z @ means[ind_s]
        beta = means[ind_i]
        return SingleModeGaussianMap(P, Q, R, alpha, beta)

    def __mul__(self, other):
        if isinstance(other, SingleModeGaussianMap):
            P, Q, R, alpha, beta = self.P, self.Q, self.R, self.alpha, self.beta
            P2, Q2, R2, alpha2, beta2 = (
                other.P,
                other.Q,
                other.R,
                other.alpha,
                other.beta,
            )
            PQinv = np.linalg.inv(P2 + Q)
            P_new = P - R.T @ PQinv @ R
            Q_new = Q2 - R2.T @ PQinv @ R2
            R_new = R2.T @ PQinv @ R
            alpha_new = R.T @ PQinv @ (alpha2 - beta) + alpha
            beta_new = R2.T @ PQinv @ (beta - alpha2) + beta2
            return SingleModeGaussianMap(P_new, Q_new, R_new, alpha_new, beta_new)
        elif isinstance(other, SingleModeUnitary):
            Uinv = other.inv()
            S_sqz, dvec = Uinv.to_mat_vec()
            P_new = self.P
            Q_new = S_sqz @ self.Q @ S_sqz
            R_new = self.R @ S_sqz
            alpha_new = self.alpha
            beta_new = S_sqz @ self.beta + dvec
            return SingleModeGaussianMap(P_new, Q_new, R_new, alpha_new, beta_new)

    def transpose(self):
        P = self.Q
        Q = self.P
        R = self.R.T
        alpha = self.beta
        beta = self.alpha
        return SingleModeGaussianMap(P, Q, R, alpha, beta)

    def rot(self, theta):
        c = np.cos(theta)
        s = np.sin(theta)
        O = np.array([[c, -s], [s, c]])
        # print("O",O)
        P, Q, R, alpha, beta = self.P, self.Q, self.R, self.alpha, self.beta
        P_new = P
        Q_new = O.T @ Q @ O
        R_new = O.T @ R
        alpha_new = alpha
        beta_new = O.T @ beta
        return SingleModeGaussianMap(P_new, Q_new, R_new, alpha_new, beta_new)

    def __str__(self):
        members = "\n".join([f"{key}={value}" for key, value in vars(self).items()])
        return members

    def _repr_pretty_(self, p, cycle):
        p.text(self.__str__())


class SingleModeUnitary:
    def __init__(self, k, dx, dp):
        self.k = k
        self.dx = dx
        self.dp = dp

    def __mul__(self, other):
        k_new = self.k * other.k
        dx_new = self.dx + self.k * other.dx
        dp_new = self.dp + 1 / self.k * other.dp
        return SingleModeUnitary(k_new, dx_new, dp_new)

    def inv(self):
        k_new = 1 / self.k
        dx_new = -self.dx / self.k
        dp_new = -self.dp * self.k
        return SingleModeUnitary(k_new, dx_new, dp_new)

    def __str__(self):
        return str(self.k) + ", " + str(self.dx) + ", " + str(self.dp)

    def _repr_pretty_(self, p, cycle):
        p.text(self.__str__())

    def to_gate(self, mode):
        return (
            Sgate(r=-np.log(self.k))[mode] >> Dgate(x=self.dx / 2, y=self.dp / 2)[mode]
        )

    def to_mat_vec(self):
        return np.diag([self.k, 1 / self.k]), np.array([self.dx, self.dp])


class Cparam:
    def __init__(self, C, beta):
        self.k = C.shape[0] // 2
        self.C = C
        if beta is None:
            self.beta = np.zeros(self.k * 2)
        else:
            self.beta = beta

    def williamson_decomp(self):
        return williamson_decomp(self.C)

    def cayley_trans(self):
        I = np.eye(self.k * 2)
        Ct = np.linalg.solve(self.C + I, self.C - I)
        betat = np.linalg.solve(self.C + I, self.beta)
        return Ct, betat

    @staticmethod
    def cayley_trans_inv(Ct, betat):
        I = np.eye(Ct.shape[0])
        C = np.linalg.solve(I - Ct, I + Ct)
        beta = (C + I) @ betat
        return Cparam(C, beta)

    def idler_state(self):
        return State(self.C, self.beta)

    def gauss_state(self, particle=False):
        d, S = self.williamson_decomp()
        d0 = d[0]
        state = damping_state(d0) & Vacuum(self.k - 1)
        state = state >> Ggate(self.k - 1, S)[list(range(1, self.k + 1))]
        beta_x, beta_p = self.beta[: self.k], self.beta[self.k :]
        state = state >> Dgate(beta_x / 2, beta_p / 2)[list(range(1, self.k + 1))]
        if particle:
            state0 = copy_state(state)
            state0 = state0 << Vacuum(self.k)[list(range(1, self.k + 1))]
            v = state0.cov
            mu = state0.means
            p, O = np.linalg.eigh(v)
            theta = np.arctan2(O[0, 1], O[0, 0])
            sqz = p[0] / p[1]
            state = state >> Dgate(-mu / 2)[0]
            state = state >> Rgate(-theta)[0] >> Sgate(r=np.log(sqz) / 4)[0]
        return state

    def bloch_messaiah_all(self):
        G = self.gauss_state(True)
        C = G.cov
        beta = G.means
        V, O = bloch_messaiah(C)
        return 10 * np.log10(V), O, beta

    def gauss_state_all(self):
        return Gaussian(self.C, self.beta)

    def nongauss_state(self, ns, particle=False):
        g = self.gauss_state(particle)
        return cond_state(g, ns)

    def prob(self, ns):
        return (
            self.gauss_state(True) << Fock(ns, modes=list(range(1, len(ns) + 1)))
        ).probability

    def damping(self, t):
        t_cayley = cayley_trans(t)
        return self.damping_cayley(t_cayley)

    def damping_cayley(self, t_cayley):
        t2 = np.concatenate([t_cayley, t_cayley])
        sqrtT_cayley = np.sqrt(np.diag(t2))
        Ct, betat = self.cayley_trans()
        Ctp = sqrtT_cayley @ Ct @ sqrtT_cayley
        betatp = sqrtT_cayley @ betat
        return Cparam.cayley_trans_inv(Ctp, betatp)

    def apply_map(self, map, m):
        Cmm, Cmr, Crr, betam, betar = self.get_block_matrices(m)
        P, Q, R, alpha, beta = map.P, map.Q, map.R, map.alpha, map.beta
        CQinv = np.linalg.inv(Cmm + Q)
        Cmm_new = P - R.T @ CQinv @ R
        Cmr_new = R.T @ CQinv @ Cmr
        Crr_new = Crr - Cmr.T @ CQinv @ Cmr
        betam_new = R.T @ CQinv @ (betam - beta) + alpha
        betar_new = Cmr.T @ CQinv @ (beta - betam) + betar
        return Cparam.set_block_matrices(
            Cmm_new, Cmr_new, Crr_new, betam_new, betar_new, m
        )

    @staticmethod
    def from_state(state):
        C = state.get_modes(state.modes[1:]).cov
        beta = state.get_modes(state.modes[1:]).means
        return Cparam(C, beta)

    @staticmethod
    def from_state_pure(state):
        return Cparam.from_state(Vacuum(1) & state)

    def __str__(self):
        return str(self.C) + "\n" + str(self.beta)

    def _repr_pretty_(self, p, cycle):
        p.text(self.__str__())

    def get_block_matrices(self, m):
        k = self.k
        C, beta = self.C, self.beta
        ind_m = [m, k + m]
        ind_r = [i for i in range(2 * k) if i != m and i != k + m]
        Cmm = C[ind_m][:, ind_m]
        Cmr = C[ind_m][:, ind_r]
        Crr = C[ind_r][:, ind_r]
        betam = beta[ind_m]
        betar = beta[ind_r]
        return Cmm, Cmr, Crr, betam, betar

    @staticmethod
    def set_block_matrices(Cmm, Cmr, Crr, betam, betar, m):
        k = (Cmm.shape[0] + Crr.shape[0]) // 2
        C = np.zeros((2 * k, 2 * k))
        beta = np.zeros(2 * k)
        ind_m = [m, k + m]
        ind_r = [i for i in range(2 * k) if i != m and i != k + m]
        C[np.ix_(ind_m, ind_m)] = Cmm
        C[np.ix_(ind_m, ind_r)] = Cmr
        C[np.ix_(ind_r, ind_m)] = Cmr.T
        C[np.ix_(ind_r, ind_r)] = Crr
        beta[ind_m] = betam
        beta[ind_r] = betar
        return Cparam(C, beta)

    def to_gps_param(self, m=0):
        Cmm, _, _, betam, _ = self.get_block_matrices(m)
        return GPSparam(Cmm[0, 0], Cmm[1, 1], betam[0], betam[1])

    def to_latex(self):
        return (
            "C="
            + matrix_to_latex(self.C, 2)
            + ",\\bm{\\beta}="
            + matrix_to_latex(self.beta[:, np.newaxis], 2)
        )

    def cont_params(self, m):
        g_p = self.to_gps_param(m)
        return g_p.s0(), g_p.delta0()

    def invariant_cont_params(self, m):
        modes = [x for x in range(self.k) if x != m]
        g_p = Cparam.from_state_pure(
            self.idler_state() << Vacuum(self.k - 1)[modes]
        ).to_gps_param()
        return g_p.s0(), g_p.delta0()


class GPSparam(Cparam):
    def __init__(self, c, d, bx=0, bp=0):
        self.c = c
        self.d = d
        self.bx = bx
        self.bp = bp
        C = np.diag([c, d])
        beta = np.array([bx, bp])
        super().__init__(C, beta)

    def c0inv(self):
        return (self.d - self.c) / (self.c * self.d - 1)

    def c0(self):
        return 1 / self.c0inv()

    def s0(self):
        return self.c0inv()

    def delta0(self):
        return -1j * self.beta0() * self.c0inv()

    def min_n(self, n):
        c0inv = self.c0inv()
        n_new = int(np.ceil(((2 * n + 1) / c0inv - 1) / 2))
        # if (n-npp)%2==1:
        #     npp+=1
        n_new = np.min([n, n_new])
        return n_new

    def eta(self):
        c = self.c
        d = self.d
        return ((c + 1) * (d + 1)) / (c * d - 1)

    def symplectic_eig(self):
        return np.sqrt(self.c * self.d)

    def beta_factors(self):
        c0inv = self.c0inv()
        eta = self.eta()
        return np.array(
            [
                1 / np.sqrt(eta) + (np.sqrt(eta) - 1 / np.sqrt(eta)) / c0inv,
                1 / np.sqrt(eta) - (np.sqrt(eta) - 1 / np.sqrt(eta)) / c0inv,
            ]
        )

    def beta0(self):
        return self.beta_factors() * self.beta / 2  # hbar=1/2

    def beta_wave_form(self):
        beta0x, beta0p = self.beta0()
        c0inv = self.c0inv()
        return GPSparam.beta_fock_to_wave(c0inv, beta0x, beta0p)

    def std_param(self):
        return self.c0inv(), self.beta0()

    def beta_from_beta0(self, beta0):
        return beta0 / self.beta_factors() * 2  # hbar=2

    def idler_squeeze(self):
        return (self.d / self.c) ** (1 / 4)

    @staticmethod
    def beta_fock_to_wave(c0inv, beta0x, beta0p):
        bx = c0inv / (np.sqrt(2)) * np.sqrt(1 + c0inv) * beta0x  # hbar=1
        bp = c0inv / (np.sqrt(2)) * np.sqrt(1 / (1 + c0inv)) * beta0p
        return np.array([bx, bp])

    @staticmethod
    def beta_wave_to_fock(c0inv, betax_w, betap_w):
        bx0 = np.sqrt(2) / c0inv * np.sqrt(1 / (1 + c0inv)) * betax_w  # hbar=1
        bp0 = np.sqrt(2) / c0inv * np.sqrt(1 + c0inv) * betap_w
        return np.array([bx0, bp0])

    def idler_unitary(self):
        k = self.idler_squeeze()
        return SingleModeUnitary(1 / k, self.bx, self.bp)

    ## thermal_form, fock_form, wave_form
    def signal_op_thermal_to_fock(self):
        ki = self.idler_squeeze()
        lamb = np.sqrt(self.c * self.d)
        damp = np.sqrt((lamb + 1) / (lamb - 1))
        tanhr = (1 - ki**2) / (1 + ki**2)
        tanhr_new = -tanhr / damp**2
        ks = np.sqrt((1 + tanhr_new) / (1 - tanhr_new))
        eta = self.eta()
        disp = self.beta / np.sqrt(eta)  # hbar=2
        return SingleModeUnitary(1 / ks, disp[0], -disp[1])

    def signal_op_wave_to_fock(self):
        c0inv = self.c0inv()
        ks = np.sqrt(c0inv + 1)
        b0x, b0p = self.beta0()
        dispx = c0inv * b0x  # hbar=2
        dispp = c0inv * b0p
        return SingleModeUnitary(ks, -dispx, -dispp)

    def signal_op_thermal_to_wave(self):
        return self.signal_op_wave_to_fock().inv() * self.signal_op_thermal_to_fock()

    def unitary_change_op(self, c0inv_new, bx0_new, bp0_new):
        c, d = self.c, self.d
        bx, bp = self.bx, self.bp
        a = c * d
        c_new = (
            1 / 2 * (np.sqrt(((a - 1) * c0inv_new) ** 2 + 4 * a) - (a - 1) * c0inv_new)
        )
        k = c_new / c
        d_new = d / k
        gpsparamp = GPSparam(c_new, d_new)
        beta0_new = np.array([bx0_new, bp0_new])
        beta_new = gpsparamp.beta_from_beta0(beta0_new)
        bx_new = bx * np.sqrt(k)
        bp_new = bp / np.sqrt(k)
        dispx = beta_new[0] - bx_new
        dispp = beta_new[1] - bp_new
        return SingleModeUnitary(np.sqrt(k), dispx, dispp)  # hbar=2

    def unitary_change(self, c0inv_new, bx0_new, bp0_new):
        return self.apply_unitary(self.unitary_change_op(c0inv_new, bx0_new, bp0_new))

    def apply_unitary(self, U):
        return GPSparam(
            U.k**2 * self.c,
            1 / U.k**2 * self.d,
            U.k * self.bx + U.dx,
            1 / U.k * self.bp + U.dp,
        )

    def apply_map(self, map, m=0):
        return super().apply_map(map, 0).to_gps_param()


class CparamOptimizer:
    def maximize_probability(self, cparam, ns, gs_param=None, init_t=None, tol=1e-3):
        if gs_param is None:
            gs_param = Cparam.from_state_pure(cparam.gauss_state(True))
        if init_t is None:
            init_t = np.ones(cparam.k) * 0.5

        def f_prob_damp(t):
            try:
                print(f"{t=}")
                Cp = cparam.damping_cayley(t)
                print(f"{Cp.C=}")
                print(f"{Cp.beta=}")
                min_eig = np.min(np.linalg.eigvalsh(Cp.C))
                if min_eig < 0:
                    return 1e-100
                print(f"{min_eig=}")
                print(f"{ns=}")
                prob = Cp.prob(ns)
                print(f"{prob=}")
                print(t, prob, min_eig)

            except Exception as e:
                print(f"error in damping: {e}")
                return 1e-100
            return prob

        print("Optimizing probability...")
        res = sp.optimize.minimize(
            lambda t: -np.log(f_prob_damp(t)),
            x0=init_t,
            tol=tol,
            options={"disp": True},
        )
        c_opt = cparam.damping_cayley(res.x)
        gs_new = gs_param.damping_cayley(np.concatenate([[1], res.x]))
        return c_opt, gs_new

    def reduce_photon_number(
        self, cparam, ns, ns_new=None, gs_param=None, calc_mean=True
    ):
        ns_new_final = np.zeros(cparam.k, dtype=int)
        cparam_new = cparam
        if gs_param is None:
            gs = cparam.gauss_state(particle=True)
            gs_param = Cparam.from_state_pure(gs)
        for m in range(cparam.k):
            Cmm, _, _, betam, _ = cparam_new.get_block_matrices(m)
            print(f"c{m}", Cmm)
            ## rot
            _, O = np.linalg.eigh(Cmm)
            theta = np.arctan2(O[0, 1], O[0, 0])
            sint = np.sin(theta)
            cost = np.cos(theta)
            O = np.array([[cost, -sint], [sint, cost]])
            Cmm = O.T @ Cmm @ O
            betam = O.T @ betam

            ## Calculates the new c-parameter
            c, d = Cmm[0, 0], Cmm[1, 1]
            bx, bp = betam
            gps_param = GPSparam(c, d, bx, bp)
            c0inv = gps_param.c0inv()
            bx_w, bp_w = gps_param.beta_wave_form()
            n = ns[m]
            if ns_new is None:
                n_new = gps_param.min_n(n)
            else:
                n_new = ns_new[m]
            ns_new_final[m] = n_new
            if n_new < n:
                d0 = bx_w / c0inv
                if calc_mean:
                    d_new, k_new, _ = fock_approximation_with_variable_center(
                        n, n_new, 1, bx_w, c0inv
                    )  # hbar=1
                else:
                    d_new, k_new, _ = fock_approximation(
                        n, n_new, 1, bx_w, c0inv
                    )  # hbar=1
                c0inv_new = c0inv / k_new**2
                bx_w_new = d_new * c0inv_new
                bp_w_new = bp_w * k_new
                bx0_new, bp0_new = GPSparam.beta_wave_to_fock(
                    c0inv_new, bx_w_new, bp_w_new
                )
                gps_param_new = gps_param.unitary_change(c0inv_new, bx0_new, bp0_new)
                fix_op = SingleModeUnitary(
                    1 / k_new, -(-d0 + d_new / k_new) * np.sqrt(2), 0
                )
                signal_op = (
                    gps_param.signal_op_thermal_to_wave().inv()
                    * fix_op
                    * gps_param_new.signal_op_thermal_to_wave()
                )
                gps_gaussian_new = gps_param_new.gauss_state() >> signal_op.to_gate(0)
                U_idler = gps_param.idler_unitary()
                # print("Uidler",U_idler)
                symp_eig = gps_param.symplectic_eig()
                all_op = (
                    SingleModeGaussianMap.from_state(gps_gaussian_new).transpose()
                    * SingleModeGaussianMap.damping(-symp_eig)
                    * U_idler.inv()
                )

                all_op = all_op.rot(-theta)
                cparam_new = cparam_new.apply_map(all_op, m)
                gs_param = gs_param.apply_map(all_op, m + 1)
        return cparam_new, ns_new_final, gs_param

    def optimize_all(self, cparam, ns, ns_new=None):
        cparam_reduced, ns_reduced = self.reduce_photon_number(cparam, ns, ns_new)
        print("reduce_photon_number done.")
        cparam_max_prob = self.maximize_probability(cparam_reduced, ns_reduced)
        print("maximize_probability done.")
        return cparam_max_prob, ns_reduced
