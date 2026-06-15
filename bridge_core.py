"""bridge_core.py — owe#3b -> turbulence bridge, numerical engine.

Stochastically forced Orr-Sommerfeld-Squire at alpha=0 (plane Poiseuille),
real quadrature form, energy metric, Lyapunov closure, covariance whitening,
and the v5 slow-grain machinery (t, t', sep2, s2, valley, bisector, compass).
"""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov, eig, eigh, qr, svdvals, expm, solve
from scipy.optimize import minimize

# ---------------- Chebyshev machinery (Trefethen) ----------------

def cheb(N):
    if N == 0:
        return np.zeros((1, 1)), np.array([1.0])
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2.0, np.ones(N - 1), 2.0]) * (-1) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
    D = D - np.diag(D.sum(axis=1))
    return D, x


def clencurt(N):
    theta = np.pi * np.arange(N + 1) / N
    x = np.cos(theta)
    w = np.zeros(N + 1)
    v = np.ones(N - 1)
    if N % 2 == 0:
        w[0] = w[N] = 1.0 / (N ** 2 - 1)
        for k in range(1, N // 2):
            v -= 2.0 * np.cos(2 * k * theta[1:N]) / (4 * k * k - 1)
        v -= np.cos(N * theta[1:N]) / (N * N - 1)
    else:
        w[0] = w[N] = 1.0 / N ** 2
        for k in range(1, (N - 1) // 2 + 1):
            v -= 2.0 * np.cos(2 * k * theta[1:N]) / (4 * k * k - 1)
    w[1:N] = 2.0 * v / N
    return x, w

# ---------------- OSS at alpha = 0, real quadrature form ----------------

def build_oss(Re, beta, N):
    """Return dict with operators on interior points (size n=N-1 each block).

    State (v, eta) real quadrature pair; coupling +beta*U' (sign immaterial).
    A   : physical coordinates
    A_E : energy coordinates (kinetic-energy inner product -> Euclidean)
    """
    D, x = cheb(N)
    _, w = clencurt(N)
    D2 = D @ D
    D3 = D2 @ D
    D4 = D2 @ D2
    # clamped fourth derivative (Trefethen p40 trick)
    S = np.diag(np.r_[0.0, 1.0 / (1.0 - x[1:N] ** 2), 0.0])
    D4c = (np.diag(1.0 - x ** 2) @ D4 - 8.0 * np.diag(x) @ D3 - 12.0 * D2) @ S
    D4c = D4c[1:N, 1:N]
    D2i = D2[1:N, 1:N]
    xi = x[1:N]
    n = N - 1
    I = np.eye(n)
    k2 = beta ** 2

    Delta_i = D2i - k2 * I                      # Dirichlet Laplacian
    A_OS = (D4c - 2 * k2 * D2i + k2 * k2 * I) / Re
    L_OS = solve(Delta_i, A_OS)                 # Delta^{-1} (clamped biharmonic part)
    L_SQ = (D2i - k2 * I) / Re
    Up = -2.0 * xi                              # U = 1 - y^2  (Poiseuille)
    Cpl = beta * np.diag(Up)

    A = np.zeros((2 * n, 2 * n))
    A[:n, :n] = L_OS
    A[n:, :n] = Cpl
    A[n:, n:] = L_SQ

    # energy metric: E ~ int (|Dv|^2 + k^2 v^2 + eta^2) dy  (constant dropped)
    Z = np.zeros((N + 1, n)); Z[1:N, :] = np.eye(n)
    W = np.diag(w)
    Mv = Z.T @ D.T @ W @ D @ Z + k2 * (Z.T @ W @ Z)
    Me = Z.T @ W @ Z
    Mv = 0.5 * (Mv + Mv.T); Me = 0.5 * (Me + Me.T)
    M = np.zeros((2 * n, 2 * n)); M[:n, :n] = Mv; M[n:, n:] = Me
    ew, V = eigh(M)
    F = V @ np.diag(np.sqrt(ew)) @ V.T
    Finv = V @ np.diag(1.0 / np.sqrt(ew)) @ V.T
    A_E = F @ A @ Finv

    return dict(A=A, A_E=A_E, F=F, Finv=Finv, D=D, x=x, xi=xi, n=n, N=N,
                Re=Re, beta=beta, L_OS=L_OS, L_SQ=L_SQ, Cpl=Cpl)

# ---------------- closure + whitening ----------------

def closure(A_E):
    """Stationary covariance for dx = A_E x dt + sqrt(2) dW (identity forcing
    in energy coordinates), and the covariance-whitened generator."""
    ntot = A_E.shape[0]
    C = solve_continuous_lyapunov(A_E, -2.0 * np.eye(ntot))
    C = 0.5 * (C + C.T)
    ew, V = eigh(C)
    Ch = V @ np.diag(np.sqrt(ew)) @ V.T
    Chi = V @ np.diag(1.0 / np.sqrt(ew)) @ V.T
    Lw = Chi @ A_E @ Ch
    return C, Ch, Chi, Lw

# ---------------- v5 slow-grain machinery ----------------

def F_defect(Aop, q):
    q = q / np.linalg.norm(q)
    a = Aop @ q; b = Aop.T @ q; s = q @ Aop @ q
    return a @ a + b @ b - 2.0 * s * s


def G_compass(Aop, q):
    q = q / np.linalg.norm(q)
    a = Aop @ q; b = Aop.T @ q
    return a @ a - b @ b


def slow_grain(Lw):
    """All v5 quantities for the slowest (largest-real) simple mode of Lw."""
    lam, vl, vr = eig(Lw, left=True, right=True)
    i = int(np.argmax(lam.real))
    lam2 = lam[i]
    assert abs(lam2.imag) < 1e-10 * max(1.0, abs(lam2.real)), "slow mode not real"
    lam2 = lam2.real
    psi = np.real(vr[:, i]); psi /= np.linalg.norm(psi)
    xi = np.real(vl[:, i]); xi /= np.linalg.norm(xi)
    if psi @ xi < 0:
        xi = -xi
    s2 = 1.0 / abs(psi @ xi)

    # Schur frame led by psi
    ntot = Lw.shape[0]
    Mat = np.zeros((ntot, ntot)); Mat[:, 0] = psi
    Mat[:, 1:] = np.random.default_rng(0).standard_normal((ntot, ntot - 1))
    Q, _ = qr(Mat)
    if Q[:, 0] @ psi < 0:
        Q[:, 0] *= -1
    T = Q.T @ Lw @ Q
    assert np.linalg.norm(T[1:, 0]) < 1e-8, "Schur frame failure"
    t = T[0, 1:].copy()
    Mc = T[1:, 1:]
    sep2 = svdvals(lam2 * np.eye(ntot - 1) - Mc).min()
    # Wilkinson bridge cross-check
    yv = np.linalg.solve((lam2 * np.eye(ntot - 1) - Mc).T, t)
    s2_check = np.sqrt(1.0 + yv @ yv)

    tn2 = F_defect(Lw, psi)        # = ||t||^2
    tpn2 = F_defect(Lw, xi)        # = ||t'||^2
    delta2 = np.sort(np.abs(lam.real - lam2))[1]   # eigenvalue gap

    return dict(lam2=lam2, psi=psi, xi=xi, s2=s2, s2_check=s2_check,
                sep2=sep2, t=t, tnorm2=tn2, tpnorm2=tpn2, delta2=delta2,
                spec=lam)


def arc_frame(g):
    """Orthonormal in-plane frame (psi, e2) with xi at theta_xi."""
    psi, xi = g['psi'], g['xi']
    c = psi @ xi
    e2 = xi - c * psi
    e2 /= np.linalg.norm(e2)
    theta_xi = np.arccos(np.clip(c, -1, 1))
    return e2, theta_xi


def valley(Lw, g, ntheta=721, span=1.4):
    e2, theta_xi = arc_frame(g)
    th = np.linspace(-0.2 * theta_xi, span * theta_xi, ntheta)
    Fv = np.empty(ntheta); Gv = np.empty(ntheta)
    for j, a in enumerate(th):
        q = np.cos(a) * g['psi'] + np.sin(a) * e2
        Fv[j] = F_defect(Lw, q)
        Gv[j] = G_compass(Lw, q)
    return th, Fv, Gv, theta_xi


def minimize_F(Lw, q0):
    """Riemannian minimization of F on the sphere, started at q0."""
    Sym = Lw.T @ Lw + Lw @ Lw.T

    def fun(q):
        nq = np.linalg.norm(q); u = q / nq
        a = Lw @ u; b = Lw.T @ u; s = u @ Lw @ u
        f = a @ a + b @ b - 2 * s * s
        gradu = 2 * Sym @ u - 4 * s * (Lw + Lw.T) @ u
        grad = (gradu - (u @ gradu) * u) / nq
        return f, grad

    res = minimize(fun, q0, jac=True, method='BFGS',
                   options=dict(gtol=1e-12, maxiter=2000))
    q = res.x / np.linalg.norm(res.x)
    return q, res.fun
