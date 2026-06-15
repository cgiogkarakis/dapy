"""run_bridge.py — figures + time-series leg for the owe#3b turbulence bridge."""
import numpy as np, json, time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.linalg import expm, eigh, logm
from bridge_core import *

beta, N, Re0 = 2.0, 48, 1000.0
rng = np.random.default_rng(3)
t00 = time.time()

# ================= headline system =================
ops = build_oss(Re0, beta, N)
C, Ch, Chi, Lw = closure(ops['A_E'])
g = slow_grain(Lw)
e2, theta_xi = arc_frame(g)
th, Fv, Gv, _ = valley(Lw, g, ntheta=721)
i0 = int(np.argmin(Fv))
q0 = np.cos(th[i0]) * g['psi'] + np.sin(th[i0]) * e2
qstar, Fstar = minimize_F(Lw, q0)

# ================= time-series leg (P3) =================
dt, K = 0.05, 600_000
Phi = expm(Lw * dt)
Qd = np.eye(Lw.shape[0]) - Phi @ Phi.T
ew, V = eigh(0.5 * (Qd + Qd.T)); ew = np.clip(ew, 0, None)
Qh = V @ np.diag(np.sqrt(ew)) @ V.T
n2 = Lw.shape[0]
y = np.zeros(n2)
# burn-in
for _ in range(5000):
    y = Phi @ y + Qh @ rng.standard_normal(n2)
C0s = np.zeros((n2, n2)); C1s = np.zeros((n2, n2))
LAG = 20  # estimator lag Delta_est = LAG*dt = 1.0
CLs = np.zeros((n2, n2)); countL = 0
chunk = 20000; done = 0
while done < K:
    m = min(chunk, K - done)
    Y = np.empty((m + 1, n2)); Y[0] = y
    noise = rng.standard_normal((m, n2)) @ Qh.T
    for j in range(m):
        Y[j + 1] = Phi @ Y[j] + noise[j]
    C0s += Y[:-1].T @ Y[:-1]
    C1s += Y[1:].T @ Y[:-1]
    CLs += Y[LAG:].T @ Y[:-LAG]; countL += (m + 1 - LAG)
    y = Y[-1]; done += m
C0 = C0s / K; C1 = C1s / K; CL = CLs / countL
# symmetric re-whitening by estimated C0, then matrix log
ew, V = eigh(0.5 * (C0 + C0.T))
W0 = V @ np.diag(ew ** -0.5) @ V.T
Lhat = np.real(logm(W0 @ C1 @ W0)) / dt
raw_err = np.linalg.norm(Lhat - Lw) / np.linalg.norm(Lw)

# ---- rank-filtered one-lag estimator (DMD-style) ----
# Raw full-matrix G is bias-dominated: ||Lhat q||^2 accumulates estimator noise
# over the ~80 fast rows. Filter: keep the top-d singular subspace of the
# whitened lag-Delta propagator estimate, compress, then take the matrix log.
DeltaL = LAG * dt
PhiL = W0 @ CL @ W0                      # ~ e^{Lw * DeltaL} + noise
Us, Ss, Vts = np.linalg.svd(PhiL)
dRANK = 16
B = np.linalg.qr(np.concatenate([Us[:, :dRANK], Vts[:dRANK].T], axis=1))[0]
Ld_hat = np.real(logm(B.T @ PhiL @ B)) / DeltaL          # forward series
Ld_rev = np.real(logm(B.T @ PhiL.T @ B)) / DeltaL        # time-reversed series
PhiL_true = expm(Lw * DeltaL)
Ld_true = np.real(logm(B.T @ PhiL_true @ B)) / DeltaL    # same-basis, same-lag truth

def G_on_arc(Aop, basis=None):
    out = np.empty(th.size)
    for j, a in enumerate(th):
        q = np.cos(a) * g['psi'] + np.sin(a) * e2
        if basis is not None:
            q = basis.T @ q
        out[j] = G_compass(Aop, q)
    return out

Gv_full = np.array([G_compass(Lw, np.cos(a) * g['psi'] + np.sin(a) * e2) for a in th])
Gd_true = G_on_arc(Ld_true, B)
Ghat_f = G_on_arc(Ld_hat, B)
Ghat_r = G_on_arc(Ld_rev, B)
def zc(gg):
    msk = (th >= 0) & (th <= theta_xi)
    tt_, gg_ = th[msk], gg[msk]
    s = np.where(np.diff(np.sign(gg_)) != 0)[0]
    if s.size == 0:
        return float('nan')
    i = int(s[0])
    return float((tt_[i] - gg_[i] * (tt_[i + 1] - tt_[i]) / (gg_[i + 1] - gg_[i])) / theta_xi)

print("time-series leg done (%.1fs); raw ||Lhat-Lw||/||Lw|| = %.2f (bias-dominated)"
      % (time.time() - t00, raw_err))
print("rank-%d filter: plane overlap (psi,e2) = (%.4f, %.4f)"
      % (dRANK, np.linalg.norm(B.T @ g['psi']), np.linalg.norm(B.T @ e2)))
print("G zero crossings (theta/theta_xi): true full %.3f | true rank-d %.3f | data fwd %.3f"
      % (zc(Gv_full), zc(Gd_true), zc(Ghat_f)))
print("endpoint ratios: Ghat(psi)/G(psi) = %.3f ; Ghat(xi)/G(xi) = %.3f ; reversal flip exact: %s"
      % (Ghat_f[np.argmin(np.abs(th))] / Gv_full[np.argmin(np.abs(th))],
         Ghat_f[np.argmin(np.abs(th - theta_xi))] / Gv_full[np.argmin(np.abs(th - theta_xi))],
         np.allclose(Ghat_r, -Ghat_f)))

# ================= multi-beta 'simulated turbulence' =================
def physical_fields(ops, xE_c, xE_s, zgrid):
    """Reconstruct (u,v,w)(y,z) from two quadrature samples in energy coords."""
    n = ops['n']; D = ops['D']; N = ops['N']; b = ops['beta']
    xc = ops['Finv'] @ xE_c   # (v_c, eta_s) physical
    xs = ops['Finv'] @ xE_s   # second quadrature; eta sign flip for (v_s, eta_c)
    v_c, eta_s = xc[:n], xc[n:]
    v_s, eta_c = xs[:n], -xs[n:]
    pad = lambda f: np.r_[0.0, f, 0.0]
    Dv_c = (D @ pad(v_c))[1:N]; Dv_s = (D @ pad(v_s))[1:N]
    cz, sz = np.cos(b * zgrid), np.sin(b * zgrid)
    u = np.outer(-eta_s / b, cz) + np.outer(eta_c / b, sz)
    v = np.outer(v_c, cz) + np.outer(v_s, sz)
    w = np.outer(Dv_s / b, cz) - np.outer(Dv_c / b, sz)
    return u, v, w

betas = [1.5, 2.0, 2.8, 3.8, 5.0, 6.5]
zg = np.linspace(0, 2 * np.pi, 241)
yi = ops['xi']
U = np.zeros((N - 1, zg.size)); Vf = np.zeros_like(U); Wf = np.zeros_like(U)
hov = None
sys_list = []
for b in betas:
    ob = build_oss(Re0, b, N)
    Cb, Chb, _, _ = closure(ob['A_E'])
    sys_list.append((ob, Cb, Chb))
    x1 = Chb @ rng.standard_normal(2 * (N - 1))
    x2 = Chb @ rng.standard_normal(2 * (N - 1))
    u, v, w = physical_fields(ob, x1, x2, zg)
    U += u; Vf += v; Wf += w

# Hovmoller: time-step all betas, record u at fixed y
dtv, Tn = 1.0, 800
iy = int(np.argmin(np.abs(yi + 0.55)))
hov = np.zeros((Tn, zg.size))
states = []
for (ob, Cb, Chb) in sys_list:
    Phib = expm(ob['A_E'] * dtv)
    Qdb = Cb - Phib @ Cb @ Phib.T
    ewb, Vb = eigh(0.5 * (Qdb + Qdb.T)); ewb = np.clip(ewb, 0, None)
    Qhb = Vb @ np.diag(np.sqrt(ewb)) @ Vb.T
    states.append([Phib, Qhb, Chb @ rng.standard_normal(2 * (N - 1)),
                   Chb @ rng.standard_normal(2 * (N - 1)), ob])
for k in range(Tn):
    urow = np.zeros(zg.size)
    for st in states:
        Phib, Qhb, x1, x2, ob = st
        x1 = Phib @ x1 + Qhb @ rng.standard_normal(x1.size)
        x2 = Phib @ x2 + Qhb @ rng.standard_normal(x2.size)
        st[2], st[3] = x1, x2
        u, _, _ = physical_fields(ob, x1, x2, zg)
        urow += u[iy]
    hov[k] = urow
print("visualization sims done (%.1fs)" % (time.time() - t00))

# ================= FIGURES =================
plt.rcParams.update({'font.size': 9})

# --- Fig 1: simulated turbulence skeleton ---
fig, ax = plt.subplots(2, 1, figsize=(8.6, 6.4), height_ratios=[1.15, 1])
ext = [0, 2 * np.pi, -1, 1]
m = np.abs(U).max()
im = ax[0].imshow(U, origin='lower', extent=ext, aspect='auto', cmap='RdBu_r',
                  vmin=-m, vmax=m)
sk = 12
ax[0].quiver(zg[::sk], yi[::3], Wf[::3, ::sk], Vf[::3, ::sk], color='k',
             scale=np.abs(Vf).max() * 18, width=0.0022, alpha=0.65)
ax[0].set_xlabel('z (spanwise)'); ax[0].set_ylabel('y')
ax[0].set_title("Stochastically maintained roll–streak field, Re=1000 (S3T-class closure)\n"
                "colors: streamwise streaks u'  ·  arrows: rolls (w,v)  ·  arbitrary forcing units", fontsize=9)
fig.colorbar(im, ax=ax[0], shrink=0.85, label="u'")
m2 = np.abs(hov).max()
im2 = ax[1].imshow(hov.T, origin='lower', extent=[0, Tn * dtv, 0, 2 * np.pi],
                   aspect='auto', cmap='RdBu_r', vmin=-m2, vmax=m2)
ax[1].set_xlabel('t'); ax[1].set_ylabel('z')
ax[1].set_title("u'(z,t) at y = -0.55: streaks persisting and meandering "
                "(slow time 1/|λ₂| ≈ %.0f)" % (1 / abs(g['lam2'])))
fig.colorbar(im2, ax=ax[1], shrink=0.85, label="u'")
fig.tight_layout(); fig.savefig('fig1_simulated_turbulence.png', dpi=160)

# --- Fig 2: valley + compass + estimated compass ---
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7))
tt = th / theta_xi
ax[0].plot(tt, Fv / g['tnorm2'], 'k-', lw=1.6, label='F along arc')
ax[0].axhline(1, color='gray', lw=0.7)
ax[0].axhline(0.25 * (g['tnorm2'] + g['tpnorm2']) / g['tnorm2'], color='C2', ls='--',
              lw=1, label="(‖t‖²+‖t′‖²)/4 (2-plane law)")
ax[0].axhline(Fstar / g['tnorm2'], color='C3', ls=':', lw=1.4,
              label='full-space F* (out-of-plane %.2f)' % np.sqrt(
                  max(0, 1 - np.linalg.norm(np.stack([g['psi'], e2], 1).T @ qstar) ** 2)))
ax[0].plot([0], [1], 'o', color='C0'); ax[0].annotate(' ψ (streak)', (0, 1), fontsize=8)
ax[0].plot([1], [g['tpnorm2'] / g['tnorm2']], 's', color='C1')
ax[0].annotate(' ξ̂ (roll probe)', (1, g['tpnorm2'] / g['tnorm2']), fontsize=8)
ax[0].set_xlabel('θ / θ_ξ along pattern–probe arc'); ax[0].set_ylabel('F / ‖t‖²')
ax[0].set_title('The valley (Re=1000, covariance-whitened):\nidentified set spans the roll–streak arc')
ax[0].legend(fontsize=7.5, loc='upper center')
ax[1].plot(tt, Gv_full / g['tnorm2'], 'k-', lw=1.6, label='G true (full)')
ax[1].plot(tt, Gd_true / g['tnorm2'], color='gray', lw=1.0, label='G true (rank-%d basis)' % dRANK)
ax[1].plot(tt, Ghat_f / g['tnorm2'], 'C0--', lw=1.2, label='Ĝ from data (1 lag, rank-%d)' % dRANK)
ax[1].plot(tt, Ghat_r / g['tnorm2'], 'C3--', lw=1.2, label='Ĝ from time-reversed data')
ax[1].axhline(0, color='gray', lw=0.7)
ax[1].axvline(th[i0] / theta_xi, color='C2', ls=':', lw=1, label='F argmin (arc)')
ax[1].set_xlabel('θ / θ_ξ'); ax[1].set_ylabel('G / ‖t‖²')
ax[1].set_title('The compass from one lag (Δ=1.0, rank-%d filter):\nG<0 streak, G>0 probe, null ≈ bisector; reversal flips sign' % dRANK)
ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig('fig2_valley_compass.png', dpi=160)

# --- Fig 3: sweep scalings + P2 ---
rows = json.load(open('sweep.json'))
Res = np.array([r['Re'] for r in rows])
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.5))
ax[0].loglog(Res, [r['sep2'] for r in rows], 'o-', label='sep₂ (cov-whitened)')
ax[0].loglog(Res, [r['sep2E'] for r in rows], 's-', label='sep₂ (energy)')
ax[0].loglog(Res, 1.2 / Res, 'k:', lw=0.8, label='∝1/Re')
ax[0].loglog(Res, 70 / Res ** 2, 'k--', lw=0.8, label='∝1/Re²')
ax[0].set_xlabel('Re'); ax[0].set_title('pseudospectral distance'); ax[0].legend(fontsize=7.5)
ax[1].loglog(Res, [r['s2'] for r in rows], 'o-', label='s₂ (cov-whitened)')
ax[1].loglog(Res, [r['s2E'] for r in rows], 's-', label='s₂ (energy)')
ax[1].loglog(Res, 0.022 * Res, 'k:', lw=0.8, label='0.022·Re')
ax[1].set_xlabel('Re'); ax[1].set_title('eigenvalue condition number\n(= structural sensitivity)')
ax[1].legend(fontsize=7.5)
ax[2].loglog(Res, [r['apsi'] for r in rows], 'o-', label='∠ψ shift (cov-w)')
ax[2].loglog(Res, [r['aq'] for r in rows], 's-', label='∠q* shift (cov-w)')
EP = {500.: (1.513e-5, 3.092e-7), 1000.: (1.152e-4, 4.078e-7), 2000.: (2.825e-4, 4.412e-7)}
ax[2].loglog(list(EP), [v[0] for v in EP.values()], 'o--', color='C3',
             label='∠ψ shift (energy)')
ax[2].loglog(list(EP), [v[1] for v in EP.values()], 's--', color='C2',
             label='∠q* shift (energy): flat')
ax[2].set_xlabel('Re'); ax[2].set_title('P2: fragile endpoints, pinned bisector\n(random E; ε differs per metric — compare slopes)')
ax[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig('fig3_scalings_P2.png', dpi=160)
print("figures done (%.1fs)" % (time.time() - t00))

json.dump(dict(theta_xi=float(theta_xi), argmin=float(th[i0] / theta_xi),
               Fstar_over_law=float(Fstar / (0.25 * (g['tnorm2'] + g['tpnorm2']))),
               G_qstar_rel=float(G_compass(Lw, qstar) / g['tnorm2']),
               raw_Lhat_err=float(raw_err),
               zc_true=zc(Gv_full), zc_true_rankd=zc(Gd_true), zc_data=zc(Ghat_f),
               Ghat_psi_ratio=float(Ghat_f[np.argmin(np.abs(th))] / Gv_full[np.argmin(np.abs(th))]),
               Ghat_xi_ratio=float(Ghat_f[np.argmin(np.abs(th - theta_xi))] / Gv_full[np.argmin(np.abs(th - theta_xi))])),
          open('headline.json', 'w'))
