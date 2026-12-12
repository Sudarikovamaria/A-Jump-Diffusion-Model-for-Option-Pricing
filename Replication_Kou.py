import numpy as np
from scipy.stats import norm, ncx2
from scipy.special import gammaln
from scipy.optimize import minimize, brentq
import math, time
import pandas as pd
import matplotlib.pyplot as plt
from functools import lru_cache

SIGMA_MIN, SIGMA_MAX = 0.05, 1.0
MONEYNESS_LO, MONEYNESS_HI = 0.6, 1.5

QN_CAL, QN_PLT = 120, 180
_N_CAL, _W_CAL = np.polynomial.laguerre.laggauss(QN_CAL)
_LN_CAL = np.log(_N_CAL)
_N_PLT, _W_PLT = np.polynomial.laguerre.laggauss(QN_PLT)
_LN_PLT = np.log(_N_PLT)
_LFACT = gammaln(np.arange(0, 1001) + 1.0)

@lru_cache(maxsize=8000)
def _weights_cached(n, p_r, eta1_r, eta2_r):
    p, eta1, eta2 = p_r, eta1_r, eta2_r
    q = 1.0 - p
    r1 = eta1 / (eta1 + eta2)
    r2 = eta2 / (eta1 + eta2)
    P, Q = {}, {}
    P[n] = p**n
    Q[n] = q**n
    def C(N, K):
        return 0 if (N < 0 or K < 0 or K > N) else math.comb(N, K)
    for k in range(1, n):
        P[k] = sum(C(n, i) * (p**i) * (q**(n-i)) * C(n-k-1, i-k) * (r1**(i-k)) * (r2**(n-i))
                   for i in range(k, n))
        Q[k] = sum(C(n, i) * (p**i) * (q**(n-i)) * C(n-k-1, n-i-k) * (r1**i) * (r2**(n-i-k))
                   for i in range(1, n-k+1))
    return P, Q

def weights_P_Q(n, p, eta1, eta2):
    return _weights_cached(n, round(p, 5), round(eta1, 3), round(eta2, 3))

def _psi_impl(mu, sigma, lam, p, eta1, eta2, a, T, nodes, log_nodes, weights, max_terms):
    if T <= 0:
        return 1.0 if mu * T >= a else 0.0
    s = sigma * np.sqrt(T)
    d = mu * T - a
    res = np.exp(-lam * T) * norm.cdf(d / s)
    if lam < 1e-15:
        return res
    lT = lam * T
    log_lT = math.log(lT) if lT > 0 else 0.0
    cdf_pos = norm.cdf((d + nodes / eta1) / s)
    cdf_neg = norm.cdf((d - nodes / eta2) / s)
    for n in range(1, min(max_terms, len(_LFACT) - 1) + 1):
        log_pi_n = -lT + n * log_lT - _LFACT[n]
        if log_pi_n < -35:
            break
        pi_n = math.exp(log_pi_n)
        Pw, Qw = weights_P_Q(n, p, eta1, eta2)
        ks = np.arange(1, n + 1)
        pk = np.array([Pw.get(k, 0.0) for k in ks])
        qk = np.array([Qw.get(k, 0.0) for k in ks])
        if pk.max() < 1e-15 and qk.max() < 1e-15:
            continue
        kern = np.exp((ks[:, None] - 1) * log_nodes[None, :] - gammaln(ks)[:, None])
        cond = (pk * kern.dot(weights * cdf_pos)).sum() + (qk * kern.dot(weights * cdf_neg)).sum()
        res += pi_n * cond
    return res

def psi_cal(mu, sigma, lam, p, eta1, eta2, a, T):
    mt = int(lam * T + 20 * np.sqrt(max(lam * T, 0))) + 10
    return _psi_impl(mu, sigma, lam, p, eta1, eta2, a, T, _N_CAL, _LN_CAL, _W_CAL, mt)

def psi_plot(mu, sigma, lam, p, eta1, eta2, a, T):
    mt = int(lam * T + 20 * np.sqrt(max(lam * T, 0))) + 10
    return _psi_impl(mu, sigma, lam, p, eta1, eta2, a, T, _N_PLT, _LN_PLT, _W_PLT, mt)

def kou_caplet_price(F, K, Tr, Tp, Pd, params, psi_fn=psi_plot):
    sigma, lam, p, eta1, eta2 = params
    D = (Tp - Tr) * Pd
    q = 1.0 - p
    tp = p * eta1 / (eta1 - 1.0)
    tn = q * eta2 / (eta2 + 1.0)
    nu = lam * (tp + tn - 1.0)
    mu1 = 0.5 * sigma**2 - nu
    mu2 = -0.5 * sigma**2 - nu
    a = np.log(K / F)
    tl = lam * (tp + tn)
    den = tp + tn
    tpp = tp / den if den > 1e-15 else 0.5
    te1 = eta1 - 1.0
    te2 = eta2 + 1.0
    p1 = psi_fn(mu1, sigma, tl, tpp, te1, te2, a, Tr)
    p2 = psi_fn(mu2, sigma, lam, p, eta1, eta2, a, Tr)
    return D * (F * p1 - K * p2)

def kou_density_g(x, mu, sigma, lam, p, eta1, eta2, dt):
    q = 1.0 - p
    s = sigma * np.sqrt(dt)
    x = np.atleast_1d(x)
    term1 = (1.0 - lam * dt) / s * norm.pdf((x - mu * dt) / s)
    term2 = (p * eta1 * np.exp(0.5 * sigma**2 * eta1**2 * dt)
             * np.exp(-(x - mu * dt) * eta1)
             * norm.cdf((x - mu * dt - sigma**2 * eta1 * dt) / s))
    term3 = (q * eta2 * np.exp(0.5 * sigma**2 * eta2**2 * dt)
             * np.exp((x - mu * dt) * eta2)
             * norm.cdf(-(x - mu * dt + sigma**2 * eta2 * dt) / s))
    return term1 + lam * dt * (term2 + term3)

def kou_normal_same_moments(x, mu, sigma, lam, p, eta1, eta2, dt):
    q = 1.0 - p
    mean_g = mu * dt + lam * (p / eta1 - q / eta2) * dt
    var_g = (sigma**2 * dt
             + (p * q * (1 / eta1 + 1 / eta2)**2 + p / eta1**2 + q / eta2**2) * lam * dt
             + (p / eta1 - q / eta2)**2 * lam * dt * (1 - lam * dt))
    x = np.atleast_1d(x)
    return norm.pdf((x - mean_g) / np.sqrt(var_g)) / np.sqrt(var_g)

def bs_caplet_price(F, K, Tr, Tp, Pd, sigma):
    D = (Tp - Tr) * Pd
    if sigma < 1e-10:
        return D * max(F - K, 0.0)
    d1 = (np.log(F / K) + 0.5 * sigma**2 * Tr) / (sigma * np.sqrt(Tr))
    d2 = d1 - sigma * np.sqrt(Tr)
    return D * (F * norm.cdf(d1) - K * norm.cdf(d2))

def cev_caplet_price(F, K, Tr, Tp, Pd, sigma_eff, beta):
    D = (Tp - Tr) * Pd
    if beta >= 0.95:
        return bs_caplet_price(F, K, Tr, Tp, Pd, sigma_eff)
    if sigma_eff < 1e-10:
        return D * max(F - K, 0.0)
    sigma_CEV = sigma_eff * F**(1 - beta)
    alpha = 2 * (1 - beta)
    v = 8.0 / (sigma_CEV**2 * alpha**2 * Tr)
    x = v * F**alpha
    y = v * K**alpha
    P1 = 1 - ncx2.cdf(y, df=2 + 4 / alpha, nc=x)
    P2 = ncx2.cdf(x, df=4 / alpha, nc=y)
    return D * (F * P1 - K * P2)

def merton_caplet_price(F, K, Tr, Tp, Pd, sigma, lam, mu_j, sig_j, n_terms=40):
    D = (Tp - Tr) * Pd
    if lam < 1e-10:
        return bs_caplet_price(F, K, Tr, Tp, Pd, sigma)
    nu = lam * (np.exp(mu_j + 0.5 * sig_j**2) - 1.0)
    log_lT = math.log(lam * Tr) if lam * Tr > 0 else -np.inf
    total = 0.0
    for n in range(n_terms):
        log_pn = -lam * Tr + n * log_lT - _LFACT[n]
        if log_pn < -40:
            break
        pn = math.exp(log_pn)
        sig_n = np.sqrt(sigma**2 + n * sig_j**2 / Tr)
        F_eff = F * np.exp(-nu * Tr + n * mu_j + 0.5 * n * sig_j**2)
        if sig_n < 1e-10:
            price_n = max(F_eff - K, 0.0)
        else:
            d1 = (np.log(F_eff / K) + 0.5 * sig_n**2 * Tr) / (sig_n * np.sqrt(Tr))
            d2 = d1 - sig_n * np.sqrt(Tr)
            price_n = F_eff * norm.cdf(d1) - K * norm.cdf(d2)
        total += pn * price_n
    return D * total

def black_vega(F, K, Tr, Tp, Pd, vol):
    D = (Tp - Tr) * Pd
    if vol < 1e-8:
        return 0.0
    d1 = (np.log(F / K) + 0.5 * vol**2 * Tr) / (vol * np.sqrt(Tr))
    return D * F * norm.pdf(d1) * np.sqrt(Tr)

def implied_vol(price, F, K, Tr, Tp, Pd):
    if price <= 1e-12:
        return 0.0
    def f(v):
        return bs_caplet_price(F, K, Tr, Tp, Pd, v) - price
    try:
        return brentq(f, 1e-6, 3.0, xtol=1e-10)
    except ValueError:
        return np.nan

def rmse_pct(mod, tgt):
    return float(np.sqrt(np.mean(((np.asarray(mod) - np.asarray(tgt)) * 100)**2)))

ok_w = all(abs(sum(weights_P_Q(n, 0.4, 10., 5.)[0].values())
             + sum(weights_P_Q(n, 0.4, 10., 5.)[1].values()) - 1) < 1e-10
           for n in [1, 2, 3, 5, 10])
print(f"weights sum = 1: {'OK' if ok_w else 'FAIL'}")

def _kou_call_benchmark(S0, K, T, r, sigma, lam, p, eta1, eta2):
    q = 1.0 - p
    tp = p * eta1 / (eta1 - 1.0)
    tn = q * eta2 / (eta2 + 1.0)
    nu = lam * (tp + tn - 1.0)
    mu1 = r + 0.5 * sigma**2 - nu
    mu2 = r - 0.5 * sigma**2 - nu
    a = np.log(K / S0)
    tl = lam * (tp + tn)
    den = tp + tn
    tpp = tp / den if den > 1e-15 else 0.5
    te1 = eta1 - 1.0
    te2 = eta2 + 1.0
    p1 = psi_plot(mu1, sigma, tl, tpp, te1, te2, a, T)
    p2 = psi_plot(mu2, sigma, lam, p, eta1, eta2, a, T)
    return S0 * p1 - K * np.exp(-r * T) * p2

pb = _kou_call_benchmark(100., 98., 0.5, 0.05, 0.16, 1., 0.4, 10., 5.)
print(f"benchmark 9.14732: {pb:.5f} ({'OK' if abs(pb - 9.14732) < 1e-3 else 'FAIL'})")

dt_1d = 1.0 / 250.0
mu_1d, sigma_1d, lam_1d, p_1d = 0.15, 0.20, 10.0, 0.30
eta1_1d = 1.0 / 0.02
eta2_1d = 1.0 / 0.04

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

x1 = np.linspace(-0.1, 0.1, 2000)
g1 = kou_density_g(x1, mu_1d, sigma_1d, lam_1d, p_1d, eta1_1d, eta2_1d, dt_1d)
n1 = kou_normal_same_moments(x1, mu_1d, sigma_1d, lam_1d, p_1d, eta1_1d, eta2_1d, dt_1d)
axes[0, 0].plot(x1 * 100, g1, 'k-', lw=2, label='Kou model (g)')
axes[0, 0].plot(x1 * 100, n1, 'k--', lw=1.3, label='Normal (same mean & var)')
axes[0, 0].set_title('Panel 1: overall shapes')
axes[0, 0].set_xlabel('1-day return (%)')
axes[0, 0].set_ylabel('Density')
axes[0, 0].legend()
axes[0, 0].grid(True, ls=':', alpha=0.4)

x2 = np.linspace(-0.01, 0.01, 1000)
g2 = kou_density_g(x2, mu_1d, sigma_1d, lam_1d, p_1d, eta1_1d, eta2_1d, dt_1d)
n2 = kou_normal_same_moments(x2, mu_1d, sigma_1d, lam_1d, p_1d, eta1_1d, eta2_1d, dt_1d)
axes[0, 1].plot(x2 * 100, g2, 'k-', lw=2)
axes[0, 1].plot(x2 * 100, n2, 'k--', lw=1.3)
axes[0, 1].set_title('Panel 2: peak area')
axes[0, 1].set_xlabel('1-day return (%)')
axes[0, 1].set_ylabel('Density')
axes[0, 1].grid(True, ls=':', alpha=0.4)

x3 = np.linspace(-0.1, -0.02, 1000)
g3 = kou_density_g(x3, mu_1d, sigma_1d, lam_1d, p_1d, eta1_1d, eta2_1d, dt_1d)
n3 = kou_normal_same_moments(x3, mu_1d, sigma_1d, lam_1d, p_1d, eta1_1d, eta2_1d, dt_1d)
axes[1, 0].semilogy(x3 * 100, np.maximum(g3, 1e-15), 'k-', lw=2)
axes[1, 0].semilogy(x3 * 100, np.maximum(n3, 1e-15), 'k--', lw=1.3)
axes[1, 0].set_title('Panel 3: left tail (log scale)')
axes[1, 0].set_xlabel('1-day return (%)')
axes[1, 0].set_ylabel('Density (log)')
axes[1, 0].grid(True, ls=':', alpha=0.4)

x4 = np.linspace(0.02, 0.1, 1000)
g4 = kou_density_g(x4, mu_1d, sigma_1d, lam_1d, p_1d, eta1_1d, eta2_1d, dt_1d)
n4 = kou_normal_same_moments(x4, mu_1d, sigma_1d, lam_1d, p_1d, eta1_1d, eta2_1d, dt_1d)
axes[1, 1].semilogy(x4 * 100, np.maximum(g4, 1e-15), 'k-', lw=2)
axes[1, 1].semilogy(x4 * 100, np.maximum(n4, 1e-15), 'k--', lw=1.3)
axes[1, 1].set_title('Panel 4: right tail (log scale)')
axes[1, 1].set_xlabel('1-day return (%)')
axes[1, 1].set_ylabel('Density (log)')
axes[1, 1].grid(True, ls=':', alpha=0.4)

plt.suptitle('Figure 1 replication (Kou 2002, Section 3)',
             fontsize=13, y=1.02)
plt.tight_layout()
plt.show()

bonds = pd.read_csv('data/koval_table_a1_1_bond_prices.csv')
calib_df = pd.read_csv('data/kou_calibration_input.csv')

if 'CAPLET_5Y' not in calib_df['caplet_id'].values:
    try:
        full = pd.read_csv('data/koval_table_a1_4_caplet_vols_full.csv')
        s5 = full[full['caplet_payment_maturity'] == 5.5].copy()
        if not s5.empty:
            s5['caplet_id'] = 'CAPLET_5Y'
            s5['market_black_vol_pct'] = s5['black_vol_pct']
            calib_df = pd.concat([calib_df, s5[['caplet_id', 'strike_pct', 'market_black_vol_pct']]],
                                  ignore_index=True)
    except FileNotFoundError:
        pass

getP = lambda T: np.interp(T, bonds['maturity_years'], bonds['bond_price'])
getF = lambda Tr, Tp: (1.0 / (Tp - Tr)) * (getP(Tr) / getP(Tp) - 1.0)

SPECS = [('CAPLET_2Y', 2.0, 2.5), ('CAPLET_5Y', 5.0, 5.5), ('CAPLET_9Y', 9.0, 9.5)]
datasets = {}
for cid, Tr, Tp in SPECS:
    sub = calib_df[calib_df['caplet_id'] == cid]
    if sub.empty:
        continue
    K_raw = sub['strike_pct'].values / 100.
    V_raw = sub['market_black_vol_pct'].values / 100.
    F = getF(Tr, Tp)
    P = getP(Tp)
    m = K_raw / F
    mask = (m >= MONEYNESS_LO) & (m <= MONEYNESS_HI)
    K, V = K_raw[mask], V_raw[mask]
    if len(K) < 4:
        continue
    datasets[cid] = {'K': K, 'V': V, 'F': F, 'P': P, 'Tr': Tr, 'Tp': Tp}

def _multistart(obj, guesses, maxiter=400, maxfev=800):
    best, be = None, 1e10
    for g in guesses:
        try:
            r = minimize(obj, g, method='Nelder-Mead',
                         options={'maxiter': maxiter, 'maxfev': maxfev, 'adaptive': True})
        except Exception:
            continue
        if r.fun < be:
            be, best = r.fun, r
    if best is None:
        best = type('R', (), {'x': np.array(guesses[0]), 'fun': 1e10})()
    return np.array(best.x), best.fun

def _vega_weights(K, V, F, Tr, Tp, P):
    v_atm = black_vega(F, F, Tr, Tp, P, 0.15) + 1e-8
    return np.array([min(black_vega(F, K[i], Tr, Tp, P, V[i]) / v_atm, 1.0)
                     for i in range(len(K))])

def fit_bs(K, V, F, Tr, Tp, P):
    w = _vega_weights(K, V, F, Tr, Tp, P)
    return np.array([float(np.sum(w * V) / np.sum(w))])

def bs_pred(K, F, Tr, Tp, P, s):
    return np.array([implied_vol(bs_caplet_price(F, k, Tr, Tp, P, s), F, k, Tr, Tp, P) for k in K])

def fit_cev(K, V, F, Tr, Tp, P, guesses):
    w = _vega_weights(K, V, F, Tr, Tp, P)
    def obj(p):
        s, b = p
        if s <= SIGMA_MIN or s >= SIGMA_MAX or b <= 0.01 or b >= 0.99:
            return 1e10
        t = 0.0
        for i, k in enumerate(K):
            iv = implied_vol(cev_caplet_price(F, k, Tr, Tp, P, s, b), F, k, Tr, Tp, P)
            if np.isnan(iv):
                return 1e10
            t += w[i] * (iv - V[i])**2
        return t + 1e-4 * ((s - 0.2)**2 + (b - 0.5)**2)
    return _multistart(obj, guesses, 300, 600)

def cev_pred(K, F, Tr, Tp, P, p):
    return np.array([implied_vol(cev_caplet_price(F, k, Tr, Tp, P, p[0], p[1]), F, k, Tr, Tp, P) for k in K])

def fit_merton(K, V, F, Tr, Tp, P, guesses):
    w = _vega_weights(K, V, F, Tr, Tp, P)
    def obj(p):
        s, lam, mj, sj = p
        if (s <= SIGMA_MIN or s >= SIGMA_MAX or lam < 0 or lam > 20
                or abs(mj) > 1.0 or sj <= 0.01 or sj > 1.0):
            return 1e10
        t = 0.0
        for i, k in enumerate(K):
            iv = implied_vol(merton_caplet_price(F, k, Tr, Tp, P, s, lam, mj, sj), F, k, Tr, Tp, P)
            if np.isnan(iv):
                return 1e10
            t += w[i] * (iv - V[i])**2
        return t + 1e-4 * ((s - 0.15)**2 + (lam - 1.)**2 + (mj + 0.05)**2 + (sj - 0.15)**2)
    return _multistart(obj, guesses, 300, 600)

def merton_pred(K, F, Tr, Tp, P, p):
    return np.array([implied_vol(merton_caplet_price(F, k, Tr, Tp, P, p[0], p[1], p[2], p[3]), F, k, Tr, Tp, P) for k in K])

def fit_kou(K, V, F, Tr, Tp, P, guesses):
    w = _vega_weights(K, V, F, Tr, Tp, P)
    def obj(p):
        s, lam, pp, e1, e2 = p
        if (s <= SIGMA_MIN or s >= SIGMA_MAX or lam < 0 or lam > 20
                or pp <= 0.01 or pp >= 0.99 or e1 <= 1.01 or e2 <= 0.01):
            return 1e10
        t = 0.0
        for i, k in enumerate(K):
            iv = implied_vol(kou_caplet_price(F, k, Tr, Tp, P, (s, lam, pp, e1, e2), psi_cal), F, k, Tr, Tp, P)
            if np.isnan(iv):
                return 1e10
            t += w[i] * (iv - V[i])**2
        return t + 1e-4 * ((s - 0.2)**2 + (lam - 1.)**2 + (pp - 0.4)**2
                           + np.log(e1 / 10.)**2 + np.log(e2 / 5.)**2)
    return _multistart(obj, guesses, 300, 600)

def kou_pred(K, F, Tr, Tp, P, p):
    return np.array([implied_vol(kou_caplet_price(F, k, Tr, Tp, P, p, psi_plot), F, k, Tr, Tp, P) for k in K])

GUESSES_CEV = [[0.20, 0.5], [0.15, 0.3], [0.25, 0.7], [0.20, 0.9]]
GUESSES_MERT = [[0.15, 1., -0.05, 0.10], [0.20, 0.5, -0.15, 0.15],
                [0.10, 2., 0., 0.05], [0.12, 0.3, -0.20, 0.20]]
GUESSES_KOU = [[0.20, 1., 0.4, 10., 5.], [0.15, 0.5, 0.5, 5., 3.],
               [0.25, 2., 0.3, 15., 8.], [0.18, 0.8, 0.6, 8., 4.]]

results = {}
for cid, d in datasets.items():
    K, V, F, P, Tr, Tp = d['K'], d['V'], d['F'], d['P'], d['Tr'], d['Tp']
    results[cid] = {}
    p = fit_bs(K, V, F, Tr, Tp, P)
    pr = bs_pred(K, F, Tr, Tp, P, p[0])
    results[cid]['BS-LS'] = {'params': p, 'pred': pr, 'rmse': rmse_pct(pr, V)}
    p, _ = fit_cev(K, V, F, Tr, Tp, P, GUESSES_CEV)
    pr = cev_pred(K, F, Tr, Tp, P, p)
    results[cid]['CEV'] = {'params': p, 'pred': pr, 'rmse': rmse_pct(pr, V)}
    p, _ = fit_merton(K, V, F, Tr, Tp, P, GUESSES_MERT)
    pr = merton_pred(K, F, Tr, Tp, P, p)
    results[cid]['Merton'] = {'params': p, 'pred': pr, 'rmse': rmse_pct(pr, V)}
    p, _ = fit_kou(K, V, F, Tr, Tp, P, GUESSES_KOU)
    pr = kou_pred(K, F, Tr, Tp, P, p)
    results[cid]['Kou'] = {'params': p, 'pred': pr, 'rmse': rmse_pct(pr, V)}

cids = list(datasets.keys())
colors = {'BS-LS': 'gray', 'CEV': 'tab:blue', 'Merton': 'tab:green', 'Kou': 'tab:red'}
ls_map = {'BS-LS': '-', 'CEV': '--', 'Merton': ':', 'Kou': '-'}

fig, axes = plt.subplots(1, len(cids), figsize=(5.5 * len(cids), 5))
if len(cids) == 1:
    axes = [axes]
for ax, cid in zip(axes, cids):
    d = datasets[cid]
    K, V, F = d['K'], d['V'], d['F']
    Tr, Tp, P = d['Tr'], d['Tp'], d['P']
    Kg = np.linspace(K.min() * 0.95, K.max() * 1.05, 80)
    ax.scatter(K * 100, V * 100, color='black', s=90, zorder=10,
               label='Market', edgecolors='white', linewidths=0.8)
    for m in ['BS-LS', 'CEV', 'Merton', 'Kou']:
        p = results[cid][m]['params']
        if m == 'BS-LS':
            pg = bs_pred(Kg, F, Tr, Tp, P, p[0])
        elif m == 'CEV':
            pg = cev_pred(Kg, F, Tr, Tp, P, p)
        elif m == 'Merton':
            pg = merton_pred(Kg, F, Tr, Tp, P, p)
        else:
            pg = kou_pred(Kg, F, Tr, Tp, P, p)
        r = results[cid][m]['rmse']
        ax.plot(Kg * 100, pg * 100, color=colors[m], ls=ls_map[m], lw=2.2,
                label=f'{m} (RMSE={r:.2f}%)')
    ax.axvline(F * 100, color='k', ls=':', alpha=0.4)
    ax.set_xlabel('Strike (%)')
    ax.set_ylabel('Implied Vol (%)')
    ax.set_title(cid)
    ax.legend(fontsize=7)
    ax.grid(True, ls=':', alpha=0.4)
plt.tight_layout()
plt.show()