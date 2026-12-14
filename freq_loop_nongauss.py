# -*- coding: utf-8 -*-
"""
Frequentist 1D Tripp analysis over extended redshift cuts z_min in [0, 0.25].

Uses the corrected 1D Tripp covariance:
    C_mu(alpha, beta, V_M) = A C_data A^T + V_M S_CID,   A_i = (1, alpha, -beta)
with exact N ln(2*pi) normalization, analytic GLS profiling over M_0, V_M > 0
included in optimization, fixed-origin Milne (Omega_M0 = Omega_Lambda0 = 0),
and k = 5 free parameters for flat LCDM and Timescape in AIC.
"""
import sys
import time
import numpy as np
from scipy import optimize

from distmod import flrw
from tripp_woodbury import (
	C_KMS,
	H0_LCDM,
	H0_TS,
	eval_tripp_m2lnL,
	load_tripp_dataset,
	make_cut_solver,
)

versionname = '1690'
zcuts = np.linspace(0.0, 0.25, 201)


def fit_tripp_cut(cut_prob, warm_guesses=None, tol=1e-11):
	"""
	Maximize the 1D Tripp log-likelihood for spatially flat LCDM, Milne (OM=OL=0),
	and Timescape at a single redshift cut using analytic GLS profiling over M_0.
	"""
	zcmb = cut_prob['zcmb']
	helio = cut_prob['helio_corr']

	def mu_flat(om):
		dl = (C_KMS / H0_LCDM) * cut_prob['spl_lcdm_flat'](float(om))
		if np.any(dl <= 0.0):
			return None
		return 5.0 * np.log10(dl) + 25.0 + helio

	def mu_ts(om):
		dl = (H0_TS / H0_LCDM) * cut_prob['spl_ts'](float(om))
		if np.any(dl <= 0.0):
			return None
		return 5.0 * np.log10(dl) + 25.0 + helio

	dl_milne = (C_KMS / H0_LCDM) * flrw(0.0, 0.0, H0=H0_LCDM)._dL_from_integral(zcmb, np.log(1.0 + zcmb))
	mu_milne_vec = 5.0 * np.log10(dl_milne) + 25.0 + helio

	defaults = {
		'flat': np.array([0.33, 0.148, 3.10, -2.0]),
		'ts': np.array([0.33, 0.148, 3.10, -2.0]),
		'milne': np.array([0.148, 3.10, -2.0]),
	}
	guesses = defaults if warm_guesses is None else warm_guesses

	bounds_flat = [(0.001, 0.999), (0.0, 1.0), (0.0, 7.0), (-8.0, 2.0)]
	bounds_ts = [(0.001, 0.990), (0.0, 1.0), (0.0, 7.0), (-8.0, 2.0)]
	bounds_milne = [(0.0, 1.0), (0.0, 7.0), (-8.0, 2.0)]

	def obj_flat(x):
		mu = mu_flat(x[0])
		if mu is None:
			return 1e30
		val, _ = eval_tripp_m2lnL(cut_prob, mu, x[1], x[2], None, 10.0 ** x[3])
		return val

	def obj_ts(x):
		mu = mu_ts(x[0])
		if mu is None:
			return 1e30
		val, _ = eval_tripp_m2lnL(cut_prob, mu, x[1], x[2], None, 10.0 ** x[3])
		return val

	def obj_milne(x):
		val, _ = eval_tripp_m2lnL(cut_prob, mu_milne_vec, x[0], x[1], None, 10.0 ** x[2])
		return val

	def run_opt(fn, key, bnds):
		res = optimize.minimize(fn, guesses[key], method='L-BFGS-B', bounds=bnds, options={'ftol': tol, 'gtol': 1e-8})
		if (not res.success or res.fun >= 1e20) and not np.allclose(guesses[key], defaults[key]):
			retry = optimize.minimize(fn, defaults[key], method='L-BFGS-B', bounds=bnds, options={'ftol': tol, 'gtol': 1e-8})
			if retry.fun < res.fun:
				res = retry
		if res.fun < 1e20:
			guesses[key] = res.x.copy()
		return res

	r_flat = run_opt(obj_flat, 'flat', bounds_flat)
	_, m_flat = eval_tripp_m2lnL(cut_prob, mu_flat(r_flat.x[0]), r_flat.x[1], r_flat.x[2], None, 10.0 ** r_flat.x[3])
	x_flat = np.array([r_flat.x[0], 1.0 - r_flat.x[0], r_flat.x[1], r_flat.x[2], m_flat, 10.0 ** r_flat.x[3]])

	r_milne = run_opt(obj_milne, 'milne', bounds_milne)
	_, m_milne = eval_tripp_m2lnL(cut_prob, mu_milne_vec, r_milne.x[0], r_milne.x[1], None, 10.0 ** r_milne.x[2])
	x_milne = np.array([0.0, 0.0, r_milne.x[0], r_milne.x[1], m_milne, 10.0 ** r_milne.x[2]])

	r_ts = run_opt(obj_ts, 'ts', bounds_ts)
	_, m_ts = eval_tripp_m2lnL(cut_prob, mu_ts(r_ts.x[0]), r_ts.x[1], r_ts.x[2], None, 10.0 ** r_ts.x[3])
	x_ts = np.array([r_ts.x[0], r_ts.x[1], r_ts.x[2], m_ts, 10.0 ** r_ts.x[3]])

	return {
		'flat_fun': float(r_flat.fun), 'flat_x': x_flat,
		'milne_fun': float(r_milne.fun), 'milne_x': x_milne,
		'ts_fun': float(r_ts.fun), 'ts_x': x_ts,
	}


def runfreq_tripp(prefixinp, prefixsav, zC=zcuts, trans_dL=True, tlrc=1e-11):
	dataset = load_tripp_dataset(prefixinp)
	warm = {
		'flat': np.array([0.33, 0.148, 3.10, -2.0]),
		'ts': np.array([0.33, 0.148, 3.10, -2.0]),
		'milne': np.array([0.148, 3.10, -2.0]),
	}
	ts, lcdm, milne, aic, logl_ts, logl_lcdm = [], [], [], [], [], []
	k_params = 5  # (Q, alpha, beta, M_0, V_M) for both flat LCDM and Timescape

	for i, zmin in enumerate(zC):
		if i % 10 == 0:
			print(f'redshift cutoff: {zmin:.4f}')
		cut_prob = make_cut_solver(dataset, float(zmin), trans_dL=trans_dL)
		fit = fit_tripp_cut(cut_prob, warm_guesses=warm, tol=tlrc)
		aic_ts = 2 * k_params + fit['ts_fun']
		aic_lcdm = 2 * k_params + fit['flat_fun']
		aic_ratio = np.exp(-0.5 * (aic_ts - aic_lcdm))

		logl_lcdm.append(fit['flat_fun'])
		logl_ts.append(fit['ts_fun'])
		aic.append(aic_ratio)
		ts.append(fit['ts_x'])
		lcdm.append(fit['flat_x'])
		milne.append(fit['milne_x'])

	np.savetxt(prefixsav + 'TS.txt', np.column_stack(ts), delimiter='\t')
	np.savetxt(prefixsav + 'LCDM.txt', np.column_stack(lcdm), delimiter='\t')
	np.savetxt(prefixsav + 'Milne.txt', np.column_stack(milne), delimiter='\t')
	np.savetxt(prefixsav + 'aic.txt', np.column_stack(aic), delimiter='\t')
	np.savetxt(prefixsav + 'logl_lcdm.txt', np.column_stack(logl_lcdm), delimiter='\t')
	np.savetxt(prefixsav + 'logl_ts.txt', np.column_stack(logl_ts), delimiter='\t')


if __name__ == '__main__':
	name = sys.argv[1] if len(sys.argv) > 1 else versionname
	start = time.time()
	print('================= FREQUENTIST 1D TRIPP ANALYSIS FOR P+' + name + ' Extended =================')
	prefixinp = 'Pantheon/Build/PP_' + name + '_'
	prefixsav = 'Pantheon/Build/PP_' + name + '_tripp_ext_'
	runfreq_tripp(prefixinp, prefixsav, zcuts)
	print(f'Finished in {time.time() - start:.2f} seconds')
