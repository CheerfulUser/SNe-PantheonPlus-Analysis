# -*- coding: utf-8 -*-
"""
Frequentist 3N BAHAMAS analysis with analytic likelihood marginalization over a
uniform zero-point shift Delta mu_0 in [-3 sigma_y, +3 sigma_y], where
sigma_y = sqrt(V_M + alpha^2 V_x + beta^2 V_c).

Integrates the likelihood L(Delta mu_0) = exp(-0.5 * (-2 ln L(Delta mu_0)))
analytically via the Gaussian error function (replacing the earlier numerical
quadrature of -2 ln L itself, which integrated the log-likelihood rather than L).
"""
import os
import sys
import time
import numpy as np
from scipy import interpolate, linalg, optimize, special

from distmod import rundistmod
from tripp_woodbury import extract_cids_for_prefix, same_cid_pairs

H0model = {'Standardmodel': 66.7, 'Timescape': 61.7}
c = 299792.458
badfit = 10.0 ** 20

pre_found_flat = np.array([
	3.75826443e-01, 6.24173557e-01, 0.14753,
	9.94550422e-02, 8.12214767e-01, 3.09220,
	-2.01001264e-02, 4.78603729e-03, -1.90416723e+01,
	1.07245191e-02,
])
pre_found_empty = np.array([
	0.0, 0.0, 0.14753,
	9.54933451e-02, 8.13263038e-01, 3.09220,
	-1.94174420e-02, 4.81451496e-03, -1.89983801e+01,
	1.07146542e-02,
])
pre_found_timescape = np.array([
	3.27194377e-01, 0.14753, 9.80537312e-02,
	8.12494617e-01, 3.09220, -1.98242762e-02,
	4.79506689e-03, -1.92988653e+01, 1.07390412e-02,
])


def runfreq(prefixinp, prefixsav, zC=np.linspace(0.0, 0.1, 41), trans_dL=True, tlrc=1e-10, warmstart=True):
	Z = np.loadtxt(prefixinp + 'input.txt')
	cids = extract_cids_for_prefix(prefixinp, len(Z))
	COVd = np.loadtxt(prefixinp + 'COVd.txt')
	orderCMB = np.argsort(Z[:, 0])
	Z = Z[orderCMB, :]
	cids = cids[orderCMB]
	orderCMB3 = np.column_stack((3 * orderCMB, 3 * orderCMB + 1, 3 * orderCMB + 2)).ravel()
	COVd = COVd[np.ix_(orderCMB3, orderCMB3)]

	table_lcdm = np.load(prefixinp + 'tabledL_lcdm.npy')[orderCMB]
	table_ts = np.load(prefixinp + 'tabledL_ts.npy')[orderCMB]

	oms = np.linspace(0.0, 1.0, 101)
	ols = np.linspace(0.0, 1.0, 101)
	oms_ts = np.linspace(0.00, 0.99, 100)
	oms_ts[0] = 0.001

	spl_lcdm_all = interpolate.RegularGridInterpolator(
		(oms, ols), np.transpose(table_lcdm, (1, 2, 0)),
		method='cubic', bounds_error=False, fill_value=None,
	)
	spl_ts_all = interpolate.CubicSpline(oms_ts, table_ts.T, axis=0)

	default = {'flat': pre_found_flat, 'empty': pre_found_empty, 'timescape': pre_found_timescape}
	guess = {name: x0.copy() for name, x0 in default.items()}

	def GetMaxLikelihood(model, zmin, tolerance=tlrc):
		H0 = H0model[model]
		imin = int(np.argmax(Z[:, 0] >= zmin))
		Zc = Z[imin:, :]
		cids_c = cids[imin:]
		COVc = COVd[3 * imin:, 3 * imin:]
		N = len(Zc)
		pair_a, pair_b = same_cid_pairs(cids_c)
		e_mb = np.zeros(3 * N, dtype=np.float64)
		e_mb[::3] = 1.0

		if trans_dL:
			correction_term_helio = 5.0 * np.log10((1.0 + Zc[:, 6]) / (1.0 + Zc[:, 0]))
		else:
			correction_term_helio = 0.0

		if model == 'Standardmodel':
			def dL(OM, OL):
				return spl_lcdm_all(np.array([[float(OM), float(OL)]]))[0, imin:]
			cov_params = [2, 5, 9, 4, 7]
			res_params = [2, 5, 8, 3, 6, 0, 1]
		else:
			def dL(OM):
				return spl_ts_all(float(OM))[imin:] * (H0 / c)
			cov_params = [1, 4, 8, 3, 6]
			res_params = [1, 4, 7, 2, 5, 0]

		def MU(*cosm_params):
			dl_ = dL(*cosm_params)
			if np.min(dl_) <= 0.0:
				return np.full(N, 10.0 ** 10)
			return 5.0 * np.log10(c / H0 * dl_) + 25.0 + correction_term_helio

		def COV(A, B, VM, VX, VC):
			block3 = np.array([
				[VM + VX * A**2 + VC * B**2, -VX * A, VC * B],
				[-VX * A, VX, 0.0],
				[VC * B, 0.0, VC],
			])
			cov = COVc.copy()
			cov.reshape(N, 3, N, 3)[pair_a, :, pair_b, :] += block3
			return cov

		def RES0(A, B, M0, X0, C0, *cosm_params):
			res = Zc[:, 1:4] - np.array([M0 - A * X0 + B * C0, X0, C0])
			res[:, 0] -= MU(*cosm_params)
			return res.ravel()

		def m2loglike(pars, cov_params_=cov_params, res_params_=res_params):
			if model == 'Standardmodel':
				bool_pars = pars[0] < 0 or pars[0] > 1.5 or pars[1] < -0.50 or pars[1] > 1.5 or pars[4] < 0 or pars[7] < 0 or pars[9] < 0
			else:
				bool_pars = pars[0] < 0.001 or pars[0] > 0.99 or pars[3] < 0 or pars[6] < 0 or pars[8] < 0

			A_v, B_v, VM_v, VX_v, VC_v = [pars[i] for i in cov_params_]
			sigmay = np.sqrt(max(abs(VM_v) + abs(VX_v) * A_v**2 + abs(VC_v) * B_v**2, 1e-16))
			cov = COV(A_v, B_v, VM_v, VX_v, VC_v)
			try:
				chol_fac = linalg.cho_factor(cov, overwrite_a=True, lower=True)
			except (linalg.LinAlgError, ValueError):
				return 13993.0 * 10.0 ** 20

			r0 = RES0(*[pars[i] for i in res_params_])
			rhs = np.column_stack((r0, e_mb))
			sol = linalg.cho_solve(chol_fac, rhs)
			q_rr = float(np.dot(r0, sol[:, 0]))
			q_r1 = float(np.dot(r0, sol[:, 1]))
			q_11 = float(np.dot(e_mb, sol[:, 1]))

			dmu_hat = -q_r1 / q_11
			chi2_min = q_rr - q_r1 * q_r1 / q_11
			s_half = np.sqrt(0.5 * q_11)
			hw = 3.0 * sigmay
			delta_erf = 0.5 * (special.erf((hw - dmu_hat) * s_half) - special.erf((-hw - dmu_hat) * s_half))
			if delta_erf <= 0.0:
				return 13993.0 * 10.0 ** 20

			part_log = 3.0 * N * np.log(2.0 * np.pi) + np.sum(np.log(np.diag(chol_fac[0]))) * 2.0
			marg_term = 0.5 * np.log(2.0 * np.pi) - 0.5 * np.log(q_11) - np.log(2.0 * hw) + np.log(delta_erf)
			m2val = part_log + chi2_min - 2.0 * marg_term
			if bool_pars:
				m2val += 100.0 * np.sum(np.asarray(pars) ** 2)
			return m2val

		def m2CONSflat(pars):
			return pars[0] + pars[1] - 1.0

		def m2loglike_empty(pars):
			return m2loglike(np.concatenate(([0.0, 0.0], pars)))

		def fit(name, fun, nfixed=0, constraints=()):
			def run(x0):
				res = optimize.minimize(fun, x0[nfixed:], method='SLSQP', constraints=constraints, tol=tolerance)
				res.x = np.concatenate((x0[:nfixed], res.x))
				return res
			res = run(guess[name])
			if warmstart and (not res.success or res.fun >= badfit) and not np.array_equal(guess[name], default[name]):
				retry = run(default[name])
				if retry.fun < res.fun:
					res = retry
			if warmstart and res.success and res.fun < badfit:
				guess[name] = np.array(res.x)
			return res

		if model == 'Standardmodel':
			MCEflat = fit('flat', m2loglike, constraints=({'type': 'eq', 'fun': m2CONSflat},))
			MCEempty = fit('empty', m2loglike_empty, nfixed=2)
			return np.array([MCEflat, MCEempty])
		return fit('timescape', m2loglike)

	def AIC(m2loglike, k):
		return 2 * k + m2loglike

	ts, lcdm, milne, aic, logl_ts, logl_lcdm = [], [], [], [], [], []
	for zmin in zC:
		print('\nredshift cutoff: ', zmin)
		res_lambdaCDM = GetMaxLikelihood('Standardmodel', zmin)
		res_timescape = GetMaxLikelihood('Timescape', zmin)

		aicratio = np.exp(-0.5 * (AIC(res_timescape.fun, 9) - AIC(res_lambdaCDM[0].fun, 9)))
		logl_lcdm.append(res_lambdaCDM[0].fun)
		logl_ts.append(res_timescape.fun)
		aic.append(aicratio)
		ts.append(res_timescape.x)
		lcdm.append(res_lambdaCDM[0].x)
		milne.append(res_lambdaCDM[1].x)

	np.savetxt(prefixsav + 'TS.txt', np.column_stack(ts), delimiter='\t')
	np.savetxt(prefixsav + 'LCDM.txt', np.column_stack(lcdm), delimiter='\t')
	np.savetxt(prefixsav + 'Milne.txt', np.column_stack(milne), delimiter='\t')
	np.savetxt(prefixsav + 'aic.txt', np.column_stack(aic), delimiter='\t')
	np.savetxt(prefixsav + 'logl_lcdm.txt', np.column_stack(logl_lcdm), delimiter='\t')
	np.savetxt(prefixsav + 'logl_ts.txt', np.column_stack(logl_ts), delimiter='\t')


if __name__ == '__main__':
	start = time.time()
	versionname = sys.argv[1] if len(sys.argv) > 1 else '1690jla'
	zcuts = [0.03]
	prefix = 'Pantheon/Build/PP_' + versionname + '_'
	if not os.path.exists(prefix + 'tabledL_lcdm.npy'):
		rundistmod(prefix)
	runfreq(prefix, 'Pantheon/Build/PP_' + versionname + 'marg_', zcuts)
	print((time.time() - start) / 3600.0)
