# -*- coding: utf-8 -*-
"""
Frequentist profile-likelihood scan over Omega_M0 at fixed redshift cut z_min.

Reads and splines the dataset once outside the Omega_M0 grid, couples intrinsic
scatter (block3) across same-CID observations, holds Milne fixed at (0, 0), and
records -2 ln L directly in profile_logl_{lcdm,ts}.txt without float64 underflow.
"""
import sys
import time
import numpy as np
from scipy import interpolate, linalg, optimize

from tripp_woodbury import extract_cids_for_prefix, same_cid_pairs

start = time.time()
versionname = sys.argv[1] if len(sys.argv) > 1 else '1690'
survey = 'Pantheon/Build/PP_' + versionname + '_'
zmin = float(sys.argv[2]) if len(sys.argv) > 2 else 0.075
trans_dL = True
tlrc = 1e-10
c = 299792.458

omega_cut = np.linspace(0.0, 0.65, 101)
omega_cut[0] = 0.001

Z_all = np.loadtxt(survey + 'input.txt')
cids_all = extract_cids_for_prefix(survey, len(Z_all))
COVd_all = np.loadtxt(survey + 'COVd.txt')
orderCMB = np.argsort(Z_all[:, 0])
Z_all = Z_all[orderCMB, :]
cids_all = cids_all[orderCMB]
ord3 = np.column_stack((3 * orderCMB, 3 * orderCMB + 1, 3 * orderCMB + 2)).ravel()
COVd_all = COVd_all[np.ix_(ord3, ord3)]

table_lcdm = np.load(survey + 'tabledL_lcdm.npy')[orderCMB]
table_ts = np.load(survey + 'tabledL_ts.npy')[orderCMB]

imin = int(np.argmax(Z_all[:, 0] >= zmin))
Z = Z_all[imin:, :]
cids = cids_all[imin:]
COVd = COVd_all[3 * imin:, 3 * imin:]
N = len(Z)
pair_a, pair_b = same_cid_pairs(cids)
helio_corr = 5.0 * np.log10((1.0 + Z[:, 6]) / (1.0 + Z[:, 0])) if trans_dL else 0.0

oms = np.linspace(0.0, 1.0, 101)
ols = np.linspace(0.0, 1.0, 101)
idx_flat = np.arange(101)
flat_table = table_lcdm[imin:, idx_flat, 100 - idx_flat]
spl_lcdm_flat = interpolate.CubicSpline(oms, flat_table.T, axis=0)
spl_lcdm_2d = interpolate.RegularGridInterpolator(
	(oms, ols), np.transpose(table_lcdm[imin:], (1, 2, 0)),
	method='cubic', bounds_error=False, fill_value=None,
)
oms_ts = np.linspace(0.00, 0.99, 100)
oms_ts[0] = 0.001
spl_ts = interpolate.CubicSpline(oms_ts, table_ts[imin:].T, axis=0)


def eval_bahamas_m2lnL(mu_vec, A, X0, VX, B, C0, VC, M0, VM):
	if VX < 0 or VC < 0 or VM < 0:
		return 13993.0 * 1e20
	block3 = np.array([
		[VM + VX * A**2 + VC * B**2, -VX * A, VC * B],
		[-VX * A, VX, 0.0],
		[VC * B, 0.0, VC],
	])
	cov = COVd.copy()
	cov.reshape(N, 3, N, 3)[pair_a, :, pair_b, :] += block3
	try:
		chol_fac = linalg.cho_factor(cov, overwrite_a=True, lower=True)
	except (linalg.LinAlgError, ValueError):
		return 13993.0 * 1e20
	res = Z[:, 1:4] - np.array([M0 - A * X0 + B * C0, X0, C0])
	res[:, 0] -= mu_vec
	r = res.ravel()
	return float(3.0 * N * np.log(2.0 * np.pi) + 2.0 * np.sum(np.log(np.diag(chol_fac[0]))) + np.dot(r, linalg.cho_solve(chol_fac, r)))


nuis_init_flat = np.array([0.13366663, 0.09945504, 0.81221477, 3.12377232, -0.02010013, 0.00478604, -19.0416723, 0.01072452])
nuis_init_ts = np.array([0.13111000, 0.09805373, 0.81249462, 3.11785742, -0.01982428, 0.00479507, -19.2988653, 0.01073904])

dl_milne = (c / 66.7) * spl_lcdm_2d(np.array([[0.0, 0.0]]))[0]
mu_milne = 5.0 * np.log10(dl_milne) + 25.0 + helio_corr
res_milne = optimize.minimize(lambda x: eval_bahamas_m2lnL(mu_milne, *x), nuis_init_flat, method='SLSQP', tol=tlrc)
milne_x = np.concatenate(([0.0, 0.0], res_milne.x))

ts, lcdm, milne, aic, logl_ts, logl_lcdm = [], [], [], [], [], []
warm_flat = nuis_init_flat.copy()
warm_ts = nuis_init_ts.copy()

print('===================== FREQUENTIST PROFILE ANALYSIS =====================')
for omega in omega_cut:
	print('Omega ', omega)
	dl_f = (c / 66.7) * spl_lcdm_flat(float(omega))
	mu_f = 5.0 * np.log10(dl_f) + 25.0 + helio_corr
	r_f = optimize.minimize(lambda x: eval_bahamas_m2lnL(mu_f, *x), warm_flat, method='SLSQP', tol=tlrc)
	if r_f.success and r_f.fun < 1e20:
		warm_flat = r_f.x.copy()

	dl_t = spl_ts(float(omega))
	mu_t = 5.0 * np.log10(dl_t) + 25.0 + helio_corr
	r_t = optimize.minimize(lambda x: eval_bahamas_m2lnL(mu_t, *x), warm_ts, method='SLSQP', tol=tlrc)
	if r_t.success and r_t.fun < 1e20:
		warm_ts = r_t.x.copy()

	aic_ratio = np.exp(-0.5 * ((2 * 9 + r_t.fun) - (2 * 9 + r_f.fun)))
	logl_lcdm.append(r_f.fun)
	logl_ts.append(r_t.fun)
	aic.append(aic_ratio)
	ts.append(np.concatenate(([omega], r_t.x)))
	lcdm.append(np.concatenate(([omega, 1.0 - omega], r_f.x)))
	milne.append(milne_x)

prefix = 'Pantheon/Build/'
np.savetxt(prefix + 'profile_TS.txt', np.column_stack(ts), delimiter='\t')
np.savetxt(prefix + 'profile_LCDM.txt', np.column_stack(lcdm), delimiter='\t')
np.savetxt(prefix + 'profile_Milne.txt', np.column_stack(milne), delimiter='\t')
np.savetxt(prefix + 'profile_aic.txt', np.column_stack(aic), delimiter='\t')
np.savetxt(prefix + 'profile_logl_lcdm.txt', np.column_stack(logl_lcdm), delimiter='\t')
np.savetxt(prefix + 'profile_logl_ts.txt', np.column_stack(logl_ts), delimiter='\t')

print((time.time() - start) / 3600.0)
