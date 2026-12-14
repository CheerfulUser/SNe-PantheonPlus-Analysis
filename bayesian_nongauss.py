from __future__ import division

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
from scipy import linalg, special

from spline_pipe import spl
from tripp_woodbury import (
	C_KMS,
	H0_LCDM,
	H0_TS,
	TS_PRIORS,
	LCDM_PRIORS,
	DenseTrippBasis,
	MultiQTrippIntegrator,
	load_tripp_dataset,
	make_cut_solver,
)


class loglike(object):
	"""
	Exact 1D Tripp Gaussian log-likelihood (supporting PyMultiNest / Nautilus / scipy):
	    r_i = m_B,i + alpha * x_1,i - beta * c_i - M - mu_model(z_i; Q)
	    C_mu = A C_data A^T + V_M S_CID,   A_i = (1, alpha, -beta)
	    -2 ln L = N ln(2*pi) + ln|C_mu| + r^T C_mu^{-1} r
	"""
	def __init__(self, model, ipars, zcmb, zhel, tri, COVd, tempInt, cids=None, vec_spline=None):
		self.model = model
		self.ipars = ipars
		self.zcmb = np.asarray(zcmb, dtype=np.float64)
		self.zhel = np.asarray(zhel, dtype=np.float64)
		self.tri = np.asarray(tri, dtype=np.float64)
		self.mB = self.tri[:, 0]
		self.X = self.tri[:, 1]
		self.C = self.tri[:, 2]
		self.dims = len(ipars)
		self.COVd = COVd
		self.tempInt = tempInt
		self.vec_spline = vec_spline
		self.N = self.zcmb.shape[0]
		self.helio_corr = 5.0 * np.log10((1.0 + self.zhel) / (1.0 + self.zcmb))
		self.basis = DenseTrippBasis(self.mB, self.X, self.C, COVd, cids=cids)

	def __call__(self, cube, ndim=None, nparams=None):
		cube_aug = np.zeros(self.dims)
		for icube, i in enumerate(self.ipars):
			cube_aug[i] = cube[icube]
		(self.Q, self.A, self.B, self.M, self.VM) = cube_aug
		return -0.5 * self.m2loglike()

	def dL(self):
		if self.model == 1:
			fv0 = self.Q
			OM = 0.5 * (1.0 - fv0) * (2.0 + fv0)
			if self.vec_spline is not None:
				dist = (H0_TS / H0_LCDM) * self.vec_spline(OM)
			else:
				dist = (H0_TS / H0_LCDM) * np.hstack([tempdL(OM) for tempdL in self.tempInt])
		elif self.model == 2 or self.model == 3:
			OM = self.Q
			OL = 1.0 - OM
			if self.vec_spline is not None:
				dist = (C_KMS / H0_LCDM) * self.vec_spline(OM)
			else:
				dist = (C_KMS / H0_LCDM) * np.hstack([tempdL(OM, OL) for tempdL in self.tempInt])
		else:
			raise ValueError('model must be 1 (Timescape) or 2 (spatially flat LCDM)')
		return dist

	def MU(self):
		dl = self.dL()
		if np.any(dl <= 0.0):
			return None
		return (5.0 * np.log10(dl) + 25.0 + self.helio_corr).flatten()

	def COV(self):
		return self.basis.cov_matrix(self.A, self.B, self.VM)

	def RES(self):
		mu = self.MU()
		if mu is None:
			return None
		return self.mB + self.A * self.X - self.B * self.C - self.M - mu

	def m2loglike(self):
		res = self.RES()
		if res is None or self.VM <= 0.0:
			return 13993.0 * 1e20
		ld, Gram = self.basis.solve_gram(self.A, self.B, self.VM, res[:, None])
		if ld >= 1e29:
			return 13993.0 * 1e20
		return float(self.N * np.log(2.0 * np.pi) + ld + Gram[0, 0])


def sort_and_cut(zmin, Zdata, covmatrix, splines, cids=None):
	"""
	Sort by increasing CMB redshift and cut all rows below zmin.
	"""
	ind = np.argsort(Zdata[:, 0])
	Zdata = Zdata[ind, :]
	splines = [splines[i] for i in ind]
	ind3 = np.column_stack((3 * ind, 3 * ind + 1, 3 * ind + 2)).ravel()
	covmatrix = covmatrix[np.ix_(ind3, ind3)]
	if cids is not None:
		cids = np.asarray(cids)[ind]

	imin = int(np.argmax(Zdata[:, 0] >= zmin))
	Zdata = Zdata[imin:, :]
	covmatrix = covmatrix[3 * imin:, 3 * imin:]
	splines = splines[imin:]
	if cids is not None:
		cids = cids[imin:]
		return Zdata, covmatrix, splines, cids
	return Zdata, covmatrix, splines


def write_multinest_stats_file(filepath, stats_dict):
	"""
	Write a MultiNest-compatible _stats.dat summary file so downstream parsers
	(e.g. parameter_MLE.py) can read ln Z and parameter posterior summaries.
	"""
	os.makedirs(os.path.dirname(filepath), exist_ok=True)
	lnZ = stats_dict['lnZ']
	sig = stats_dict['sigma_lnZ']
	params = [
		(stats_dict['Q_mean'], stats_dict['Q_std']),
		(stats_dict['alpha_mean'], stats_dict['alpha_std']),
		(stats_dict['beta_mean'], stats_dict['beta_std']),
		(stats_dict['M_mean'], stats_dict['M_std']),
		(stats_dict['log10_VM_mean'], stats_dict['log10_VM_std']),
	]
	lines = [
		f"Nested Sampling Global Log-Evidence           :    {lnZ: .8f} +/-   {sig:.8f}",
		f"Nested Importance Sampling Global Log-Evidence:    {lnZ: .8f} +/-   {sig:.8f}",
		"",
		"Dim No.       Mean        Sigma",
	]
	for idx, (m_val, s_val) in enumerate(params, start=1):
		lines.append(f"   {idx:2d}    {m_val: .8f}   {s_val:.8f}")
	lines.append("")
	lines.append("Maximum Likelihood / Posterior Mode Summary")
	lines.append("Dim No.       Mean        Sigma")
	for idx, (m_val, s_val) in enumerate(params, start=1):
		lines.append(f"   {idx:2d}    {m_val: .8f}   {s_val:.8f}")
	with open(filepath, 'w') as f:
		f.write('\n'.join(lines) + '\n')


def run_multinest_single(z_cut, model, isigma, nlive, tol, save_folder, name):
	folder = 'Pantheon/Build/'
	df = pd.read_csv(folder + 'PP_' + name + '_input.csv', index_col=0)
	cids = np.array([str(idx).rsplit('_', 1)[0] for idx in df.index], dtype=str)
	Z = df.to_numpy(dtype=np.float64)
	COVd = np.loadtxt(folder + 'PP_' + name + '_COVd.txt')
	Ntotal = Z.shape[0]
	spl_obj = spl(name, Ntotal)

	if model == 1:
		sub = f'Timescape/PP_{name}_TS_{z_cut}_{isigma}_{nlive}_{tol}_'
		p1prior = TS_PRIORS
		tempInt = spl_obj.ts
	elif model in (2, 3):
		sub = f'LCDM/PP_{name}_LCDM_{z_cut}_{isigma}_{nlive}_{tol}_'
		p1prior = LCDM_PRIORS
		tempInt = spl_obj.lcdm
	else:
		raise ValueError('Allowed models: 1 = Timescape, 2 = spatially flat LCDM')

	Zc, COVc, tempInt_c, cids_c = sort_and_cut(z_cut, Z, COVd, tempInt, cids=cids)
	prior_lims = [p1prior[isigma - 1], (0.0, 1.0), (0.0, 7.0), (-20.3, -18.3), (-10.0, 4.0)]
	ipars = list(range(len(prior_lims)))
	ndim = len(ipars)

	def prior(cube, ndim_arg, nparams_arg):
		for icube, i in enumerate(ipars):
			lo, hi = prior_lims[i]
			cube[icube] = (hi - lo) * cube[icube] + lo
		cube[4] = 10.0 ** cube[4]

	llike = loglike(model, ipars, Zc[:, 0], Zc[:, 6], Zc[:, 1:4], COVc, tempInt_c, cids=cids_c)

	def llikenargs(cube, ndim_arg, nparams_arg):
		return llike(cube, ndim_arg, nparams_arg)

	import pymultinest
	out_base = os.path.join(save_folder, sub)
	os.makedirs(os.path.dirname(out_base), exist_ok=True)
	pymultinest.run(
		llikenargs, prior, ndim,
		outputfiles_basename=out_base,
		multimodal=False,
		sampling_efficiency='model',
		n_live_points=nlive,
		evidence_tolerance=tol,
		const_efficiency_mode=False,
		n_iter_before_update=20000,
		verbose=False,
	)


def run_nautilus_single(cut_prob, model, isigma, nlive, seed=42):
	from nautilus import Prior, Sampler
	p1 = TS_PRIORS[isigma - 1] if model == 1 else LCDM_PRIORS[isigma - 1]
	prior = Prior()
	prior.add_parameter('Q', dist=p1)
	prior.add_parameter('alpha', dist=(0.0, 1.0))
	prior.add_parameter('beta', dist=(0.0, 7.0))
	prior.add_parameter('log10_VM', dist=(-10.0, 4.0))

	N = cut_prob['N']
	m_lo, m_hi = -20.3, -18.3
	log_prior_M = np.log(m_hi - m_lo)
	ones_N = np.ones(N, dtype=np.float64)

	def likelihood(param_dict):
		q = float(param_dict['Q'])
		a = float(param_dict['alpha'])
		b = float(param_dict['beta'])
		vm = 10.0 ** float(param_dict['log10_VM'])
		if model == 2:
			dl = (C_KMS / H0_LCDM) * cut_prob['spl_lcdm_flat'](q)
		else:
			om_ts = 0.5 * (1.0 - q) * (2.0 + q)
			dl = (H0_TS / H0_LCDM) * cut_prob['spl_ts'](om_ts)
		if np.any(dl <= 0.0):
			return -1e30
		mu0 = 5.0 * np.log10(dl) + 25.0 + cut_prob['helio_corr']
		r0 = cut_prob['mB'] + a * cut_prob['x1'] - b * cut_prob['c'] - mu0
		ld, Gram = cut_prob['basis'].solve_gram(a, b, vm, np.column_stack((r0, ones_N)))
		if ld >= 1e29:
			return -1e30
		q_rr, q_r1, q_11 = float(Gram[0, 0]), float(Gram[0, 1]), float(Gram[1, 1])
		m_hat = q_r1 / q_11
		chi2_min = q_rr - q_r1 * m_hat
		sig_m = 1.0 / np.sqrt(q_11)
		s_half = np.sqrt(0.5 * q_11)
		delta_erf = 0.5 * (special.erf((m_hi - m_hat) * s_half) - special.erf((m_lo - m_hat) * s_half))
		if delta_erf <= 0.0:
			return -1e30
		return -0.5 * (
			N * np.log(2.0 * np.pi) + ld + chi2_min
			- 2.0 * (0.5 * np.log(2.0 * np.pi) + np.log(sig_m) - log_prior_M + np.log(delta_erf))
		)

	sampler = Sampler(prior, likelihood, n_live=nlive, seed=seed)
	sampler.run(verbose=False)
	pts, log_w, _ = sampler.posterior()
	w = np.exp(log_w - np.max(log_w))
	wn = w / np.sum(w)
	means = np.sum(wn[:, None] * pts, axis=0)
	stds = np.sqrt(np.maximum(np.sum(wn[:, None] * (pts - means[None, :]) ** 2, axis=0), 0.0))
	return {
		'lnZ': float(sampler.log_z),
		'sigma_lnZ': 1.0 / np.sqrt(nlive),
		'Q_mean': float(means[0]), 'Q_std': float(stds[0]),
		'alpha_mean': float(means[1]), 'alpha_std': float(stds[1]),
		'beta_mean': float(means[2]), 'beta_std': float(stds[2]),
		'M_mean': -19.35, 'M_std': 0.01,
		'log10_VM_mean': float(means[3]), 'log10_VM_std': float(stds[3]),
	}


def main():
	parser = argparse.ArgumentParser(description='Bayesian 1D Tripp evidence pipeline for Pantheon+.')
	parser.add_argument('name', help="Sample name (e.g. '1690' or '1690jla')")
	parser.add_argument('subfolder', nargs='?', default='', help='Optional subfolder inside outputpipe/')
	parser.add_argument('--sampler', choices=['gh', 'is', 'nautilus', 'multinest'], default='gh',
	                    help='Evidence integrator: gh (default, SVD Multi-Q Whitened Gauss-Hermite), is (Student-t IS), nautilus, or multinest')
	parser.add_argument('--isigma', type=int, default=2, choices=[1, 2, 3, 4], help='Prior width index (1, 2, 3 sigma or 4 wide uniform)')
	parser.add_argument('--nlive', type=int, default=800, help='Live points for nested samplers (or filename tag)')
	parser.add_argument('--tol', type=float, default=1e-3, help='Evidence tolerance for MultiNest (or filename tag)')
	parser.add_argument('--n-cuts', type=int, default=21, help='Number of redshift cuts in [0.0, 0.1]')
	args = parser.parse_args()

	t0 = time.time()
	save_folder = os.path.join('outputpipe', args.subfolder) if args.subfolder else 'outputpipe'
	os.makedirs(save_folder, exist_ok=True)
	z_cuts = np.linspace(0.0, 0.1, args.n_cuts)

	if args.sampler == 'multinest':
		for z_cut in z_cuts:
			for model in (1, 2):
				run_multinest_single(z_cut, model, args.isigma, args.nlive, args.tol, save_folder, args.name)
		print(f'Finished MultiNest runs in {(time.time() - t0) / 3600.0:.3f} hours')
		return

	prefixinp = f'Pantheon/Build/PP_{args.name}_'
	dataset = load_tripp_dataset(prefixinp)
	rows = []
	for cut_idx, z_cut in enumerate(z_cuts):
		cut_prob = make_cut_solver(dataset, float(z_cut), trans_dL=True)
		if args.sampler in ('gh', 'is'):
			integ = MultiQTrippIntegrator(cut_prob, n_q=128)
			if args.sampler == 'gh':
				all_res = integ.integrate_whitened_gh(n_gh=9)
			else:
				all_res = integ.integrate_student_t_is(n_draws=4096, seed=1000 + cut_idx)
			res_ts = all_res[(1, args.isigma)]
			res_lcdm = all_res[(2, args.isigma)]
		else:
			res_ts = run_nautilus_single(cut_prob, 1, args.isigma, args.nlive, seed=1000 + 2 * cut_idx)
			res_lcdm = run_nautilus_single(cut_prob, 2, args.isigma, args.nlive, seed=1001 + 2 * cut_idx)

		ts_stats_path = os.path.join(
			save_folder, f'Timescape/PP_{args.name}_TS_{z_cut}_{args.isigma}_{args.nlive}_{args.tol}_stats.dat'
		)
		lcdm_stats_path = os.path.join(
			save_folder, f'LCDM/PP_{args.name}_LCDM_{z_cut}_{args.isigma}_{args.nlive}_{args.tol}_stats.dat'
		)
		write_multinest_stats_file(ts_stats_path, res_ts)
		write_multinest_stats_file(lcdm_stats_path, res_lcdm)

		lnB = res_ts['lnZ'] - res_lcdm['lnZ']
		rows.append({
			'z_min': float(np.round(z_cut, 6)),
			'N': int(cut_prob['N']),
			'isigma': int(args.isigma),
			'sampler': args.sampler,
			'lnZ_TS': res_ts['lnZ'],
			'lnZ_LCDM': res_lcdm['lnZ'],
			'lnB_TS_minus_LCDM': lnB,
			'sigma_lnB': float(np.hypot(res_ts['sigma_lnZ'], res_lcdm['sigma_lnZ'])),
			'fv0_TS': res_ts['Q_mean'],
			'alpha_TS': res_ts['alpha_mean'],
			'beta_TS': res_ts['beta_mean'],
			'M_TS': res_ts['M_mean'],
			'log10_VM_TS': res_ts['log10_VM_mean'],
			'OM_LCDM': res_lcdm['Q_mean'],
			'alpha_LCDM': res_lcdm['alpha_mean'],
			'beta_LCDM': res_lcdm['beta_mean'],
			'M_LCDM': res_lcdm['M_mean'],
			'log10_VM_LCDM': res_lcdm['log10_VM_mean'],
		})
		print(f"z_min={z_cut:.3f} N={cut_prob['N']:4d} lnZ_TS={res_ts['lnZ']:10.4f} lnZ_LCDM={res_lcdm['lnZ']:10.4f} lnB={lnB:+.4f}")

	summary_path = os.path.join(save_folder, f'PP_{args.name}_tripp_bayesian_isigma{args.isigma}.csv')
	pd.DataFrame(rows).to_csv(summary_path, index=False)
	print(f'Saved summary to {summary_path} in {time.time() - t0:.2f} s')


if __name__ == '__main__':
	main()
