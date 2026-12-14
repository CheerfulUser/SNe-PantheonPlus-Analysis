"""
Fast, exact 1D Tripp covariance and likelihood solvers for Pantheon+ and JLA.

Implements:
1. Exact 1D Tripp variance propagation (Brout et al. 2022; Dam et al. 2017):
       mu_obs,i = m_B,i + alpha * x_1,i - beta * c_i - M_0
       C_mu(alpha, beta, V_M) = A(alpha, beta) C_data A(alpha, beta)^T + V_M S_CID
   where A_i = (1, alpha, -beta) on each 3x3 supernova block and S_CID[i, j] = 1
   when observations i and j belong to the same physical supernova CID (0 otherwise).
2. Woodbury + CID-block solver exploiting C_data = D_CID + G G^T (1410 scalar SNe,
   125 duplicate-SN blocks of multiplicity 2..4, and rank-14 FITOPT systematics G),
   evaluating exact log|C_mu| and quadratic forms in ~0.11 ms (Numba) or ~0.6 ms (NumPy).
3. Dense 6-basis-matrix solver for general 3N x 3N covariance files (_COVd.txt) when
   a decomposed _bundle.npz is not available (e.g. JLA).
4. Analytic Gaussian / erf marginalization and GLS profiling over M_0, plus
   SVD-compressed Multi-Q 3D Whitened Gauss-Hermite quadrature and Laplace-Student-t
   importance sampling for rapid Bayesian evidence integration.
"""
import os
import time
import numpy as np
import pandas as pd
from scipy import interpolate, linalg, optimize, special

try:
	import numba as nb
	HAS_NUMBA = True
except ImportError:
	HAS_NUMBA = False

C_KMS = 299792.458
H0_LCDM = 66.7
H0_TS = 61.7
M_PRIOR_BOUNDS = (-20.3, -18.3)
TS_PRIORS = [(0.588, 0.765), (0.500, 0.799), (0.378, 0.826), (0.001, 0.999)]
LCDM_PRIORS = [(0.162, 0.392), (0.143, 0.487), (0.124, 0.665), (0.001, 0.999)]


def extract_cids_for_prefix(prefixinp, n_rows):
	"""
	Load supernova CID labels for a sample prefix (e.g. 'Pantheon/Build/PP_1690_')
	from '<prefixinp>input.csv' if available. Falls back to unique per-row IDs
	when no CSV is present (e.g. JLA, which has zero duplicate survey rows).
	"""
	csv_path = prefixinp + 'input.csv'
	if os.path.exists(csv_path):
		df = pd.read_csv(csv_path, index_col=0)
		if len(df) == n_rows:
			return np.array([str(idx).rsplit('_', 1)[0] for idx in df.index], dtype=str)
	return np.array([f'SN_{i}' for i in range(n_rows)], dtype=str)


def same_cid_pairs(cids):
	"""
	Return index arrays (pair_a, pair_b) of all (i, j) pairs (including diagonal i == j)
	that share the same CID, so block3 or V_M can be added in place across duplicate SNe.
	"""
	same = (cids[:, None] == cids[None, :])
	return np.nonzero(same)


def _woodbury_gram_py(
	a, b, vm, R_tail, Gm, Gx, Gc, single_idx, v_mm, v_xx, v_cc, c_mx, c_mc, c_xc,
	idx2, B2_mm, B2_xx, B2_cc, B2_mx, B2_mc, B2_xc,
	idx3, B3_mm, B3_xx, B3_cc, B3_mx, B3_mc, B3_xc,
	idx4, B4_mm, B4_xx, B4_cc, B4_mx, B4_mc, B4_xc,
):
	n = R_tail.shape[0]
	k = Gm.shape[1]
	ntail = R_tail.shape[1]
	if vm <= 0.0:
		return 1e30, np.zeros((ntail, ntail))
	W = Gm + a * Gx - b * Gc
	RHS = np.hstack((W, R_tail))
	Dinv = np.empty_like(RHS)

	d_single = (
		v_mm[single_idx]
		+ a * a * v_xx[single_idx]
		+ b * b * v_cc[single_idx]
		+ 2.0 * a * c_mx[single_idx]
		- 2.0 * b * c_mc[single_idx]
		- 2.0 * a * b * c_xc[single_idx]
		+ vm
	)
	if np.any(d_single <= 0.0):
		return 1e30, np.zeros((ntail, ntail))
	logdet_D = float(np.sum(np.log(d_single)))
	Dinv[single_idx] = RHS[single_idx] / d_single[:, None]

	for tup_idx, Bm, Bx, Bc, Bmx, Bmc, Bxc in (
		(idx2, B2_mm, B2_xx, B2_cc, B2_mx, B2_mc, B2_xc),
		(idx3, B3_mm, B3_xx, B3_cc, B3_mx, B3_mc, B3_xc),
		(idx4, B4_mm, B4_xx, B4_cc, B4_mx, B4_mc, B4_xc),
	):
		for bi in range(tup_idx.shape[0]):
			idxs = tup_idx[bi]
			Blk = Bm[bi] + a * a * Bx[bi] + b * b * Bc[bi] + a * Bmx[bi] - b * Bmc[bi] - a * b * Bxc[bi] + vm
			try:
				L = np.linalg.cholesky(Blk)
			except np.linalg.LinAlgError:
				return 1e30, np.zeros((ntail, ntail))
			logdet_D += 2.0 * float(np.sum(np.log(np.diag(L))))
			Dinv[idxs] = np.linalg.solve(Blk, RHS[idxs])

	Wt_Dinv = W.T @ Dinv
	Cap = np.eye(k) + Wt_Dinv[:, :k]
	try:
		L_cap = np.linalg.cholesky(Cap)
	except np.linalg.LinAlgError:
		return 1e30, np.zeros((ntail, ntail))
	logdet_C = logdet_D + 2.0 * float(np.sum(np.log(np.diag(L_cap))))
	V = Wt_Dinv[:, k:]
	Gram = R_tail.T @ Dinv[:, k:] - V.T @ np.linalg.solve(Cap, V)
	return logdet_C, Gram


if HAS_NUMBA:
	@nb.njit(fastmath=False)
	def _woodbury_gram_nb(
		a, b, vm, R_tail, Gm, Gx, Gc, single_idx, v_mm, v_xx, v_cc, c_mx, c_mc, c_xc,
		idx2, B2_mm, B2_xx, B2_cc, B2_mx, B2_mc, B2_xc,
		idx3, B3_mm, B3_xx, B3_cc, B3_mx, B3_mc, B3_xc,
		idx4, B4_mm, B4_xx, B4_cc, B4_mx, B4_mc, B4_xc,
	):
		n = R_tail.shape[0]
		k = Gm.shape[1]
		ntail = R_tail.shape[1]
		if vm <= 0.0:
			return 1e30, np.zeros((ntail, ntail))
		ncols = k + ntail
		W = Gm + a * Gx - b * Gc
		RHS = np.empty((n, ncols))
		RHS[:, :k] = W
		RHS[:, k:] = R_tail

		Dinv = np.empty((n, ncols))
		logdet_D = 0.0

		for ii in range(single_idx.shape[0]):
			s = single_idx[ii]
			d = (
				v_mm[s] + a * a * v_xx[s] + b * b * v_cc[s]
				+ 2.0 * a * c_mx[s] - 2.0 * b * c_mc[s] - 2.0 * a * b * c_xc[s] + vm
			)
			if d <= 0.0:
				return 1e30, np.zeros((ntail, ntail))
			logdet_D += np.log(d)
			inv_d = 1.0 / d
			for col in range(ncols):
				Dinv[s, col] = RHS[s, col] * inv_d

		for tup_idx, Bm, Bx, Bc, Bmx, Bmc, Bxc in (
			(idx2, B2_mm, B2_xx, B2_cc, B2_mx, B2_mc, B2_xc),
			(idx3, B3_mm, B3_xx, B3_cc, B3_mx, B3_mc, B3_xc),
			(idx4, B4_mm, B4_xx, B4_cc, B4_mx, B4_mc, B4_xc),
		):
			for bi in range(tup_idx.shape[0]):
				idxs = tup_idx[bi]
				nu = idxs.shape[0]
				Blk = Bm[bi] + a * a * Bx[bi] + b * b * Bc[bi] + a * Bmx[bi] - b * Bmc[bi] - a * b * Bxc[bi] + vm
				L = np.linalg.cholesky(Blk)
				for d_i in range(nu):
					logdet_D += 2.0 * np.log(L[d_i, d_i])
				sub_rhs = np.empty((nu, ncols))
				for r_loc in range(nu):
					for col in range(ncols):
						sub_rhs[r_loc, col] = RHS[idxs[r_loc], col]
				sol = np.linalg.solve(Blk, sub_rhs)
				for r_loc in range(nu):
					for col in range(ncols):
						Dinv[idxs[r_loc], col] = sol[r_loc, col]

		Wt_Dinv = W.T @ Dinv
		Cap = np.eye(k) + Wt_Dinv[:, :k]
		L_cap = np.linalg.cholesky(Cap)
		logdet_C = logdet_D
		for d_i in range(k):
			logdet_C += 2.0 * np.log(L_cap[d_i, d_i])

		V = np.ascontiguousarray(Wt_Dinv[:, k:])
		Cap_inv_V = np.linalg.solve(Cap, V)
		R_t = np.ascontiguousarray(RHS[:, k:])
		D_t = np.ascontiguousarray(Dinv[:, k:])
		Gram = R_t.T @ D_t - V.T @ Cap_inv_V
		return logdet_C, Gram

	woodbury_gram = _woodbury_gram_nb
else:
	woodbury_gram = _woodbury_gram_py


class WoodburyTrippBasis:
	"""
	O(N K^2 + K^3) Woodbury solver for the corrected 1D Tripp covariance from a
	decomposed Pantheon+ bundle (C_fit, s2_stat, G, cids).
	"""
	def __init__(self, mB, x1, c_col, cids, C_fit, s2_stat, G):
		self.N = len(mB)
		self.K = G.shape[2]
		self.mB = np.ascontiguousarray(mB, dtype=np.float64)
		self.x1 = np.ascontiguousarray(x1, dtype=np.float64)
		self.c = np.ascontiguousarray(c_col, dtype=np.float64)
		self.Gm = np.ascontiguousarray(G[:, 0, :], dtype=np.float64)
		self.Gx = np.ascontiguousarray(G[:, 1, :], dtype=np.float64)
		self.Gc = np.ascontiguousarray(G[:, 2, :], dtype=np.float64)

		self.v_mm = C_fit[:, 0, 0].astype(np.float64).copy()
		self.v_xx = C_fit[:, 1, 1].astype(np.float64).copy()
		self.v_cc = C_fit[:, 2, 2].astype(np.float64).copy()
		self.c_mx = C_fit[:, 0, 1].astype(np.float64).copy()
		self.c_mc = C_fit[:, 0, 2].astype(np.float64).copy()
		self.c_xc = C_fit[:, 1, 2].astype(np.float64).copy()

		_, inv_cid, counts = np.unique(cids, return_inverse=True, return_counts=True)
		self.single_idx = np.ascontiguousarray(np.flatnonzero(counts[inv_cid] == 1), dtype=np.int64)
		self.v_mm[self.single_idx] += s2_stat[self.single_idx]

		multi_groups = {}
		for g_id in np.flatnonzero(counts >= 2):
			idx = np.flatnonzero(inv_cid == g_id)
			multi_groups.setdefault(len(idx), []).append(idx)

		self.blocks = {}
		for nu in (2, 3, 4):
			idx_list = multi_groups.get(nu, [])
			if not idx_list:
				empty_idx = np.zeros((0, nu), dtype=np.int64)
				empty_mat = np.zeros((0, nu, nu), dtype=np.float64)
				self.blocks[nu] = (empty_idx, empty_mat, empty_mat, empty_mat, empty_mat, empty_mat, empty_mat)
				continue
			idx_arr = np.array(idx_list, dtype=np.int64)
			B = len(idx_arr)
			B_mm = np.zeros((B, nu, nu), dtype=np.float64)
			B_xx = np.zeros((B, nu, nu), dtype=np.float64)
			B_cc = np.zeros((B, nu, nu), dtype=np.float64)
			B_mx = np.zeros((B, nu, nu), dtype=np.float64)
			B_mc = np.zeros((B, nu, nu), dtype=np.float64)
			B_xc = np.zeros((B, nu, nu), dtype=np.float64)
			for b_i, idx in enumerate(idx_arr):
				for loc, r_i in enumerate(idx):
					B_mm[b_i, loc, loc] += C_fit[r_i, 0, 0]
					B_xx[b_i, loc, loc] += C_fit[r_i, 1, 1]
					B_cc[b_i, loc, loc] += C_fit[r_i, 2, 2]
					B_mx[b_i, loc, loc] += 2.0 * C_fit[r_i, 0, 1]
					B_mc[b_i, loc, loc] += 2.0 * C_fit[r_i, 0, 2]
					B_xc[b_i, loc, loc] += 2.0 * C_fit[r_i, 1, 2]
				for loc_a, r_a in enumerate(idx):
					for loc_b, r_b in enumerate(idx):
						B_mm[b_i, loc_a, loc_b] += 0.5 * (s2_stat[r_a] + s2_stat[r_b])
				dm = self.mB[idx] - self.mB[idx].mean()
				dx = self.x1[idx] - self.x1[idx].mean()
				dc = self.c[idx] - self.c[idx].mean()
				B_mm[b_i] += np.outer(dm, dm)
				B_xx[b_i] += np.outer(dx, dx)
				B_cc[b_i] += np.outer(dc, dc)
				B_mx[b_i] += np.outer(dm, dx) + np.outer(dx, dm)
				B_mc[b_i] += np.outer(dm, dc) + np.outer(dc, dm)
				B_xc[b_i] += np.outer(dx, dc) + np.outer(dc, dx)
			self.blocks[nu] = (idx_arr, B_mm, B_xx, B_cc, B_mx, B_mc, B_xc)

	def solve_gram(self, a, b, vm, R_tail):
		return woodbury_gram(
			float(a), float(b), float(vm), np.ascontiguousarray(R_tail, dtype=np.float64),
			self.Gm, self.Gx, self.Gc, self.single_idx,
			self.v_mm, self.v_xx, self.v_cc, self.c_mx, self.c_mc, self.c_xc,
			*self.blocks[2], *self.blocks[3], *self.blocks[4],
		)


class DenseTrippBasis:
	"""
	Exact N x N 6-basis-matrix 1D Tripp solver for general 3N x 3N _COVd.txt inputs
	when no decomposed _bundle.npz file is present.
	"""
	def __init__(self, mB, x1, c_col, COVd_3N, cids=None):
		N = len(mB)
		self.N = N
		self.mB = np.ascontiguousarray(mB, dtype=np.float64)
		self.x1 = np.ascontiguousarray(x1, dtype=np.float64)
		self.c = np.ascontiguousarray(c_col, dtype=np.float64)
		C4 = COVd_3N.reshape(N, 3, N, 3)
		self.C_mm = np.ascontiguousarray(C4[:, 0, :, 0], dtype=np.float64)
		self.C_xx = np.ascontiguousarray(C4[:, 1, :, 1], dtype=np.float64)
		self.C_cc = np.ascontiguousarray(C4[:, 2, :, 2], dtype=np.float64)
		self.C_mx_sym = np.ascontiguousarray(C4[:, 0, :, 1] + C4[:, 1, :, 0], dtype=np.float64)
		self.C_mc_sym = np.ascontiguousarray(C4[:, 0, :, 2] + C4[:, 2, :, 0], dtype=np.float64)
		self.C_xc_sym = np.ascontiguousarray(C4[:, 1, :, 2] + C4[:, 2, :, 1], dtype=np.float64)
		if cids is None:
			self.S_cid = np.eye(N, dtype=np.float64)
		else:
			self.S_cid = (cids[:, None] == cids[None, :]).astype(np.float64)

	def cov_matrix(self, a, b, vm):
		return (
			self.C_mm
			+ (a * a) * self.C_xx
			+ (b * b) * self.C_cc
			+ a * self.C_mx_sym
			- b * self.C_mc_sym
			- (a * b) * self.C_xc_sym
			+ vm * self.S_cid
		)

	def solve_gram(self, a, b, vm, R_tail):
		ntail = R_tail.shape[1]
		if vm <= 0.0:
			return 1e30, np.zeros((ntail, ntail))
		C_mu = self.cov_matrix(a, b, vm)
		try:
			chol = linalg.cho_factor(C_mu, overwrite_a=True, lower=True)
		except (linalg.LinAlgError, ValueError):
			return 1e30, np.zeros((ntail, ntail))
		logdet_C = 2.0 * float(np.sum(np.log(np.diag(chol[0]))))
		Gram = R_tail.T @ linalg.cho_solve(chol, R_tail)
		return logdet_C, Gram


def load_tripp_dataset(prefixinp):
	"""
	Load sorted (by zCMB) supernova vectors, distance splines, and either a fast
	WoodburyTrippBasis (if '<prefixinp>bundle.npz' exists) or a DenseTrippBasis
	from '<prefixinp>COVd.txt'.
	"""
	bundle_path = prefixinp + 'bundle.npz'
	table_lcdm_path = prefixinp + 'tabledL_lcdm.npy'
	table_ts_path = prefixinp + 'tabledL_ts.npy'

	if os.path.exists(bundle_path):
		b = np.load(bundle_path, allow_pickle=False)
		zcmb = b['zcmb'].astype(np.float64)
		zhel = b['zhel'].astype(np.float64)
		mB = b['mB'].astype(np.float64)
		x1 = b['x1'].astype(np.float64)
		c_col = b['c'].astype(np.float64)
		cids = b['cids'].astype(str)
		C_fit = b['C_fit'].astype(np.float64)
		s2_stat = b['s2_stat'].astype(np.float64)
		G = b['G'].astype(np.float64)
		order_from_lex = b['order_from_lex'].astype(np.int64)
		mode = 'woodbury'
	else:
		Z_raw = np.loadtxt(prefixinp + 'input.txt')
		cids_raw = extract_cids_for_prefix(prefixinp, len(Z_raw))
		COVd_raw = np.loadtxt(prefixinp + 'COVd.txt')
		order_from_lex = np.argsort(Z_raw[:, 0])
		Z = Z_raw[order_from_lex]
		cids = cids_raw[order_from_lex]
		ord3 = np.column_stack((3 * order_from_lex, 3 * order_from_lex + 1, 3 * order_from_lex + 2)).ravel()
		COVd_sorted = COVd_raw[np.ix_(ord3, ord3)]
		zcmb = Z[:, 0].astype(np.float64)
		mB = Z[:, 1].astype(np.float64)
		x1 = Z[:, 2].astype(np.float64)
		c_col = Z[:, 3].astype(np.float64)
		zhel = Z[:, 6].astype(np.float64)
		C_fit = s2_stat = G = None
		mode = 'dense'

	table_lcdm = np.load(table_lcdm_path)[order_from_lex]
	table_ts = np.load(table_ts_path)[order_from_lex]

	return {
		'mode': mode,
		'zcmb': zcmb,
		'zhel': zhel,
		'mB': mB,
		'x1': x1,
		'c': c_col,
		'cids': cids,
		'C_fit': C_fit,
		's2_stat': s2_stat,
		'G': G,
		'COVd_sorted': None if mode == 'woodbury' else COVd_sorted,
		'table_lcdm': table_lcdm,
		'table_ts': table_ts,
	}


def make_cut_solver(dataset, z_cut, trans_dL=True):
	"""
	Slice a loaded Tripp dataset at z_CMB >= z_cut and construct its basis solver
	and vectorized distance splines.
	"""
	zcmb_all = dataset['zcmb']
	imin = int(np.argmax(zcmb_all >= z_cut))
	zcmb = zcmb_all[imin:]
	zhel = dataset['zhel'][imin:]
	mB = dataset['mB'][imin:]
	x1 = dataset['x1'][imin:]
	c_col = dataset['c'][imin:]
	cids = dataset['cids'][imin:]
	N = len(zcmb)

	helio_corr = 5.0 * np.log10((1.0 + zhel) / (1.0 + zcmb)) if trans_dL else np.zeros(N)

	oms_lcdm = np.linspace(0.0, 1.0, 101)
	idx_flat = np.arange(101)
	sub_lcdm = dataset['table_lcdm'][imin:]
	flat_table = sub_lcdm[:, idx_flat, 100 - idx_flat]
	spl_lcdm_flat = interpolate.CubicSpline(oms_lcdm, flat_table.T, axis=0)

	oms_ts = np.linspace(0.0, 0.99, 100)
	oms_ts[0] = 0.001
	spl_ts = interpolate.CubicSpline(oms_ts, dataset['table_ts'][imin:].T, axis=0)

	if dataset['mode'] == 'woodbury':
		basis = WoodburyTrippBasis(
			mB, x1, c_col, cids,
			dataset['C_fit'][imin:], dataset['s2_stat'][imin:], dataset['G'][imin:],
		)
	else:
		COVd_cut = dataset['COVd_sorted'][3 * imin:, 3 * imin:]
		basis = DenseTrippBasis(mB, x1, c_col, COVd_cut, cids=cids)

	return {
		'N': N,
		'imin': imin,
		'zcmb': zcmb,
		'zhel': zhel,
		'mB': mB,
		'x1': x1,
		'c': c_col,
		'cids': cids,
		'helio_corr': helio_corr,
		'spl_lcdm_flat': spl_lcdm_flat,
		'spl_ts': spl_ts,
		'basis': basis,
	}


def eval_tripp_m2lnL(cut_prob, mu_vec, a, b, M0, vm):
	"""
	Evaluate exact 1D Tripp -2 ln L(theta, alpha, beta, M0, V_M).
	If M0 is None, analytically profiles M0 to its GLS optimum M_hat and returns
	(m2lnL_min, M_hat).
	"""
	N = cut_prob['N']
	r0 = cut_prob['mB'] + a * cut_prob['x1'] - b * cut_prob['c'] - mu_vec
	R_tail = np.column_stack((r0, np.ones(N, dtype=np.float64)))
	ld, Gram = cut_prob['basis'].solve_gram(a, b, vm, R_tail)
	if ld >= 1e29:
		return (13993.0 * 1e20, -19.3) if M0 is None else 13993.0 * 1e20
	q_rr, q_r1, q_11 = float(Gram[0, 0]), float(Gram[0, 1]), float(Gram[1, 1])
	if M0 is None:
		m_hat = q_r1 / q_11
		chi2 = q_rr - q_r1 * m_hat
		return float(N * np.log(2.0 * np.pi) + ld + chi2), float(m_hat)
	chi2 = q_rr - 2.0 * M0 * q_r1 + (M0 * M0) * q_11
	return float(N * np.log(2.0 * np.pi) + ld + chi2)


class MultiQTrippIntegrator:
	"""
	SVD-compressed Multi-Q Bayesian evidence and posterior-moment integrator for
	the 5D 1D Tripp likelihood across Timescape and spatially flat LCDM.
	"""
	def __init__(self, cut_prob, n_q=128, svd_tol=1e-11, M_bounds=M_PRIOR_BOUNDS):
		self.N = cut_prob['N']
		self.mB = cut_prob['mB']
		self.x1 = cut_prob['x1']
		self.c = cut_prob['c']
		self.basis = cut_prob['basis']
		self.m_lo, self.m_hi = M_bounds
		self.log_prior_M = float(np.log(self.m_hi - self.m_lo))
		self.const_2pi = float(self.N * np.log(2.0 * np.pi))
		self.log_prior_3d = float(np.log(1.0 * 7.0 * 14.0))

		xi, wi = np.polynomial.legendre.leggauss(n_q)
		mu_cols = []
		self.groups = []
		col_cursor = 0
		for model_id, model_tag, priors in ((1, 'TS', TS_PRIORS), (2, 'LCDM', LCDM_PRIORS)):
			for isig, (q_lo, q_hi) in enumerate(priors, start=1):
				half_w = 0.5 * (q_hi - q_lo)
				mid = 0.5 * (q_hi + q_lo)
				q_nodes = mid + half_w * xi
				q_w = half_w * wi
				log_qw = np.log(q_w / (q_hi - q_lo))
				for q_val in q_nodes:
					if model_id == 2:
						dl = (C_KMS / H0_LCDM) * cut_prob['spl_lcdm_flat'](float(q_val))
					else:
						om_ts = 0.5 * (1.0 - float(q_val)) * (2.0 + float(q_val))
						dl = (H0_TS / H0_LCDM) * cut_prob['spl_ts'](om_ts)
					mu_cols.append(5.0 * np.log10(dl) + 25.0 + cut_prob['helio_corr'])
				self.groups.append({
					'key': (model_id, isig),
					'label': f'{model_tag}_isigma{isig}',
					'c0': col_cursor,
					'c1': col_cursor + n_q,
					'q_nodes': q_nodes,
					'log_qw': log_qw,
				})
				col_cursor += n_q

		mu_full = np.column_stack(mu_cols)
		self.mu_ref = mu_full[:, 0].copy()
		dmu = mu_full - self.mu_ref[:, None]
		U_svd, s_svd, Vt_svd = linalg.svd(dmu, full_matrices=False)
		self.r_svd = int(np.sum(s_svd > svd_tol * s_svd[0]))
		self.U_basis = np.ascontiguousarray(U_svd[:, :self.r_svd], dtype=np.float64)
		self.C_coeff = np.ascontiguousarray(s_svd[:self.r_svd, None] * Vt_svd[:self.r_svd, :], dtype=np.float64)
		self.ones_N = np.ones(self.N, dtype=np.float64)

	def eval_nuisance_point(self, a, b, lvm):
		vm = 10.0 ** float(lvm)
		r0_ref = self.mB + a * self.x1 - b * self.c - self.mu_ref
		R_tail = np.column_stack((r0_ref, self.ones_N, self.U_basis))
		ld, Gram = self.basis.solve_gram(a, b, vm, R_tail)
		if ld >= 1e29:
			n_g = len(self.groups)
			return np.full(n_g, -1e30), np.zeros(n_g), np.zeros(n_g), np.zeros(n_g), np.zeros(n_g)

		q_rr0 = Gram[0, 0]
		q_r10 = Gram[0, 1]
		q_11 = Gram[1, 1]
		g_ru = Gram[0, 2:]
		g_1u = Gram[1, 2:]
		G_uu = Gram[2:, 2:]

		C = self.C_coeff
		qr1_vec = q_r10 - g_1u @ C
		qrr_vec = q_rr0 - 2.0 * (g_ru @ C) + np.sum(C * (G_uu @ C), axis=0)

		sig_m = 1.0 / np.sqrt(q_11)
		s_half = np.sqrt(0.5 * q_11)
		m_hat_vec = qr1_vec / q_11
		chi2_min_vec = qrr_vec - qr1_vec * m_hat_vec
		delta_erf = 0.5 * (
			special.erf((self.m_hi - m_hat_vec) * s_half)
			- special.erf((self.m_lo - m_hat_vec) * s_half)
		)
		lnL_q = -0.5 * (
			self.const_2pi + ld + chi2_min_vec
			- 2.0 * (
				0.5 * np.log(2.0 * np.pi) + np.log(sig_m) - self.log_prior_M
				+ np.log(np.maximum(delta_erf, 1e-300))
			)
		)

		n_g = len(self.groups)
		lnL_grp = np.empty(n_g)
		q_mean = np.empty(n_g)
		q2_mean = np.empty(n_g)
		m_mean = np.empty(n_g)
		m2_mean = np.empty(n_g)
		for g_i, grp in enumerate(self.groups):
			c0, c1 = grp['c0'], grp['c1']
			sub = lnL_q[c0:c1] + grp['log_qw']
			m_sub = float(np.max(sub))
			w = np.exp(sub - m_sub)
			sw = float(np.sum(w))
			w_norm = w / sw
			lnL_grp[g_i] = m_sub + float(np.log(sw))
			qn = grp['q_nodes']
			mh = m_hat_vec[c0:c1]
			q_mean[g_i] = float(np.sum(w_norm * qn))
			q2_mean[g_i] = float(np.sum(w_norm * qn * qn))
			m_mean[g_i] = float(np.sum(w_norm * mh))
			m2_mean[g_i] = float(np.sum(w_norm * (mh * mh + sig_m * sig_m)))
		return lnL_grp, q_mean, q2_mean, m_mean, m2_mean

	def _locate_mode_and_chol(self, ref_group_idx=5):
		bounds_3d = [(0.0, 1.0), (0.0, 7.0), (-10.0, 4.0)]
		res = optimize.minimize(
			lambda x: -self.eval_nuisance_point(x[0], x[1], x[2])[0][ref_group_idx],
			x0=np.array([0.15, 3.1, -2.0]),
			method='L-BFGS-B', bounds=bounds_3d,
			options={'ftol': 1e-13, 'gtol': 1e-9},
		)
		x_map = res.x
		f0 = float(res.fun)
		eps = np.array([1e-4, 5e-4, 1e-3])
		H = np.zeros((3, 3))
		for i in range(3):
			ei = np.zeros(3)
			ei[i] = eps[i]
			fp = -self.eval_nuisance_point(*(x_map + ei))[0][ref_group_idx]
			fm = -self.eval_nuisance_point(*(x_map - ei))[0][ref_group_idx]
			H[i, i] = (fp - 2.0 * f0 + fm) / (eps[i] ** 2)
			for j in range(i + 1, 3):
				ej = np.zeros(3)
				ej[j] = eps[j]
				fpp = -self.eval_nuisance_point(*(x_map + ei + ej))[0][ref_group_idx]
				fpm = -self.eval_nuisance_point(*(x_map + ei - ej))[0][ref_group_idx]
				fmp = -self.eval_nuisance_point(*(x_map - ei + ej))[0][ref_group_idx]
				fmm = -self.eval_nuisance_point(*(x_map - ei - ej))[0][ref_group_idx]
				H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4.0 * eps[i] * eps[j])
		Cov = linalg.inv(H)
		Cov = 0.5 * (Cov + Cov.T)
		L_cov = linalg.cholesky(Cov, lower=True)
		return x_map, L_cov

	def integrate_whitened_gh(self, n_gh=9):
		"""
		Deterministic 3D Whitened Gauss-Hermite quadrature across all 8 (model x isigma)
		combinations simultaneously.
		"""
		t0 = time.perf_counter()
		x_map, L_cov = self._locate_mode_and_chol(ref_group_idx=5)
		logdet_L = float(np.sum(np.log(np.diag(L_cov))))
		ti, wi = np.polynomial.hermite.hermgauss(n_gh)
		log_1d_w = np.log(wi) + ti * ti
		log_jac = 1.5 * np.log(2.0) + logdet_L - self.log_prior_3d
		lo = np.array([0.0, 0.0, -10.0])
		hi = np.array([1.0, 7.0, 4.0])
		sqrt2_L = np.sqrt(2.0) * L_cov

		pts = []
		lw_list = []
		qm_list, q2_list, mm_list, m2_list = [], [], [], []
		for i in range(n_gh):
			for j in range(n_gh):
				for k in range(n_gh):
					x = x_map + sqrt2_L @ np.array([ti[i], ti[j], ti[k]])
					if np.all((x >= lo) & (x <= hi)):
						lnL_g, qm, q2, mm, m2 = self.eval_nuisance_point(x[0], x[1], x[2])
						pts.append(x)
						lw_list.append(lnL_g + log_jac + log_1d_w[i] + log_1d_w[j] + log_1d_w[k])
						qm_list.append(qm)
						q2_list.append(q2)
						mm_list.append(mm)
						m2_list.append(m2)

		pts_arr = np.array(pts)
		lw_arr = np.array(lw_list)
		qm_arr, q2_arr = np.array(qm_list), np.array(q2_list)
		mm_arr, m2_arr = np.array(mm_list), np.array(m2_list)
		return self._summarize_weights(pts_arr, lw_arr, qm_arr, q2_arr, mm_arr, m2_arr, sigma_mc=None, elapsed=time.perf_counter() - t0)

	def integrate_student_t_is(self, n_draws=4096, df_t=5.0, seed=42):
		"""
		Unbiased 3D Laplace-preconditioned antithetic Student-t importance sampling
		with analytic Monte Carlo standard error on ln Z.
		"""
		t0 = time.perf_counter()
		x_map, L_cov = self._locate_mode_and_chol(ref_group_idx=5)
		logdet_cov = 2.0 * float(np.sum(np.log(np.diag(L_cov))))
		d = 3
		lo = np.array([0.0, 0.0, -10.0])
		hi = np.array([1.0, 7.0, 4.0])
		rng = np.random.default_rng(seed)
		half = n_draws // 2
		z_norm = rng.standard_normal((half, d))
		z_norm = np.vstack((z_norm, -z_norm))
		chi2_draws = rng.chisquare(df_t, size=half)
		chi2_draws = np.concatenate((chi2_draws, chi2_draws))
		delta = (z_norm * np.sqrt(df_t / chi2_draws)[:, None]) @ L_cov.T
		samples = x_map[None, :] + delta

		u = linalg.solve_triangular(L_cov, delta.T, lower=True).T
		r2 = np.sum(u * u, axis=1)
		log_norm_q = (
			special.gammaln(0.5 * (df_t + d))
			- special.gammaln(0.5 * df_t)
			- 0.5 * d * np.log(df_t * np.pi)
			- 0.5 * logdet_cov
		)
		ln_q = log_norm_q - 0.5 * (df_t + d) * np.log1p(r2 / df_t)
		in_box = np.all((samples >= lo[None, :]) & (samples <= hi[None, :]), axis=1)

		n_g = len(self.groups)
		lw_full = np.full((len(samples), n_g), -np.inf)
		qm_full = np.zeros((len(samples), n_g))
		q2_full = np.zeros((len(samples), n_g))
		mm_full = np.zeros((len(samples), n_g))
		m2_full = np.zeros((len(samples), n_g))
		for idx in np.flatnonzero(in_box):
			s = samples[idx]
			lnL_g, qm, q2, mm, m2 = self.eval_nuisance_point(s[0], s[1], s[2])
			lw_full[idx] = lnL_g - self.log_prior_3d - ln_q[idx]
			qm_full[idx], q2_full[idx], mm_full[idx], m2_full[idx] = qm, q2, mm, m2

		lw_shift = lw_full - np.log(len(samples))
		sigma_mc = np.empty(n_g)
		for g_i in range(n_g):
			col = lw_full[:, g_i]
			mc = float(np.max(col))
			w_rel = np.exp(col - mc)
			mean_w = float(np.mean(w_rel))
			w_pairs = 0.5 * (w_rel[:half] + w_rel[half:])
			sigma_mc[g_i] = float(np.std(w_pairs, ddof=1) / np.sqrt(half)) / mean_w

		return self._summarize_weights(samples, lw_shift, qm_full, q2_full, mm_full, m2_full, sigma_mc=sigma_mc, elapsed=time.perf_counter() - t0)

	def _summarize_weights(self, pts_arr, lw_arr, qm_arr, q2_arr, mm_arr, m2_arr, sigma_mc, elapsed):
		results = {}
		for g_i, grp in enumerate(self.groups):
			col = lw_arr[:, g_i]
			mc = float(np.max(col))
			w = np.exp(col - mc)
			sw = float(np.sum(w))
			wn = w / sw
			lnZ = mc + float(np.log(sw))

			q_mean = float(np.sum(wn * qm_arr[:, g_i]))
			q_std = float(np.sqrt(max(np.sum(wn * q2_arr[:, g_i]) - q_mean * q_mean, 0.0)))
			a_mean = float(np.sum(wn * pts_arr[:, 0]))
			a_std = float(np.sqrt(max(np.sum(wn * pts_arr[:, 0] ** 2) - a_mean * a_mean, 0.0)))
			b_mean = float(np.sum(wn * pts_arr[:, 1]))
			b_std = float(np.sqrt(max(np.sum(wn * pts_arr[:, 1] ** 2) - b_mean * b_mean, 0.0)))
			m_mean = float(np.sum(wn * mm_arr[:, g_i]))
			m_std = float(np.sqrt(max(np.sum(wn * m2_arr[:, g_i]) - m_mean * m_mean, 0.0)))
			lvm_mean = float(np.sum(wn * pts_arr[:, 2]))
			lvm_std = float(np.sqrt(max(np.sum(wn * pts_arr[:, 2] ** 2) - lvm_mean * lvm_mean, 0.0)))

			results[grp['key']] = {
				'lnZ': lnZ,
				'sigma_lnZ': 1e-6 if sigma_mc is None else float(sigma_mc[g_i]),
				'Q_mean': q_mean, 'Q_std': q_std,
				'alpha_mean': a_mean, 'alpha_std': a_std,
				'beta_mean': b_mean, 'beta_std': b_std,
				'M_mean': m_mean, 'M_std': m_std,
				'log10_VM_mean': lvm_mean, 'log10_VM_std': lvm_std,
				'elapsed_sec': elapsed,
			}
		return results


def reconstruct_dense_cov_from_bundle(bundle_path, out_covd_txt_path=None):
	"""
	Reconstruct the exact positive-definite 3N x 3N dense covariance matrix (in the
	lexicographic row order of _input.txt / _input.csv) from a compact _bundle.npz
	file, without requiring raw .FITRES files.
	"""
	b = np.load(bundle_path, allow_pickle=False)
	inv_ord = np.argsort(b['order_from_lex'])
	mB = b['mB'][inv_ord].astype(np.float64)
	x1 = b['x1'][inv_ord].astype(np.float64)
	c_col = b['c'][inv_ord].astype(np.float64)
	cids = b['cids'][inv_ord].astype(str)
	C_fit = b['C_fit'][inv_ord].astype(np.float64)
	s2_stat = b['s2_stat'][inv_ord].astype(np.float64)
	G = b['G'][inv_ord].astype(np.float64)

	N = len(mB)
	C3 = np.zeros((3 * N, 3 * N), dtype=np.float64)
	for i in range(N):
		C3[3 * i:3 * i + 3, 3 * i:3 * i + 3] += C_fit[i]

	_, inv_cid, counts = np.unique(cids, return_inverse=True, return_counts=True)
	for g_id in range(len(counts)):
		idx = np.flatnonzero(inv_cid == g_id)
		for ia in idx:
			for ib in idx:
				C3[3 * ia, 3 * ib] += 0.5 * (s2_stat[ia] + s2_stat[ib])
		if len(idx) >= 2:
			sub_vals = np.column_stack((mB[idx], x1[idx], c_col[idx]))
			res_dupl = (sub_vals - sub_vals.mean(axis=0, keepdims=True)).ravel()
			blk_idx = np.column_stack((3 * idx, 3 * idx + 1, 3 * idx + 2)).ravel()
			C3[np.ix_(blk_idx, blk_idx)] += np.outer(res_dupl, res_dupl)

	G_flat = G.reshape(3 * N, G.shape[2])
	C3 += G_flat @ G_flat.T

	if out_covd_txt_path is not None:
		np.savetxt(out_covd_txt_path, C3)
	return C3


if __name__ == '__main__':
	import argparse
	parser = argparse.ArgumentParser(description='Reconstruct dense 3N x 3N _COVd.txt from a compact _bundle.npz file.')
	parser.add_argument('--export-covd', metavar='NAME', required=True, help="Sample name (e.g. '1690' or '1690jla')")
	args = parser.parse_args()
	b_path = f'Pantheon/Build/PP_{args.export_covd}_bundle.npz'
	out_path = f'Pantheon/Build/PP_{args.export_covd}_COVd.txt'
	C3 = reconstruct_dense_cov_from_bundle(b_path, out_covd_txt_path=out_path)
	print(f'Exported {out_path} with shape {C3.shape}')
