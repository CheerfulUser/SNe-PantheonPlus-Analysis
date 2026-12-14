import os
import argparse
import pandas as pd
import numpy as np

allnegew = {}
ewByFile = True  # whether to calculate the eigenvalues within PPcovFIT (True) or at the end (False)
mkposdef = True  # force the covariance matrix to be positive definite by dropping bad SALT2 fit blocks
nominal = 'FITOPT000'  # file used to get the statistical covariance and reference values
nominalmu = 'MUOPT000'
reducelowz = False  # whether to reduce the excess of low-redshift SNe to an amount similar to JLA/P+
Nseeds = 0  # number of random subsamples to be drawn (0 builds nominal PP_1690 and PP_1690jla)
m = 580  # size of random subsamples
chooseoptions = ['low', 'high']
sigmadupl = 0.102  # mag; empirical RMS of duplicate SNe differences (Scolnic et al. 2022)
add_dupl_floor_diag = False  # optional sensitivity flag: add sigmadupl**2 to multi-survey (mB, mB) diagonals
sigmalens = 0.055  # lensing scatter per unit redshift (Brout et al. 2022)
skip_zero_muopts = True  # SALT2 (mB, x1, c) are identical across MUOPT000..007 so C_MUOPTS == 0


###################### DEFINITIONS ###################################################
def extractsne(name):
	return name.rsplit('_', maxsplit=1)[0]


def stackidxdf(df):
	df.index = np.array(['_'.join(col) for col in df.index])
	return df


def blockidx(indices):
	form = pd.DataFrame(np.zeros((len(indices), 3)), index=indices, columns=['mB', 'x1', 'zc'])
	return np.array(['_'.join(col) for col in form.stack().index])


def blocksne(indices):
	return [extractsne(s) for s in indices[::3]]


def jacentry(s, fulldf):
	return -2.5 / np.log(10.0) / fulldf.iloc[s].loc['x0']


def eigenvalues(covdf, fitopt, allsne, returnsne=True):
	arr = covdf.to_numpy() if isinstance(covdf, pd.DataFrame) else np.asarray(covdf)
	ew = np.linalg.eigvalsh(arr)
	tol = -1e-15 * max(float(np.max(np.abs(ew))), 1.0)
	n_neg = int(np.sum(ew < tol))
	n_zero = int(np.sum(np.abs(ew) <= abs(tol)))
	print(fitopt, ':', n_neg, 'out of', len(ew), 'are less than 0, ', n_zero, 'are equal to zero')

	if returnsne:
		alluniquesne = np.unique([extractsne(s) for s in allsne])
		sneevent = {sne: [event for event in allsne if extractsne(event) == sne] for sne in alluniquesne}
		negew_list = []
		for sne, events in sneevent.items():
			bidx = blockidx(events)
			sub_ew = np.linalg.eigvalsh(covdf.loc[bidx, bidx].to_numpy())
			if not np.all(sub_ew >= 0.0):
				negew_list.append(events)
		allnegew[fitopt] = np.concatenate(negew_list) if negew_list else np.array([], dtype=str)


def magmagmatrix(magdf):
	idxcov = blockidx(magdf.index)
	empty = pd.DataFrame(np.zeros(len(magdf.index)), index=magdf.index)
	table = pd.concat([magdf, empty, empty], axis=1)
	matrix = pd.DataFrame(np.diagflat(np.array(table.stack())), index=idxcov, columns=idxcov)
	return matrix


def offdiagduplicates(diagdf):
	"""
	Couple observations of the same physical supernova (CID) by different surveys.
	Off-diagonal 3x3 blocks between survey observations of the same CID are set to
	the mean of their 3x3 diagonal blocks.
	"""
	offdiag = diagdf.to_numpy().copy()
	sne = np.array([extractsne(extractsne(s)) for s in diagdf.index[::3]])
	for sn in np.unique(sne):
		blocks = np.flatnonzero(sne == sn)
		if len(blocks) < 2:
			continue
		diagblocks = [offdiag[(3 * i):(3 * i + 3), (3 * i):(3 * i + 3)].copy() for i in blocks]
		for a, i in enumerate(blocks):
			for b, j in enumerate(blocks):
				if i != j:
					offdiag[(3 * i):(3 * i + 3), (3 * j):(3 * j + 3)] = 0.5 * (diagblocks[a] + diagblocks[b])
	return pd.DataFrame(offdiag, index=diagdf.index, columns=diagdf.columns)


# -------------------- generate 3N x 3N covariance matrix ----------------------------
def PPcovFIT(fulldf, fitopt, return_blocks=False):
	fulldf = fulldf.sort_index()
	n = len(fulldf.index)
	jac = -2.5 / np.log(10.0) / fulldf['x0'].to_numpy(float)
	x0err = fulldf['x0ERR'].to_numpy(float)
	x1err = fulldf['x1ERR'].to_numpy(float)
	cerr = fulldf['cERR'].to_numpy(float)
	cov_x1_x0 = fulldf['COV_x1_x0'].to_numpy(float)
	cov_c_x0 = fulldf['COV_c_x0'].to_numpy(float)
	cov_x1_c = fulldf['COV_x1_c'].to_numpy(float)

	blocks = np.zeros((n, 3, 3), dtype=np.float64)
	blocks[:, 0, 0] = (jac * x0err) ** 2
	blocks[:, 1, 1] = x1err ** 2
	blocks[:, 2, 2] = cerr ** 2
	blocks[:, 0, 1] = blocks[:, 1, 0] = jac * cov_x1_x0
	blocks[:, 0, 2] = blocks[:, 2, 0] = jac * cov_c_x0
	blocks[:, 1, 2] = blocks[:, 2, 1] = cov_x1_c

	cov_mat = np.zeros((3 * n, 3 * n), dtype=np.float64)
	for s in range(n):
		cov_mat[3 * s:3 * s + 3, 3 * s:3 * s + 3] = blocks[s]

	idxcov = blockidx(fulldf.index)
	covdf = pd.DataFrame(cov_mat, index=idxcov, columns=idxcov)
	eigenvalues(covdf, fitopt, fulldf.index, ewByFile)
	if return_blocks:
		return covdf, blocks
	return covdf


def PPcovDUPL(fulldf):
	"""
	Positive-semidefinite empirical cross-survey duplicate covariance:
	for each CID observed by multiple surveys, delta_SN @ delta_SN^T where
	delta_SN is the vector of (mB, x1, c) residuals from the per-CID mean across surveys.
	(Adding +sigmadupl^2 strictly off-diagonally with zero diagonal creates negative
	eigenvalues on every multi-survey block and is omitted; optional diagonal floor
	is controlled by add_dupl_floor_diag.)
	"""
	fulldf = fulldf.sort_index()
	idxcov = blockidx(fulldf.index)
	n = len(fulldf.index)
	cov_mat = np.zeros((3 * n, 3 * n), dtype=np.float64)
	cids = fulldf['CID'].astype(str).to_numpy()
	vals = fulldf[['mB', 'x1', 'c']].to_numpy(float)

	_, inv_cid, counts = np.unique(cids, return_inverse=True, return_counts=True)
	for g_id in np.flatnonzero(counts >= 2):
		idx = np.flatnonzero(inv_cid == g_id)
		res = (vals[idx] - vals[idx].mean(axis=0, keepdims=True)).ravel()
		blk_idx = np.column_stack((3 * idx, 3 * idx + 1, 3 * idx + 2)).ravel()
		cov_mat[np.ix_(blk_idx, blk_idx)] += np.outer(res, res)
		if add_dupl_floor_diag:
			for r_i in idx:
				cov_mat[3 * r_i, 3 * r_i] += sigmadupl ** 2
	return pd.DataFrame(cov_mat, index=idxcov, columns=idxcov)


def PPcovSYST(fulldf, comparedf, scale):
	fulldf = fulldf.sort_index()
	val = pd.DataFrame(fulldf.loc[:, ['mB', 'x1', 'c']].stack())
	val.index = blockidx(fulldf.index)
	comparedf = comparedf.sort_index()
	ref = pd.DataFrame(comparedf.loc[:, ['mB', 'x1', 'c']].stack())
	ref.index = blockidx(comparedf.index)
	delta = ((val - ref) * scale).fillna(0.0)
	return delta @ delta.T


def PPcovSTAT(fulldf, return_diag=False):
	fulldf = fulldf.sort_index()
	zcmb = boostz(fulldf.zHEL, fulldf.RA, fulldf.DEC)
	sigma2lens = pd.DataFrame((sigmalens * zcmb) ** 2, index=fulldf.index)
	sigma2z = pd.DataFrame((dmudz(zcmb) * boostzerr(fulldf.zHELERR, fulldf.RA, fulldf.DEC)) ** 2, index=fulldf.index)
	s2_tot = sigma2z.iloc[:, 0] + sigma2lens.iloc[:, 0]
	sigma2 = offdiagduplicates(magmagmatrix(pd.DataFrame(s2_tot, index=fulldf.index)))
	if return_diag:
		return sigma2, s2_tot.to_numpy(float)
	return sigma2


# -------------------- correct zCMB --------------------------------------------------
def boostz(z, RAdeg, DECdeg, vel=371.0, RA0=168.0118667, DEC0=-6.98303424):
	"""
	Tully et al. (2008) CMB dipole frame boost:
	vcmb = 371.0 km/s, ra_cmb = 168.0118667 deg, dec_cmb = -6.98303424 deg.
	"""
	C = 2.99792458e5  # km/s
	return z + (vel / C) * dipolecos(RAdeg, DECdeg, RA0, DEC0) * (1.0 + z)


def dipolecos(RAdeg, DECdeg, RA0=168.0118667, DEC0=-6.98303424):
	RA = np.radians(RAdeg)
	DEC = np.radians(DECdeg)
	RA0 = np.radians(RA0)
	DEC0 = np.radians(DEC0)
	return np.sin(DEC) * np.sin(DEC0) + np.cos(DEC) * np.cos(DEC0) * np.cos(RA - RA0)


def boostzerr(zerr, RAdeg, DECdeg, vel=371.0, RA0=168.0118667, DEC0=-6.98303424):
	C = 2.99792458e5  # km/s
	return zerr * (1.0 + (vel / C) * dipolecos(RAdeg, DECdeg, RA0, DEC0))


def dmudz(z):
	return 5.0 / np.log(10.0) * (1.0 + z) / (z * (1.0 + z / 2.0))


def PPinput(fulldf):
	cols = ['zCMB', 'mB', 'x1', 'c', 'HOST_LOGMASS', 'IDSURVEY', 'zHEL', 'RA', 'DEC', 'x1ERR', 'cERR', 'COV_x1_c']
	myinput = fulldf.loc[:, cols].copy()
	myinput['zCMB'] = boostz(fulldf.zHEL, fulldf.RA, fulldf.DEC)
	return myinput.sort_index()


def read_fitres_table(cal_dir, stem):
	plain = os.path.join(cal_dir, stem + '.FITRES')
	path = plain if os.path.exists(plain) else plain + '.gz'
	if not os.path.exists(path):
		raise FileNotFoundError(
			f"Calibration file not found: {plain}[.gz]. Set --cal-dir or PANTHEON_CAL_DIR."
		)
	df = (
		pd.read_table(path, sep=' ', comment='#', skipinitialspace=True, index_col=0)
		.dropna(how='all', axis=0)
		.dropna(how='all', axis=1)
		.set_index(['CID', 'IDSURVEY'], append=True, drop=False)
		.droplevel('VARNAMES:', axis=0)
		.rename(str, axis='index')
	)
	return stackidxdf(df)


def save_sample_outputs(out_prefix, sample_inp_csv, sample_cov, nom_sorted, fitopt_dfs, active_summary):
	"""
	Write _COVd.txt, 9-column _input.txt, 12-column _input.csv, and compact
	Woodbury _bundle.npz (sorted by ascending zCMB) for a sample or subsample.
	"""
	txt_cols = ['zCMB', 'mB', 'x1', 'c', 'HOST_LOGMASS', 'IDSURVEY', 'zHEL', 'RA', 'DEC']
	np.savetxt(out_prefix + '_COVd.txt', np.asarray(sample_cov, dtype=np.float64))
	np.savetxt(out_prefix + '_input.txt', np.asarray(sample_inp_csv.loc[:, txt_cols], dtype=np.float64))
	sample_inp_csv.to_csv(out_prefix + '_input.csv')

	idx_lex = list(sample_inp_csv.index)
	nom_sub = nom_sorted.loc[idx_lex]
	n = len(idx_lex)
	jac = -2.5 / np.log(10.0) / nom_sub['x0'].to_numpy(float)
	C_fit_lex = np.zeros((n, 3, 3), dtype=np.float64)
	C_fit_lex[:, 0, 0] = (jac * nom_sub['x0ERR'].to_numpy(float)) ** 2
	C_fit_lex[:, 1, 1] = nom_sub['x1ERR'].to_numpy(float) ** 2
	C_fit_lex[:, 2, 2] = nom_sub['cERR'].to_numpy(float) ** 2
	C_fit_lex[:, 0, 1] = C_fit_lex[:, 1, 0] = jac * nom_sub['COV_x1_x0'].to_numpy(float)
	C_fit_lex[:, 0, 2] = C_fit_lex[:, 2, 0] = jac * nom_sub['COV_c_x0'].to_numpy(float)
	C_fit_lex[:, 1, 2] = C_fit_lex[:, 2, 1] = nom_sub['COV_x1_c'].to_numpy(float)

	zhel_lex = nom_sub['zHEL'].to_numpy(float)
	zerr_lex = nom_sub['zHELERR'].to_numpy(float)
	ra_lex = nom_sub['RA'].to_numpy(float)
	dec_lex = nom_sub['DEC'].to_numpy(float)
	zcmb_lex = boostz(zhel_lex, ra_lex, dec_lex)
	s2_stat_lex = (sigmalens * zcmb_lex) ** 2 + (dmudz(zcmb_lex) * boostzerr(zerr_lex, ra_lex, dec_lex)) ** 2

	ref_vals = nom_sub[['mB', 'x1', 'c']].to_numpy(float)
	G_list = []
	for fo, row in active_summary.iterrows():
		vals = fitopt_dfs[fo].reindex(idx_lex)[['mB', 'x1', 'c']].to_numpy(float)
		delta = np.where(np.isfinite(vals), (vals - ref_vals) * float(row['weights']), 0.0)
		G_list.append(delta)
	G_lex = np.stack(G_list, axis=-1)

	order = np.argsort(zcmb_lex)
	np.savez_compressed(
		out_prefix + '_bundle.npz',
		idx_lex=np.asarray(idx_lex, dtype='U64'),
		order_from_lex=order.astype(np.int64),
		zcmb=zcmb_lex[order],
		zhel=zhel_lex[order],
		zhelerr=zerr_lex[order],
		ra=ra_lex[order],
		dec=dec_lex[order],
		mB=nom_sub['mB'].to_numpy(float)[order],
		x1=nom_sub['x1'].to_numpy(float)[order],
		c=nom_sub['c'].to_numpy(float)[order],
		cids=np.asarray(nom_sub['CID'].to_numpy(), dtype='U64')[order],
		idsurvey=nom_sub['IDSURVEY'].to_numpy(float).astype(np.int64)[order],
		host_logmass=nom_sub['HOST_LOGMASS'].to_numpy(float)[order],
		C_fit=C_fit_lex[order],
		s2_stat=s2_stat_lex[order],
		G=G_lex[order],
	)


def run_build(cal_dir=None, nseeds=None, subsample_size=None, reduce_lowz=None):
	global allnegew
	allnegew = {}

	if cal_dir is None:
		cal_dir = os.environ.get('PANTHEON_CAL_DIR', 'Pantheon/calibration_files')
	if nseeds is None:
		nseeds = Nseeds
	if subsample_size is None:
		subsample_size = m
	if reduce_lowz is None:
		reduce_lowz = reducelowz

	os.makedirs('Pantheon/Build', exist_ok=True)

	summary = pd.read_csv('Pantheon/fitopts_summary.csv', index_col=0)
	summary.loc[:, 'weights'] = summary.loc[:, 'scale'] * summary.loc[:, 'vpecTo0']
	summarymu = pd.read_csv('Pantheon/muopts_summary.csv', index_col=0)

	print('read files from', cal_dir)
	dfs = {fo: read_fitres_table(cal_dir, fo + '_MUOPT000') for fo in summary.index}
	if not skip_zero_muopts:
		dms = {mo: read_fitres_table(cal_dir, 'FITOPT000_' + mo) for mo in summarymu.index}
	else:
		dms = None

	nom_sorted = dfs[nominal].sort_index()
	print('input calculation for ' + nominal, end=' ')
	inp = PPinput(nom_sorted)
	print(inp.shape)

	print('start covariance calculation of fit for ' + nominal, end=' ')
	covfit = PPcovFIT(nom_sorted, nominal)
	print(covfit.shape)

	print('start covariance calculation for duplicated SNe', end=' ')
	covdupl = PPcovDUPL(nom_sorted)
	print(covdupl.shape)

	print('start statistical covariance calculation', end=' ')
	covstat = PPcovSTAT(nom_sorted)
	print(covstat.shape)

	idxcov = blockidx(inp.index)
	active_summary = summary[(summary.index != nominal) & (summary['weights'] != 0.0)]

	print('start systematic covariance calculation from FITOPTs')
	ref_stack = nom_sorted.loc[:, ['mB', 'x1', 'c']].to_numpy(float).ravel()
	total_syst = np.zeros((len(idxcov), len(idxcov)), dtype=np.float64)
	for fo, row in active_summary.iterrows():
		aligned = dfs[fo].reindex(nom_sorted.index)[['mB', 'x1', 'c']].to_numpy(float).ravel()
		delta = np.where(np.isfinite(aligned), (aligned - ref_stack) * float(row['weights']), 0.0)
		total_syst += np.outer(delta, delta)
	allcovsyst = pd.DataFrame(total_syst, index=idxcov, columns=idxcov)

	if dms is not None:
		print('start systematic covariance calculation from MUOPTs')
		total_mu = np.zeros((len(idxcov), len(idxcov)), dtype=np.float64)
		for mo in np.setdiff1d(summarymu.index, [nominalmu]):
			scale_mo = float(summarymu.loc[mo, 'scale'])
			if scale_mo == 0.0:
				continue
			aligned_mu = dms[mo].reindex(nom_sorted.index)[['mB', 'x1', 'c']].to_numpy(float).ravel()
			delta_mu = np.where(np.isfinite(aligned_mu), (aligned_mu - ref_stack) * scale_mo, 0.0)
			total_mu += np.outer(delta_mu, delta_mu)
		allcovmu = pd.DataFrame(total_mu, index=idxcov, columns=idxcov)
	else:
		print('skip MUOPTs systematic loop (SALT2 mB, x1, c are identical across MUOPT000..007)')
		allcovmu = 0.0

	print('combine')
	allinp = inp
	allcov = allcovsyst + allcovmu + covfit + covdupl + covstat
	colinp = list(inp.columns)
	idxinp = list(inp.index)
	eigenvalues(allcov, 'combined', allinp.index, returnsne=not ewByFile)
	if mkposdef and allnegew:
		bad_rows = np.unique(np.concatenate([allnegew[k] for k in allnegew.keys() if len(allnegew[k]) > 0]))
		idxinp = np.setdiff1d(idxinp, bad_rows)
	allinp = allinp.loc[idxinp, colinp]
	idxcov = blockidx(idxinp)
	allcov = allcov.loc[idxcov, idxcov]
	eigenvalues(allcov, 'finalcov', allinp.index, returnsne=False)

	###################### SAVE NOMINAL SAMPLES & REDUCED LOW Z SUBSAMPLE ################
	if nseeds == 0:
		versionname = '1690'
		print('save', versionname)
		save_sample_outputs('Pantheon/Build/PP_' + versionname, allinp, allcov, nom_sorted, dfs, active_summary)
		print('resulting shape:', allcov.shape, allinp.shape)
		print(allnegew)

		versionname = '1690jla'
		jla = np.array(pd.read_csv('Pantheon/joinedsample_CID+IDSURVEY.csv', index_col=0).T)[0]
		subinp = allinp.loc[np.intersect1d(jla, allinp.index)]
		sub_idxcov = blockidx(subinp.index)
		subcov = allcov.loc[sub_idxcov, sub_idxcov]
		eigenvalues(subcov, 'finalcov_1690jla', subinp.index, returnsne=False)
		print('save', versionname)
		save_sample_outputs('Pantheon/Build/PP_' + versionname, subinp, subcov, nom_sorted, dfs, active_summary)
		print('resulting shape:', subcov.shape, subinp.shape)

		if reduce_lowz:
			versionname = '1690lesslowz'
			highz = allinp.loc[allinp.zCMB >= 5e-2].index
			lowz = allinp.loc[allinp.zCMB < 5e-2].index
			frac = (subinp.loc[subinp.zCMB < 5e-2].shape[0] / subinp.shape[0]) / (len(lowz) / allinp.shape[0])
			redinp = pd.concat([allinp.loc[lowz].sample(frac=frac, random_state=0), allinp.loc[highz]])
			red_idxcov = blockidx(redinp.index)
			redcov = allcov.loc[red_idxcov, red_idxcov]
			print('save', versionname)
			save_sample_outputs('Pantheon/Build/PP_' + versionname, redinp, redcov, nom_sorted, dfs, active_summary)
			print('resulting shape:', redcov.shape, redinp.shape)

	###################### CONSTRUCT RANDOM SUBSAMPLES ###################################
	if nseeds > 0:
		os.makedirs('Pantheon/Build/highlow', exist_ok=True)
		alluniquesne = np.unique([extractsne(s) for s in allinp.index])
		l = len(alluniquesne)
		idx = np.arange(l)
		p = np.full(l, 1.0 / l)
		versionname = '1690random' + str(subsample_size)
		for seed in range(nseeds):
			np.random.seed(seed)
			choice = np.unique(np.random.choice(idx, size=subsample_size, replace=False, p=p))
			choicesne = np.concatenate([[sv for sv in allinp.index if extractsne(sv) == sn] for sn in np.array(alluniquesne)[choice]])
			dfsamp = allinp.loc[choicesne]
			dfcov = allcov.loc[blockidx(dfsamp.index), blockidx(dfsamp.index)]
			print('save', versionname, seed)
			save_sample_outputs(
				'Pantheon/Build/PP_' + versionname + '_' + str(seed),
				dfsamp, dfcov, nom_sorted, dfs, active_summary,
			)
			print('resulting shape:', dfcov.shape, dfsamp.shape)

		allcmbsne = [[extractsne(s), allinp.loc[s, 'zCMB']] for s in allinp.index]
		alluniquesne_z = np.array(pd.DataFrame(allcmbsne).drop_duplicates(subset=[0]).sort_values(by=1).loc[:, 0])
		for choosewithoutreduce in chooseoptions:
			ll = int(subsample_size / 2) if choosewithoutreduce in ('high', 'low') else 0
			l_w = len(alluniquesne_z) - ll
			idx_w = np.arange(l_w)
			chooseall = np.array([], dtype=int)
			if choosewithoutreduce == 'low':
				idx_w = idx_w + ll
				chooseall = np.arange(ll)
			elif choosewithoutreduce == 'high':
				chooseall = l_w + np.arange(ll)
			p_w = np.full(l_w, 1.0 / l_w)
			versionname_w = '1690random' + str(subsample_size) + choosewithoutreduce
			for seed in range(nseeds):
				np.random.seed(seed)
				choice = np.unique(np.random.choice(idx_w, size=subsample_size, replace=False, p=p_w))
				choice = np.append(choice, chooseall).astype(int)
				choicesne = np.concatenate([[sv for sv in allinp.index if extractsne(sv) == sn] for sn in np.array(alluniquesne_z)[choice]])
				dfsamp = allinp.loc[choicesne]
				dfcov = allcov.loc[blockidx(dfsamp.index), blockidx(dfsamp.index)]
				print('save', versionname_w, seed)
				save_sample_outputs(
					'Pantheon/Build/highlow/PP_' + versionname_w + '_' + str(seed),
					dfsamp, dfcov, nom_sorted, dfs, active_summary,
				)
				print('resulting shape:', dfcov.shape, dfsamp.shape)


if __name__ == '__main__':
	parser = argparse.ArgumentParser(description='Build Pantheon+ input tables, positive-definite 3N x 3N covariances, and Woodbury bundles.')
	parser.add_argument('--cal-dir', default=None, help='Path to Pantheon+ calibration_files directory (default: $PANTHEON_CAL_DIR or Pantheon/calibration_files)')
	parser.add_argument('--nseeds', type=int, default=None, help='Number of random subsamples (0 builds nominal PP_1690 and PP_1690jla)')
	parser.add_argument('--subsample-size', type=int, default=None, help='Unique SNe per random subsample')
	parser.add_argument('--reduce-lowz', action='store_true', default=None, help='Also build reduced-low-z PP_1690lesslowz sample')
	args = parser.parse_args()
	run_build(
		cal_dir=args.cal_dir,
		nseeds=args.nseeds,
		subsample_size=args.subsample_size,
		reduce_lowz=args.reduce_lowz,
	)
