from __future__ import division

import os
import sys
import numpy as np
from scipy import linalg

from spline_pipe import spl
from tripp_woodbury import extract_cids_for_prefix, same_cid_pairs


class loglike(object):

	def __init__(self, model, zdep, case, ipars, zcmb, zhel, tri, snset, COVd, tempInt, cids=None):
		self.model = model
		self.zdep = zdep
		self.case = case
		self.ipars = ipars
		self.zcmb = zcmb
		self.zhel = zhel
		self.tri = tri
		self.snset = snset
		self.COVd = COVd
		self.tempInt = tempInt
		self.N = zcmb.shape[0]
		self.snid = {'lowz': 1, 'SDSS': 2, 'SNLS': 3, 'HST': 4}
		if cids is None:
			self.pair_a = np.arange(self.N)
			self.pair_b = np.arange(self.N)
		else:
			self.pair_a, self.pair_b = same_cid_pairs(np.asarray(cids))

	def __call__(self, cube, ndim, nparams):
		cube_aug = np.zeros(21)
		for icube, i in enumerate(self.ipars):
			cube_aug[i] = cube[icube]

		(self.Q, self.A, self.X0, self.VX, self.B, self.C0, self.VC, self.M0, self.VM,
		 self.X0_2, self.C0_2, self.X0_3, self.C0_3, self.X0_4, self.C0_4,
		 self.X1, self.C1, self.X2, self.C2, self.X3, self.C3) = cube_aug

		self.X4 = 0.0
		self.C4 = 0.0

		if self.case == 2:
			self.X0_2 = self.X0_3 = self.X0_4 = self.X0
			self.X4 = self.X3 = self.X2 = self.X1
			self.C0_2 = self.C0_3 = self.C0_4 = self.C0
		elif self.case == 3:
			self.C0_2 = self.C0_3 = self.C0_4 = self.C0
		elif self.case == 4:
			self.X0_2 = self.X0_3 = self.X0_4 = self.X0
			self.C0_2 = self.C0_3 = self.C0_4 = self.C0
			self.C4 = self.C3 = self.C2 = self.C1
		elif self.case == 5:
			self.X0_2 = self.X0_3 = self.X0_4 = self.X0
		elif self.case == 6:
			self.X0_2 = self.X0_3 = self.X0_4 = self.X0
			self.X4 = self.X3 = self.X2 = self.X1
			self.C0_2 = self.C0_3 = self.C0_4 = self.C0
			self.C4 = self.C3 = self.C2 = self.C1
		elif self.case == 8:
			self.X0_2 = self.X0_3 = self.X0_4 = self.X0
			self.X4 = self.X3 = self.X2 = self.X1

		return -0.5 * self.m2loglike()

	def dL(self):
		if self.model == 1:
			fv0 = self.Q
			OM = 0.5 * (1.0 - fv0) * (2.0 + fv0)
			dist = (61.7 / 66.7) * np.hstack([tempdL(OM) for tempdL in self.tempInt])
		elif self.model == 2 or self.model == 3:
			OM = self.Q
			OL = 1.0 - OM
			H0 = 66.7
			c = 299792.458
			dist = c / H0 * np.hstack([tempdL(OM, OL) for tempdL in self.tempInt])
		if (dist < 0).any():
			print('OM, z: ', OM, np.argwhere(dist < 0))
		return dist

	def MU(self):
		mu_ = 5.0 * np.log10(self.dL() * (1.0 + self.zhel) / (1.0 + self.zcmb)) + 25.0
		return mu_.flatten()

	def COV(self):
		block3 = np.array([
			[self.VM + self.VX * self.A**2 + self.VC * self.B**2, -self.VX * self.A, self.VC * self.B],
			[-self.VX * self.A, self.VX, 0.0],
			[self.VC * self.B, 0.0, self.VC],
		])
		cov = self.COVd.copy()
		cov.reshape(self.N, 3, self.N, 3)[self.pair_a, :, self.pair_b, :] += block3
		return cov

	def RES(self):
		if self.zdep == True:
			X0_red = np.where(self.snset == self.snid['lowz'], self.X0 + self.X1 * self.zhel, self.zhel)
			X0_red = np.where(self.snset == self.snid['SDSS'], self.X0_2 + self.X2 * X0_red, X0_red)
			X0_red = np.where(self.snset == self.snid['SNLS'], self.X0_3 + self.X3 * X0_red, X0_red)
			X0_red = np.where(self.snset == self.snid['HST'], self.X0_4 + self.X4 * X0_red, X0_red)

			C0_red = np.where(self.snset == self.snid['lowz'], self.C0 + self.C1 * self.zhel, self.zhel)
			C0_red = np.where(self.snset == self.snid['SDSS'], self.C0_2 + self.C2 * C0_red, C0_red)
			C0_red = np.where(self.snset == self.snid['SNLS'], self.C0_3 + self.C3 * C0_red, C0_red)
			C0_red = np.where(self.snset == self.snid['HST'], self.C0_4 + self.C4 * C0_red, C0_red)

			Y0A = np.column_stack((self.M0 - self.A * X0_red + self.B * C0_red, X0_red, C0_red))
		else:
			Y0A = np.tile(np.array([self.M0 - self.A * self.X0 + self.B * self.C0, self.X0, self.C0]), (self.N, 1))

		res = self.tri - Y0A
		res[:, 0] -= self.MU()
		return res.ravel()

	def m2loglike(self):
		cov = self.COV()
		try:
			chol_fac = linalg.cho_factor(cov, overwrite_a=True, lower=True)
		except linalg.LinAlgError:
			return 13993.0 * 1e20
		except ValueError:
			return 13995.0 * 1e20
		res = self.RES()
		part_log = 3.0 * self.N * np.log(2.0 * np.pi) + np.sum(np.log(np.diag(chol_fac[0]))) * 2.0
		part_exp = np.dot(res, linalg.cho_solve(chol_fac, res))
		return part_log + part_exp


def prior(cube, ndim, nparams):
	for icube, i in enumerate(ipars):
		lo, hi = prior_lims[i]
		cube[icube] = (hi - lo) * cube[icube] + lo
	cube[3] = 10.0 ** cube[3]
	cube[6] = 10.0 ** cube[6]
	cube[8] = 10.0 ** cube[8]


def getindices(zdep, case):
	ip = list(range(9))
	if zdep == 1:
		if case == 2:
			iadd = [15]
		elif case == 3:
			iadd = [9, 11, 13, 15, 17, 19]
		elif case == 4:
			iadd = [16]
		elif case == 5:
			iadd = [10, 12, 14, 16, 18, 20]
		elif case == 6:
			iadd = [15, 16]
		elif case == 7:
			iadd = list(range(9, 21))
		elif case == 8:
			iadd = [10, 12, 14, 15, 16, 18, 20]
		else:
			iadd = []
	elif zdep == 0:
		iadd = []
	else:
		raise ValueError('third argument must be either 1 (z dependence) or 0 (no z dependence)')
	return ip + iadd


def sort_and_cut(zmin, Zdata, covmatrix, splines, cids=None):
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
		return Zdata, covmatrix, splines, cids[imin:]
	return Zdata, covmatrix, splines


if __name__ == '__main__':
	prior_lims = [
		(0.0, 1.0), (-20.0, 20.0), (-10.0, 4.0), (0.0, 4.0), (-20.0, 20.0),
		(-10.0, 4.0), (-20.3, -18.3), (-10.0, 4.0), (-20.0, 20.0), (-20.0, 20.0),
		(-20.0, 20.0), (-20.0, 20.0), (-20.0, 20.0), (-20.0, 20.0), (-20.0, 20.0),
		(-20.0, 20.0), (-20.0, 20.0), (-20.0, 20.0), (-20.0, 20.0), (-20.0, 20.0),
	]

	model = int(sys.argv[1])
	z_cut = float(sys.argv[2])
	zdep = int(sys.argv[3])
	case = int(sys.argv[4])
	isigma = int(sys.argv[5])
	nlive = int(sys.argv[6])
	tol = float(sys.argv[7])
	versionname = sys.argv[8]
	folder = 'outputpipe'
	if len(sys.argv) > 9:
		folder = folder + '/' + sys.argv[9]
	os.makedirs(folder, exist_ok=True)

	basename = (
		'Pantheon_' + str(model) + '_' + str(z_cut) + '_' + str(zdep) + '_'
		+ str(case) + '_' + str(isigma) + '_' + str(nlive) + '_' + str(tol) + '_'
	)

	prefixinp = 'Pantheon/Build/PP_' + versionname + '_'
	Z = np.loadtxt(prefixinp + 'input.txt')
	cids = extract_cids_for_prefix(prefixinp, len(Z))
	COVd = np.loadtxt(prefixinp + 'COVd.txt')
	Ntotal = Z.shape[0]

	if model == 1:
		p1prior = [(0.588, 0.765), (0.500, 0.799), (0.378, 0.826), (0.001, 0.999)]
		tempInt = spl(versionname, Ntotal).ts
	elif model == 2 or model == 3:
		p1prior = [(0.162, 0.392), (0.143, 0.487), (0.124, 0.665), (0.001, 0.999)]
		tempInt = spl(versionname, Ntotal).lcdm
	else:
		raise ValueError('command line arguments allowed: 1 = Timescape, 2 = spatially flat LCDM')

	Z, COVd, tempInt, cids_c = sort_and_cut(z_cut, Z, COVd, tempInt, cids=cids)
	ipars = getindices(zdep, case)
	prior_lims = [p1prior[isigma - 1]] + prior_lims
	ndim = len(ipars)

	llike = loglike(model, zdep, case, ipars, Z[:, 0], Z[:, 6], Z[:, 1:4], Z[:, 5], COVd, tempInt, cids=cids_c)

	def llikenargs(cube, ndim_arg, nparams_arg):
		return llike(cube, ndim_arg, nparams_arg)

	import pymultinest
	pymultinest.run(
		llikenargs, prior, ndim,
		outputfiles_basename=folder + '/' + basename,
		multimodal=False,
		sampling_efficiency='model',
		n_live_points=nlive,
		evidence_tolerance=tol,
		const_efficiency_mode=False,
		n_iter_before_update=20000,
		verbose=False,
	)
