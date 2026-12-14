from __future__ import division
from scipy import interpolate
import numpy as np


class spl(object):
	def __init__(self, name, Ntotal):
		self.name = name
		self.Ntotal = Ntotal

		interp = np.load('Pantheon/Build/PP_' + self.name + '_tabledL_ts.npy')
		oms_ts = np.linspace(0.00, 0.99, 100)
		oms_ts[0] = 0.001
		self.ts = [interpolate.InterpolatedUnivariateSpline(oms_ts, interp[i]) for i in range(self.Ntotal)]
		self.ts_vec = interpolate.CubicSpline(oms_ts, interp[:self.Ntotal].T, axis=0)

		interpu = np.load('Pantheon/Build/PP_' + self.name + '_tabledL_lcdm.npy')
		oms = np.linspace(0.0, 1.0, 101)
		ols = np.linspace(0.0, 1.0, 101)
		self.lcdm = [interpolate.RectBivariateSpline(oms, ols, interpu[i]) for i in range(self.Ntotal)]
		idx_flat = np.arange(101)
		flat_table = interpu[:self.Ntotal, idx_flat, 100 - idx_flat]
		self.lcdm_flat_vec = interpolate.CubicSpline(oms, flat_table.T, axis=0)
