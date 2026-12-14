import os
import numpy as np
import pandas as pd
import time


def boostz(z, RAdeg, DECdeg):
	"""
	Determines the boosted z_{CMB} from heliocentric redshift, RA and DEC.
	"""
	vcmb = 371.0  # km/s
	ra_cmb = 168.0118667
	dec_cmb = -6.98303424

	C = 2.99792458e5  # km/s
	RA = np.radians(RAdeg)
	DEC = np.radians(DECdeg)
	RA0 = np.radians(ra_cmb)
	DEC0 = np.radians(dec_cmb)
	costheta = np.sin(DEC) * np.sin(DEC0) + np.cos(DEC) * np.cos(DEC0) * np.cos(RA - RA0)
	return z + (vcmb / C) * costheta * (1.0 + z)


def Covariance():
	"""
	Calculates the base JLA covariance.
	"""
	COVd = np.load('JLA_data/stat.npy')
	for i in ['cal', 'model', 'bias', 'dust', 'nonia', 'sigmaz', 'sigmalens']:
		COVd += np.load('JLA_data/' + i + '.npy')
	return COVd


def JLA_data():
	ndtypes = [
		('SNIa', 'S12'), ('zcmb', float), ('zhel', float), ('e_z', float),
		('mb', float), ('e_mb', float), ('x1', float), ('e_x1', float),
		('c', float), ('e_c', float), ('logMst', float), ('e_logMst', float),
		('tmax', float), ('e_tmax', float), ('cov(mb,s)', float), ('cov(mb,c)', float),
		('cov(s,c)', float), ('set', int), ('RAdeg', float), ('DEdeg', float), ('bias', float),
	]
	delim = (12, 9, 9, 1, 10, 9, 10, 9, 10, 9, 10, 10, 13, 9, 10, 10, 10, 1, 11, 11, 10)
	data = np.genfromtxt('JLA_data/tablef3.dat', delimiter=delim, dtype=ndtypes, autostrip=True)

	zcmb1 = boostz(data['zhel'], data['RAdeg'], data['DEdeg'])
	COV = Covariance()
	JLA = np.column_stack((
		zcmb1, data['mb'], data['x1'], data['c'], data['logMst'],
		data['set'], data['zhel'], data['RAdeg'], data['DEdeg'],
	))
	return JLA, COV


def common_JLA(jla, cov):
	"""
	Determines the common input and covariance from commonID.csv in terms of JLA.
	"""
	ids = np.genfromtxt('JLA_data/commonID.csv', dtype=int)
	common_input = jla[ids]
	cov_ids = np.vstack((3 * ids, 3 * ids + 1, 3 * ids + 2)).T.ravel()
	common_cov = cov[np.ix_(cov_ids, cov_ids)]
	return common_input, common_cov


def random_JLA(input_sne, input_cov, string, Nseeds):
	l = len(input_sne)
	idx = np.arange(l)
	p = np.full(l, 1.0 / l)
	m = 580
	versionname = '740random' + str(m)
	for seed in range(Nseeds):
		np.random.seed(seed)
		choice = np.unique(np.random.choice(idx, size=m, replace=False, p=p))
		input_data = input_sne[choice]
		ind = np.column_stack((3 * choice, 3 * choice + 1, 3 * choice + 2)).ravel()
		covmatrix = input_cov[np.ix_(ind, ind)]
		print('save', versionname, seed)
		np.savetxt(string + 'JLA_' + versionname + '_' + str(seed) + '_COVd.txt', covmatrix)
		np.savetxt(string + 'JLA_' + versionname + '_' + str(seed) + '_input.txt', input_data)


if __name__ == '__main__':
	start = time.time()
	string = 'Pantheon/Build/PP_JLA_Common/'
	os.makedirs(string, exist_ok=True)

	jla, cov = JLA_data()
	fmt = ('%10.7f', '%10.7f', '%10.7f', '%10.7f', '%10.7f', '%i', '%9.7f', '%11.7f', '%11.7f')
	np.savetxt(string + 'JLA_input.txt', jla, delimiter='\t', fmt=fmt)
	np.savetxt(string + 'JLA_COVd.txt', cov, delimiter='\t')

	common_input, common_cov = common_JLA(jla, cov)
	np.savetxt(string + 'JLA_comm_input.txt', common_input, delimiter='\t', fmt=fmt)
	np.savetxt(string + 'JLA_comm_COVd.txt', common_cov, delimiter='\t')

	random_JLA(jla, cov, string, Nseeds=1)
	print("This took {0:.01f} seconds to calculate".format(time.time() - start))
