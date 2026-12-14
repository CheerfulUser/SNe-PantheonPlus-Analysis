# -*- coding: utf-8 -*-
"""
Frequentist 1D Tripp redshift-cut and random-subsample runner.

Delegates to the corrected 1D Tripp likelihood solver in freq_loop_nongauss /
tripp_woodbury (propagating full SALT2 (mB, x1, c) blocks via a^T C a + V_M S_CID
with N ln(2*pi) normalization, fixed-origin Milne, and k = 5 in AIC).
"""
import os
import sys
import time
import numpy as np

from distmod import rundistmod, subsample_tables
from freq_loop_nongauss import runfreq_tripp

Nseeds = 0
versionname = sys.argv[1] if len(sys.argv) > 1 else '1690'
Nsamples = [580, 660, 750, 875, 1000]
zcuts = np.linspace(0.0, 0.1, 41)
constructdistmod = False


def runfreq(prefixinp, prefixsav, zC=np.linspace(0.0, 0.1, 41)):
	runfreq_tripp(prefixinp, prefixsav, zC=zC)


if __name__ == '__main__':
	start = time.time()
	startdist = start

	if Nseeds == 0:
		prefix = 'Pantheon/Build/PP_' + versionname + '_'
		outputprefix = prefix + 'tripp1d_'
		print(prefix, outputprefix)
		if constructdistmod or not os.path.exists(prefix + 'tabledL_lcdm.npy'):
			rundistmod(prefix)
			print('finished distmod in {0:.02f} minutes'.format((time.time() - start) / 60.0))
		runfreq(prefix, outputprefix, zcuts)
		print('finished frequentist in {0:.02f} seconds'.format(time.time() - start))
	else:
		print('start:', Nseeds, 'seeds | sample sizes:', Nsamples, '| redshift cuts:', zcuts)
		fullprefix = 'Pantheon/Build/PP_' + versionname + '_'
		if constructdistmod and not os.path.exists(fullprefix + 'tabledL_lcdm.npy'):
			rundistmod(fullprefix)
		for m in Nsamples:
			for seed in range(Nseeds):
				prefix = 'Pantheon/Build/PP_' + versionname + 'random' + str(m) + '_' + str(seed) + '_'
				print('\n', prefix)
				if constructdistmod:
					if not subsample_tables(fullprefix, prefix):
						rundistmod(prefix)
				enddist = time.time()
				runfreq(prefix, prefix + 'tripp1d_', zcuts)
				startdist = time.time()
				print('\n', m, seed, 'finished frequentist in {0:.02f} seconds'.format(startdist - enddist))
