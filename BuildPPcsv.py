"""
Alias entrypoint for building Pantheon+ inputs including _input.csv, _input.txt,
positive-definite _COVd.txt, and decomposed Woodbury _bundle.npz files.

BuildPP.py now emits _input.csv and _bundle.npz directly alongside _input.txt and
_COVd.txt; BuildPPcsv.py delegates to BuildPP.run_build while preserving all
helper exports for backward compatibility.
"""
import argparse
from BuildPP import (
	extractsne,
	stackidxdf,
	blockidx,
	blocksne,
	jacentry,
	eigenvalues,
	magmagmatrix,
	offdiagduplicates,
	PPcovFIT,
	PPcovDUPL,
	PPcovSYST,
	PPcovSTAT,
	boostz,
	dipolecos,
	boostzerr,
	dmudz,
	PPinput,
	run_build,
)


if __name__ == '__main__':
	parser = argparse.ArgumentParser(description='Build Pantheon+ CSV/TXT inputs, positive-definite covariances, and Woodbury bundles.')
	parser.add_argument('--cal-dir', default=None, help='Path to Pantheon+ calibration_files directory (default: $PANTHEON_CAL_DIR or Pantheon/calibration_files)')
	parser.add_argument('--nseeds', type=int, default=0, help='Number of random subsamples (default 0 builds nominal PP_1690 and PP_1690jla)')
	parser.add_argument('--subsample-size', type=int, default=1000, help='Unique SNe per random subsample when --nseeds > 0')
	parser.add_argument('--reduce-lowz', action='store_true', default=False, help='Also build reduced-low-z PP_1690lesslowz sample')
	args = parser.parse_args()
	run_build(
		cal_dir=args.cal_dir,
		nseeds=args.nseeds,
		subsample_size=args.subsample_size,
		reduce_lowz=args.reduce_lowz,
	)
