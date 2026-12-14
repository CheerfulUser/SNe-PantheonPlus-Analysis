import sys
import numpy as np
from scipy import integrate, optimize


class flrw:

	def __init__(self, om0, oml, H0=66.7):
		self.om0 = om0
		self.oml = oml
		self.c = 2.9979e5
		self.dH = self.c / H0

	@property
	def omk(self):
		return 1.0 - self.om0 - self.oml

	def _integrand(self, zcmb):
		"""
		Computes H0/H(z) where zcmb is redshift measured in CMB frame.
		"""
		z1 = 1.0 + zcmb
		return 1.0 / np.sqrt(self.om0 * z1**3 + self.omk * z1**2 + self.oml)

	def _dL_from_integral(self, zcmb, I):
		"""
		dL/dH from the comoving integral I(z) = int_0^z H0/H dz'
		(vectorised in zcmb); the special cases are analytic.
		"""
		Ok = self.omk
		Om = self.om0
		Ol = self.oml
		z1 = 1.0 + zcmb
		if Ok < 0:  # closed
			q = np.sqrt(np.absolute(Ok))
			return z1 * np.sin(q * I) / q
		elif Ok > 0:  # open
			if Ok == 1:  # Milne
				return 0.5 * (z1**2 - 1.0)
			q = np.sqrt(Ok)
			return z1 * np.sinh(q * I) / q
		else:  # flat
			if Om == 1:  # Einstein-de Sitter
				return 2.0 * z1 * (1.0 - 1.0 / np.sqrt(z1))
			elif Ol == 1:  # de Sitter
				return z1 * zcmb
			return z1 * I

	def dL(self, zcmb):
		"""
		Computes dL/dH, dH=c/H0 measured in CMB frame.
		"""
		I, _ = integrate.quad(self._integrand, 0.0, zcmb)
		return self._dL_from_integral(zcmb, I)

	def dL_array(self, zcmb, zgrid):
		"""
		dL/dH for an array of redshifts: one cumulative integral on zgrid
		(which must start at 0 and cover max(zcmb)) interpolated to zcmb.
		"""
		I = integrate.cumulative_trapezoid(self._integrand(zgrid), x=zgrid, initial=0.0)
		return self._dL_from_integral(zcmb, np.interp(zcmb, zgrid, I))

	def mu(self, zcmb):
		return 5.0 * np.log10(self.dL(zcmb)) + 25.0


class timescape:

	def __init__(self, om0, fv0=0.778, H0=66.7):
		if om0 is not None:
			if 0 < om0 < 1:
				self.om0 = om0
				self.fv0 = 0.5 * (np.sqrt(9.0 - 8.0 * self.om0) - 1.0)
			else:
				sys.exit('om0 must be between 0 and 1')
		else:
			self.fv0 = fv0
			self.om0 = 0.5 * (1.0 - self.fv0) * (2.0 + self.fv0)

		self.c = 2.9979e5
		self.dH = self.c / H0
		self.t0 = (2.0 + self.fv0) / 3.0  # age of universe

		self._y0 = self.t0 ** (1.0 / 3.0)
		self._hf = (4.0 * self.fv0**2 + self.fv0 + 4.0) / 2.0 / (2.0 + self.fv0)  # H0/barH0
		self._b = 2.0 * (1.0 - self.fv0) * (2.0 + self.fv0) / 9.0 / self.fv0  # b*barH0
		self._ta = 0.01  # bracket of the root in tex, t units 1/H0
		self._tb = 1.1  # t=0.93/Hbar0 (for fv0=0.778)

	def _z1(self, t):
		fv = self.fv_t(t)
		return (2.0 + fv) * (fv ** (1.0 / 3.0)) / 3.0 / t / (self.fv0 ** (1.0 / 3.0))

	def tex(self, zcmb):
		"""
		Get time t explicitly by inverting func(t,z)=0 for zcmb
		where zcmb is redshift measured in CMB frame (t units: 1/H0).
		"""
		def f(t, z):
			return self._z1(t) - (1.0 + z)

		a = self._ta
		b = self._tb
		try:
			root = optimize.brentq(f, a, b, args=(zcmb,), maxiter=400)
		except ValueError:
			sys.exit('z = {0:1.3f}\nf(a) = {1:1.3f}\nf(b) = {2:1.3f}'.format(zcmb, f(a, zcmb), f(b, zcmb)))
		return root

	def tex_array(self, zcmb, nt=20001):
		"""
		t(z) for an array of redshifts: tabulate monotonic z(t) on a
		t grid, invert by interpolation and polish with Newton steps.
		"""
		t = np.linspace(self._ta, self._tb, nt)
		z1 = self._z1(t)
		if not np.all(np.diff(z1) < 0):
			return np.array([self.tex(z) for z in zcmb])
		root = np.interp(1.0 + zcmb, z1[::-1], t[::-1])
		for _ in range(3):
			dt = 1e-6
			deriv = (self._z1(root + dt) - self._z1(root - dt)) / (2.0 * dt)
			root = root - (self._z1(root) - (1.0 + zcmb)) / deriv
		return root

	def _yint(self, Y):
		"""
		Compute F(Y), Y = t^{1/3}.
		"""
		bb = self._b ** (1.0 / 3.0)
		return (
			2.0 * Y
			+ (bb / 6.0) * np.log((Y + bb)**2 / (Y**2 - bb * Y + bb**2))
			+ bb / np.sqrt(3.0) * np.arctan((2.0 * Y - bb) / (np.sqrt(3.0) * bb))
		)

	def fv_t(self, t):
		"""
		Tracker solution as function of time.
		"""
		return 3.0 * self.fv0 * t / (3.0 * self.fv0 * t + (1.0 - self.fv0) * (2.0 + self.fv0))

	def fv_z(self, zcmb):
		"""
		Tracker solution as function of redshift.
		"""
		t = self.tex(zcmb)
		return 3.0 * self.fv0 * t / (3.0 * self.fv0 * t + (1.0 - self.fv0) * (2.0 + self.fv0))

	def dA(self, zcmb):
		"""
		Angular diameter distance divided by dH=c/H0.
		"""
		ya = self.tex(zcmb) ** (1.0 / 3.0)
		return ya**2 * (self._yint(self._y0) - self._yint(ya))

	def H0D(self, zcmb):
		return self._hf * (1.0 + zcmb) * self.dA(zcmb)

	def dL(self, zcmb):
		"""
		Luminosity distance, units Mpc.
		"""
		return self.dH * (1.0 + zcmb) * self.H0D(zcmb)

	def dL_array(self, zcmb):
		"""
		Luminosity distance in Mpc for an array of redshifts.
		"""
		ya = self.tex_array(zcmb) ** (1.0 / 3.0)
		dA = ya**2 * (self._yint(self._y0) - self._yint(ya))
		return self.dH * (1.0 + zcmb)**2 * self._hf * dA

	def mu(self, zcmb):
		"""
		Distance modulus.
		"""
		return 5.0 * np.log10(self.dL(zcmb)) + 25.0


def rundistmod(prefix, nz=20001):
	inp = np.loadtxt(prefix + 'input.txt')
	zcmb = inp[:, 0]
	N = zcmb.size

	Oms = np.linspace(0.0, 1.0, 101)
	Ols = np.linspace(0.0, 1.0, 101)
	zgrid = np.linspace(0.0, zcmb.max(), nz)

	interp = np.empty((N, 101, 101))
	for i, Om in enumerate(Oms):
		for j, Ol in enumerate(Ols):
			interp[:, i, j] = flrw(Om, Ol).dL_array(zcmb, zgrid)
	np.save(prefix + 'tabledL_lcdm.npy', interp)

	interp_ts = np.empty((N, 100))
	Oms_ts = np.linspace(0.0, 0.99, 100)
	Oms_ts[0] = 0.001
	for i, Om in enumerate(Oms_ts):
		interp_ts[:, i] = timescape(Om, H0=61.7).dL_array(zcmb)
	np.save(prefix + 'tabledL_ts.npy', interp_ts)


def subsample_tables(fullprefix, subprefix):
	"""
	Slice the distance tables of the full sample to the rows of a subsample
	drawn from it instead of recomputing them. Rows are matched on all input
	columns. Returns False (and writes nothing) if the full-sample tables are
	missing or a subsample row is not found.
	"""
	try:
		full = np.loadtxt(fullprefix + 'input.txt')
		sub = np.loadtxt(subprefix + 'input.txt')
		lcdm = np.load(fullprefix + 'tabledL_lcdm.npy', mmap_mode='r')
		ts = np.load(fullprefix + 'tabledL_ts.npy', mmap_mode='r')
	except OSError:
		return False
	rows = {tuple(r): i for i, r in enumerate(full)}
	try:
		idx = np.array([rows[tuple(r)] for r in sub])
	except KeyError:
		return False
	np.save(subprefix + 'tabledL_lcdm.npy', np.asarray(lcdm[idx]))
	np.save(subprefix + 'tabledL_ts.npy', np.asarray(ts[idx]))
	return True


if __name__ == '__main__':
	name = sys.argv[1] + '_'
	prefix = 'Pantheon/Build/PP_' + name
	rundistmod(prefix)
