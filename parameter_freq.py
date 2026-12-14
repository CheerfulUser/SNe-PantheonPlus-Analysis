# -*- coding: utf-8 -*-
import numpy as np


def Timescape(timescape, includeLogV=False):
	TS_omega = np.transpose(timescape[0])
	TS_alpha = np.transpose(timescape[1])
	TS_x = np.transpose(timescape[2])
	TS_beta = np.transpose(timescape[4])
	TS_c = np.transpose(timescape[5])
	TS_M = timescape[7]

	if includeLogV is not False and includeLogV != 0:
		TS_fv = 0.5 * (np.sqrt(9.0 - 8.0 * TS_omega) - 1.0)
		V_x = np.transpose(timescape[3])
		V_c = np.transpose(timescape[6])
		V_M = np.transpose(timescape[8])
		if includeLogV == 1:
			return TS_fv, TS_alpha, TS_x, np.log10(V_x), TS_beta, TS_c, np.log10(V_c), TS_M, np.log10(V_M)
		elif includeLogV == 2:
			return TS_omega, TS_alpha, TS_x, V_x, TS_beta, TS_c, V_c, TS_M, V_M
		elif includeLogV == 3:
			return TS_fv, TS_alpha, TS_x, V_x, TS_beta, TS_c, V_c, TS_M, V_M

	return TS_omega, TS_alpha, TS_beta, TS_x, TS_c, TS_M


def LCDM(lamCDM, includeLogV=False):
	lamCDM_omega = np.transpose(lamCDM[0])
	lamCDM_alpha = np.transpose(lamCDM[2])
	lamCDM_x = np.transpose(lamCDM[3])
	lamCDM_beta = np.transpose(lamCDM[5])
	lamCDM_c = np.transpose(lamCDM[6])
	lamCDM_M = lamCDM[8]

	if includeLogV is not False and includeLogV != 0:
		V_x = np.transpose(lamCDM[4])
		V_c = np.transpose(lamCDM[7])
		V_M = np.transpose(lamCDM[9])
		if includeLogV == 1:
			return lamCDM_omega, lamCDM_alpha, lamCDM_x, np.log10(V_x), lamCDM_beta, lamCDM_c, np.log10(V_c), lamCDM_M, np.log10(V_M)
		elif includeLogV in (2, 3):
			return lamCDM_omega, lamCDM_alpha, lamCDM_x, V_x, lamCDM_beta, lamCDM_c, V_c, lamCDM_M, V_M

	return lamCDM_omega, lamCDM_alpha, lamCDM_beta, lamCDM_x, lamCDM_c, lamCDM_M


def Milne(milne, includeLogV=False):
	milne_omega = np.transpose(milne[0])
	milne_alpha = np.transpose(milne[2])
	milne_x = np.transpose(milne[3])
	milne_beta = np.transpose(milne[5])
	milne_c = np.transpose(milne[6])
	milne_M = milne[8]

	if includeLogV is not False and includeLogV != 0:
		V_x = np.transpose(milne[4])
		V_c = np.transpose(milne[7])
		V_M = np.transpose(milne[9])
		if includeLogV == 1:
			return milne_omega, milne_alpha, milne_x, np.log10(V_x), milne_beta, milne_c, np.log10(V_c), milne_M, np.log10(V_M)
		elif includeLogV in (2, 3):
			return milne_omega, milne_alpha, milne_x, V_x, milne_beta, milne_c, V_c, milne_M, V_M

	return milne_omega, milne_alpha, milne_beta, milne_x, milne_c, milne_M
