# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from parameter_freq import Timescape, LCDM, Milne

plt.rc('text', usetex=True)
plt.rc('font', family='serif')
fig_width_pt = 244.0
text_width_pt = 508.0

inches_per_pt = 1.0 / 72.27
golden_mean = (np.sqrt(5.0) - 1.0) / 2.0
fig_width = fig_width_pt * inches_per_pt * 1.5
fig_width_full = text_width_pt * inches_per_pt * 1.5
fig_height = fig_width_full * golden_mean * 0.4

plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11
plt.rcParams['legend.fontsize'] = 11
axlabelfontsize = 14

zmin = np.linspace(0.0, 0.1, 41)
models = ['TS', 'LCDM', 'Milne']
fctns = {'TS': Timescape, 'LCDM': LCDM, 'Milne': Milne}
colors = {'TS': 'C0', 'LCDM': 'C3', 'Milne': 'k'}
variables = {
	'omega': r'$\Omega_{M0}$', 'a': r'$\alpha$', 'b': r'$\beta$', 'x': r'$x_1^{}$', 'c': r'$c$',
	'M': r'$M$', 'ax': r'$\alpha x_1^{}$', 'bc': r'$-\beta c$', 'Da': r'$\Delta \alpha$',
	'Db': r'$\Delta \beta$', 'Dx': r'$\Delta x_1^{}$', 'Dc': r'$\Delta c$',
	'Dax': r'$\Delta (\alpha x_1^{})$', 'Dbc': r'$\Delta (-\beta c)$',
}
comparenames = {
	'PP_1690': 'P+1690',
	'PP_1690jla': 'P+580',
	'PP_JLA_Common/JLA_comm': 'JLA580',
	'PP_JLA_Common/JLA': 'JLA740',
	'PP_1690jlamargfull': 'P+580, Marginalised',
	'PP_1690margfull': 'P+1690, Marginalised',
}
alllines = ['dashed', '-', '-', 'dashed', 'dashed', '-']

prefixes = [
	'Pantheon/Build/PP_1690random1000_',
	'Pantheon/Build/PP_1690random580marg_',
	'Pantheon/Build/PP_JLA_Common/JLA_740random580_',
]
meannames = {
	'Pantheon/Build/PP_1690random1000_': r'RS, $N = 1000$',
	'Pantheon/Build/PP_1690random580marg_': r'RS, Marg., $N = 580$',
	'Pantheon/Build/PP_JLA_Common/JLA_740random580_': r'RS of JLA, $N = 580$',
}

comparefiles = [
	'PP_1690', 'PP_JLA_Common/JLA', 'PP_JLA_Common/JLA_comm',
	'PP_1690jla', 'PP_1690jlamargfull', 'PP_1690margfull',
]
inputfiles = [str(i) for i in range(50)]


def getvalues(path, fctn, ref=None, cols=zmin):
	data = pd.DataFrame(fctn(np.loadtxt(path)), index=['omega', 'a', 'b', 'x', 'c', 'M'], columns=cols).T
	data['ax'] = data.a * data.x
	data['bc'] = -1.0 * data.b * data.c
	if ref is not None:
		data['Da'] = data.a - ref.a
		data['Db'] = data.b - ref.b
		data['Dx'] = data.x - ref.x
		data['Dc'] = data.c - ref.c
		data['Dax'] = data.ax - ref.ax
		data['Dbc'] = data.bc - ref.bc
	return data


def getmodeldata(model, allfilenames, prefix=prefixes[0], cols=zmin):
	if len(comparefiles) == 0:
		return pd.concat({f: getvalues(prefix + f + '_' + model + '.txt', fctns[model], cols=cols) for f in allfilenames}, axis=1)
	ref = getvalues('Pantheon/Build/' + comparefiles[0] + '_' + model + '.txt', fctns[model], cols=zmin)
	if len(cols) != len(ref.index):
		return pd.concat({f: getvalues(prefix + f + '_' + model + '.txt', fctns[model], cols=cols) for f in allfilenames}, axis=1)
	return pd.concat({f: getvalues(prefix + f + '_' + model + '.txt', fctns[model], ref) for f in allfilenames}, axis=1)


fulldata = {m: getmodeldata(m, inputfiles) for m in models}
meandata = {m: fulldata[m].T.groupby(level=1).median().T for m in fulldata.keys()}
stddata = {m: fulldata[m].T.groupby(level=1).std(ddof=1).T for m in fulldata.keys()}
comparedata = {m: getmodeldata(m, comparefiles, prefix='Pantheon/Build/') for m in models}

zminreduced = np.array([0.01, 0.033, 0.05, 0.075, 0.1])
if len(prefixes) > 1:
	otherfulldata = {
		p: {m: getmodeldata(m, inputfiles, p, cols=(zminreduced if p == prefixes[1] else zmin)) for m in fulldata.keys()}
		for p in prefixes[1:]
	}
	othermeandata = {p: {m: otherfulldata[p][m].T.groupby(level=1).median().T for m in fulldata.keys()} for p in otherfulldata.keys()}
	otherstddata = {p: {m: otherfulldata[p][m].T.groupby(level=1).std(ddof=1).T for m in fulldata.keys()} for p in otherfulldata.keys()}

vs = ['a', 'b', 'x', 'c']
plot_models = ['TS', 'LCDM']
fig = plt.figure('paper', figsize=(fig_width_full, fig_height * len(vs)))
for i, v in enumerate(vs):
	ylim = {'x': [-0.15, 0.2], 'c': [-0.045, -0.005], 'a': [0.12, 0.20], 'b': [2.95, 4.4], 'ax': [-0.02, 0.03], 'bc': [0.025, 0.25]}[v]
	plt.subplot2grid((len(vs), 30), (i, 0), colspan=10)
	p = prefixes[2]
	for m in plot_models:
		for f in ['PP_JLA_Common/JLA', 'PP_JLA_Common/JLA_comm']:
			labelfm = comparenames[f] + ',\n' + {'TS': 'Timescape', 'LCDM': r'$\Lambda$CDM'}[m]
			ls = alllines[comparefiles.index(f)]
			plt.plot(zmin, comparedata[m].loc[:, (f, v)], linestyle=ls, color=colors[m], label=labelfm)
		labelp = meannames[p] + ',\n' + {'TS': 'Timescape', 'LCDM': r'$\Lambda$CDM'}[m]
		plt.plot(zmin, othermeandata[p][m].loc[:, v], lw=2, color=colors[m], label=labelp, linestyle=(0, (3, 2, 1, 2, 1, 2)))
		plt.fill_between(
			zmin,
			othermeandata[p][m].loc[:, v] - otherstddata[p][m].loc[:, v],
			othermeandata[p][m].loc[:, v] + otherstddata[p][m].loc[:, v],
			lw=0, color=colors[m], alpha=0.3,
		)
	if i == len(vs) - 1:
		plt.legend(loc='lower right', bbox_to_anchor=(0.9, -1.53))
	if i == 0:
		plt.title('JLA')
	plt.ylim(*ylim)
	plt.ylabel(fontsize=axlabelfontsize, ylabel=variables[v])
	yticks = np.linspace(*ylim, 5)
	plt.yticks(yticks[:-1] if i > 0 else yticks)
	plt.xlim(0, 0.1)
	xticks, _ = plt.xticks()
	if i < len(vs) - 1:
		plt.xticks(xticks, [])
	else:
		plt.xticks(xticks[:-1])
	plt.xlabel(fontsize=axlabelfontsize, xlabel=r'$z_{\mathrm{min}}^{}$')
	plt.grid()

	plt.subplot2grid((len(vs), 30), (i, 10), colspan=10)
	for m in plot_models:
		for f in ['PP_1690', 'PP_1690jla']:
			labelfm = comparenames[f] + ',\n' + {'TS': 'Timescape', 'LCDM': r'$\Lambda$CDM'}[m]
			ls = alllines[comparefiles.index(f)]
			plt.plot(zmin, comparedata[m].loc[:, (f, v)], linestyle=ls, color=colors[m], label=labelfm)
		labelp = meannames[prefixes[0]] + ',\n' + {'TS': 'Timescape', 'LCDM': r'$\Lambda$CDM'}[m]
		plt.plot(zmin, meandata[m].loc[:, v], lw=2, color=colors[m], label=labelp, linestyle=(0, (3, 2, 1, 2, 1, 2)))
		plt.fill_between(
			zmin, meandata[m].loc[:, v] - stddata[m].loc[:, v],
			meandata[m].loc[:, v] + stddata[m].loc[:, v], lw=0, color=colors[m], alpha=0.3,
		)
	if i == len(vs) - 1:
		plt.legend(loc='lower right', bbox_to_anchor=(0.82, -1.53))
	if i == 0:
		plt.title('Pantheon+')
	plt.ylim(*ylim)
	plt.yticks(yticks, [])
	plt.xlim(0, 0.1)
	if i < len(vs) - 1:
		plt.xticks(xticks, [])
	else:
		plt.xticks(xticks[:-1])
	plt.xlabel(fontsize=axlabelfontsize, xlabel=r'$z_{\mathrm{min}}^{}$')
	plt.grid()

	plt.subplot2grid((len(vs), 30), (i, 20), colspan=10)
	p = prefixes[1]
	for m in plot_models:
		for f in ['PP_1690margfull', 'PP_1690jlamargfull']:
			labelfm = comparenames[f] + ',\n' + {'TS': 'Timescape', 'LCDM': r'$\Lambda$CDM'}[m]
			margf = f.split('margfull')[0]
			ls = alllines[comparefiles.index(margf)]
			plt.plot(zmin, comparedata[m].loc[:, (f, v)], linestyle=ls, color=colors[m], label=labelfm)
		labelp = meannames[prefixes[1]] + ',\n' + {'TS': 'Timescape', 'LCDM': r'$\Lambda$CDM'}[m]
		plt.plot(zminreduced, othermeandata[p][m].loc[:, v], lw=2, color=colors[m], label=labelp, alpha=1, ls=(0, (3, 2, 1, 2, 1, 2)))
		plt.fill_between(
			zminreduced,
			othermeandata[p][m].loc[:, v] - otherstddata[p][m].loc[:, v],
			othermeandata[p][m].loc[:, v] + otherstddata[p][m].loc[:, v],
			lw=0, color=colors[m], alpha=0.3,
		)
	if i == len(vs) - 1:
		plt.legend(loc='lower right', bbox_to_anchor=(0.9, -1.52))
	if i == 0:
		plt.title('Pantheon+ Marginalised')
	plt.ylim(*ylim)
	plt.yticks(yticks, [])
	plt.xlim(0, 0.1)
	if i < len(vs) - 1:
		plt.xticks(xticks, [])
	else:
		plt.xticks(xticks[:-1])
	plt.xlabel(fontsize=axlabelfontsize, xlabel=r'$z_{\mathrm{min}}^{}$')
	plt.grid()

plt.subplots_adjust(wspace=0.5, hspace=0.05 if len(vs) > 1 else None)
plt.savefig(bbox_inches='tight', fname='fig4_sample_comparison_plot_' + str(len(vs)) + 'vars.pdf', format='pdf')
