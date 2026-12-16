'''
Figures and table of the seasonal-memory comparison for 2024 YR4 (run_memory.py + no_memory.py).

dT = T(with seasonal memory) - T(without), per facet, at the same rotation phase; maps and summaries use the
rotation mean of dT of each facet (the diurnal variation of dT is small at Theta_d >> 1), averaged over the
facets at the same latitude (area-weighted; on the sphere they differ only in rotation phase).

    /home/dusan/anaconda3/envs/tempest/bin/python results/yr4_memory/make_figures.py [--shape sphere_320] [--gammas 500 1000 1500]

Writes results/yr4_memory/fig_dT_map.png, fig_dT_summary.png, fig_T_latitudes.png and summary.txt.
'''
import os, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--shape', default='sphere_320')
ap.add_argument('--gammas', type=float, nargs='+', default=[500, 1000, 1500])
ap.add_argument('--suffix', default='', help='e.g. _P12h for the test run')
args = ap.parse_args()

TEXT, TEXT2, GRID = '#191919', '#666666', '#e4e4e4'
DIVERGING = LinearSegmentedColormap.from_list('dT', ['#0f4a96', '#338ced', '#9dc8f7', '#efefef',
                                                     '#f6b3ac', '#ec4647', '#9a1f20'])
ORDINAL = {0: '#84b9f3', 1: '#257de0', 2: '#0f4a96'}          # blue steps 250 / 450 / 650, light -> dark = low -> high Gamma
MEM, NOMEM = '#257de0', '#f47230'                              # categorical slots 1, 2
F_MIRI = 109.2                                                 # true anomaly of the MIRI epoch 2025-03-26 (r = 1.81 au)
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2,
                     'ytick.color': TEXT2, 'text.color': TEXT, 'axes.spines.top': False, 'axes.spines.right': False})


def load(gamma):
    d = np.load(os.path.join(HERE, 'out', f'mem_G{gamma:g}_{args.shape}{args.suffix}_dT.npz'))
    f = np.where(d['true_anomaly'] > 180, d['true_anomaly'] - 360, d['true_anomaly'])
    order = np.argsort(f)
    dT_rot = (d['T_mem'] - d['T_nomem']).mean(axis=1)[order]          # (positions, facets), rotation mean
    lat = d['lat']
    lats = np.unique(np.round(lat, 1))
    w = d['areas']
    band = np.array([[np.average(row[np.round(lat, 1) == L], weights=w[np.round(lat, 1) == L]) for L in lats]
                     for row in dT_rot])                                  # (positions, latitudes)
    Tm = d['T_mem'].mean(axis=1)[order]
    Tn = d['T_nomem'].mean(axis=1)[order]
    out = dict(f=f[order], r=d['r_au'][order], subsolar=d['subsolar_lat'][order], dT=dT_rot, band=band, Tm=Tm, Tn=Tn,
               dT_inst=(d['T_mem'] - d['T_nomem'])[order])
    if abs(out['f'][0] + 180) < 1:     # aphelion also at +180, so that the curves span the whole orbit
        out = {k: np.concatenate((v, v[:1])) for k, v in out.items()}
        out['f'][0], out['f'][-1] = -180.0, 180.0
    out.update(lat=lat, lats=lats, w=w / w.sum(), orbits=int(d['orbits_done']))
    return out


data = {g: load(g) for g in args.gammas}
ref = data[args.gammas[0]]
f = ref['f']


def f_axis(ax, labels=True):
    ticks = np.arange(-180, 181, 60)
    ax.set_xlim(-180, 180)
    ax.set_xticks(ticks)
    if labels:
        r_t = np.interp(ticks, f, ref['r'])
        ax.set_xticklabels([f'{t:d}°\n{r:.2f} au' for t, r in zip(ticks, r_t)])
        ax.set_xlabel('true anomaly (perihelion at 0°) and heliocentric distance')
    else:
        ax.set_xticklabels([])


def edges(c, lo=None, hi=None):
    m = 0.5 * (c[1:] + c[:-1])
    return np.concatenate(([c[0] - (m[0] - c[0]) if lo is None else lo], m, [c[-1] + (c[-1] - m[-1]) if hi is None else hi]))


# ---- Figure 1: dT(latitude, true anomaly) for each Gamma
vmax = max(np.abs(d['band']).max() for d in data.values())
fig, axes = plt.subplots(len(args.gammas), 1, figsize=(8.6, 2.9 * len(args.gammas) + 0.6), sharex=True,
                         constrained_layout=True, squeeze=False)
axes = axes[:, 0]
for k, (g, d) in enumerate(data.items()):
    ax = axes[k]
    im = ax.pcolormesh(edges(d['f'], -180, 180), edges(d['lats'], -90, 90), d['band'].T, cmap=DIVERGING,
                       vmin=-vmax, vmax=vmax, shading='flat')
    ff = np.linspace(-180, 180, 1441)
    sub = np.interp(ff, d['f'], d['subsolar'])
    ax.plot(ff, sub, color=TEXT, lw=1.2, ls='--')
    night = np.where(sub > 0, -(90 - sub), 90 + sub)                  # polar night: beyond this latitude
    night[1:][np.diff(np.sign(sub)) != 0] = np.nan                    # the boundary jumps pole to pole at sub = 0
    ax.plot(ff, night, color=TEXT, lw=1.0, ls=':')
    ax.set_ylim(-90, 90)
    ax.set_yticks([-90, -60, -30, 0, 30, 60, 90])
    ax.set_ylabel('latitude [°]')
    ax.set_title(f'Γ = {g:g} J m⁻² K⁻¹ s⁻½', loc='left', fontsize=10, color=TEXT)
    ax.axvline(F_MIRI, color=TEXT2, lw=0.8)
    if k == 0:
        ax.text(F_MIRI, 92, 'MIRI', fontsize=8, color=TEXT2, ha='center', va='bottom', clip_on=False)
    f_axis(ax, labels=(k == len(args.gammas) - 1))
cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.01)
cb.set_label('ΔT = T(with memory) − T(without) [K]\nrotation mean', color=TEXT)
fig.suptitle('2024 YR4 (sphere, pole 2): seasonal memory of the surface temperature', fontsize=10, x=0.01,
             ha='left')
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=TEXT, lw=1.2, ls='--'), Line2D([], [], color=TEXT, lw=1.0, ls=':'),
            Line2D([], [], color=TEXT2, lw=0.8)],
           ['subsolar latitude', 'polar-night boundary (no sunlight beyond it, toward the pole)',
            'MIRI epoch 2025-03-26'], frameon=False, loc='outside lower center', ncols=3, fontsize=8)
fig.savefig(os.path.join(HERE, f'fig_dT_map{args.suffix}.png'), dpi=160)
plt.close(fig)

# ---- Figure 2: summaries vs true anomaly
fig, axes = plt.subplots(3, 1, figsize=(8.0, 8.2), sharex=True, constrained_layout=True)
titles = ['largest ΔT over the surface (warmer with memory)', 'smallest ΔT over the surface (colder with memory)',
          'area-weighted mean |ΔT|']
for k, (g, d) in enumerate(data.items()):
    stats = [d['dT'].max(axis=1), d['dT'].min(axis=1), (np.abs(d['dT']) * d['w']).sum(axis=1)]
    for ax, y in zip(axes, stats):
        ax.plot(d['f'], y, color=ORDINAL[k], lw=2, marker='o', ms=4, label=f'Γ = {g:g}')
for ax, t in zip(axes, titles):
    ax.set_title(t, loc='left', fontsize=10, color=TEXT)
    ax.set_ylabel('K')
    ax.grid(True, color=GRID, lw=0.6)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.axvline(F_MIRI, color=TEXT2, lw=0.8)
    f_axis(ax, labels=(ax is axes[-1]))
axes[0].text(F_MIRI + 2, axes[0].get_ylim()[1], 'MIRI', fontsize=8, color=TEXT2, va='top')
axes[0].legend(frameon=False, loc='lower left', fontsize=9)
fig.suptitle('2024 YR4: difference of the surface temperature with and without seasonal memory', fontsize=10,
             x=0.01, ha='left')
fig.savefig(os.path.join(HERE, f'fig_dT_summary{args.suffix}.png'), dpi=160)
plt.close(fig)

# ---- Figure 3: temperatures with and without memory at three latitudes (middle Gamma)
g_mid = args.gammas[len(args.gammas) // 2]
d = data[g_mid]
targets = [d['lats'].max(), d['lats'][np.argmin(np.abs(d['lats']))], d['lats'].min()]
fig, axes = plt.subplots(3, 1, figsize=(8.0, 7.6), sharex=True, constrained_layout=True)
for ax, L in zip(axes, targets):
    sel = np.round(d['lat'], 1) == L
    ax.plot(d['f'], np.average(d['Tm'][:, sel], axis=1, weights=d['w'][sel]), color=MEM, lw=2, marker='o', ms=4,
            label='with seasonal memory (Tempestovsky)')
    ax.plot(d['f'], np.average(d['Tn'][:, sel], axis=1, weights=d['w'][sel]), color=NOMEM, lw=2, marker='o', ms=4,
            label='without (periodic diurnal solution at fixed position)')
    ax.set_title(f'latitude {L:+.1f}°', loc='left', fontsize=10, color=TEXT)
    ax.set_ylabel('rotation-mean T [K]')
    ax.grid(True, color=GRID, lw=0.6)
    ax.axvline(F_MIRI, color=TEXT2, lw=0.8)
    ax.set_ylim(bottom=0)
    f_axis(ax, labels=(ax is axes[-1]))
axes[0].text(F_MIRI, axes[0].get_ylim()[1], 'MIRI', fontsize=8, color=TEXT2, ha='center', va='bottom')
fig.suptitle(f'2024 YR4, Γ = {g_mid:g}: surface temperature near the poles and at the equator', fontsize=10,
             x=0.01, ha='left')
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc='outside lower center', fontsize=9, ncols=2)
fig.savefig(os.path.join(HERE, f'fig_T_latitudes{args.suffix}.png'), dpi=160)
plt.close(fig)

# ---- Table
lines = ['dT = T(with seasonal memory) - T(without), rotation mean per facet [K]; sphere ' + args.shape,
         'f = true anomaly, r [au], subsolar latitude [deg]; min/max over facets; mean |dT| area-weighted;',
         'inst. = min/max of the instantaneous dT over facets and the rotation', '']
for g, d in data.items():
    lines.append(f'Gamma = {g:g} (orbit {d["orbits"]})')
    lines.append(f"{'f':>6} {'r':>6} {'subsol':>7} | {'dT min':>7} {'dT max':>7} {'mean|dT|':>8} | {'inst min':>8} {'inst max':>8}")
    for j in range(len(d['f'])):
        lines.append(f"{d['f'][j]:6.0f} {d['r'][j]:6.3f} {d['subsolar'][j]:7.1f} | {d['dT'][j].min():7.1f} "
                     f"{d['dT'][j].max():7.1f} {np.sum(np.abs(d['dT'][j]) * d['w']):8.1f} | "
                     f"{d['dT_inst'][j].min():8.1f} {d['dT_inst'][j].max():8.1f}")
    lines.append('')
open(os.path.join(HERE, f'summary{args.suffix}.txt'), 'w').write('\n'.join(lines))
print('\n'.join(lines[:12]))
print('written figures and summary to', HERE)
