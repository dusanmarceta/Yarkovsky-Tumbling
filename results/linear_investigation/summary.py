'''
Summary of the runs in results/linear_investigation/out compared with the linear model.

    python results/linear_investigation/summary.py [--tag a1_e0] [--a 1] [--e 0]

Prints, for every (gamma, P, Gamma) with a finished full and/or linearized run, the drift of the linear model, of
full and of linearized Tempestovsky and their relative differences. When both gamma and 180 - gamma are finished,
the drift is split by the mirror symmetry of a sphere on a circular orbit (reversing the spin) into the part that
changes sign (diurnal-like, D = (d(gamma) - d(180-gamma))/2) and the part that does not (seasonal-like,
S = (d(gamma) + d(180-gamma))/2), for Tempestovsky and for the linear model alike.
'''
import os, re, sys, glob, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_cases import parse, yarko_eccentric, R, RHO, CP, EPS, ALBEDO


def linear(a, e, gamma, P, TI):
    return yarko_eccentric(a, e, RHO, TI ** 2 / (RHO * CP), CP, R, gamma, P, 1 - ALBEDO, EPS, 0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='a1_e0')
    ap.add_argument('--a', type=float, default=1.0)
    ap.add_argument('--e', type=float, default=0.0)
    args = ap.parse_args()
    runs = {}
    for f in glob.glob(f'{HERE}/out/{args.tag}_g*_P*_TI*_*.txt'):
        m = re.fullmatch(rf'{args.tag}_g([\d.]+)_P([\d.]+)_TI([\d.]+)_(full|lin)\.txt', os.path.basename(f))
        r = parse(f) if m else None
        if r:
            g, P, TI, mode = float(m.group(1)), float(m.group(2)), float(m.group(3)), m.group(4)
            runs[(g, P, TI, mode)] = float(r['drift (m/s)'])
    keys = sorted({k[:3] for k in runs})
    pct = lambda x, y: 100 * (x / y - 1) if np.isfinite(x) else np.nan
    print(f'a = {args.a} au, e = {args.e}; drift [1e-7 m/s]; differences relative to the linear model')
    print(f"{'gamma':>5} {'P[h]':>5} {'TI':>5} | {'linear':>9} {'full':>9} {'lineariz.':>9} | {'full':>8} {'lineariz.':>9} {'full/linz':>9}")
    for g, P, TI in keys:
        lin = linear(args.a, args.e, g, P, TI)
        f, l = runs.get((g, P, TI, 'full'), np.nan), runs.get((g, P, TI, 'lin'), np.nan)
        print(f'{g:5g} {P:5g} {TI:5g} | {lin * 1e7:9.4f} {f * 1e7:9.4f} {l * 1e7:9.4f} | {pct(f, lin):7.2f}% '
              f'{pct(l, lin):8.2f}% {pct(f, l):8.2f}%')
    pairs = [(g, P, TI) for g, P, TI in keys if g < 90 and (180 - g, P, TI) in {k for k in keys}]
    if pairs:
        print('\nsplit by symmetry: D = (d(g) - d(180-g))/2 (diurnal-like), S = (d(g) + d(180-g))/2 (seasonal-like)')
        print(f"{'gamma':>5} {'P[h]':>5} {'TI':>5} | {'D lin':>9} {'D full':>9} {'D linz':>9} {'full':>8} {'linz':>8} | "
              f"{'S lin':>9} {'S full':>9} {'S linz':>9} {'full':>8} {'linz':>8}")
        for g, P, TI in pairs:
            l1, l2 = linear(args.a, args.e, g, P, TI), linear(args.a, args.e, 180 - g, P, TI)
            out = []
            for mode in ('full', 'lin'):
                d1, d2 = runs.get((g, P, TI, mode), np.nan), runs.get((180 - g, P, TI, mode), np.nan)
                out.append(((d1 - d2) / 2, (d1 + d2) / 2))
            Dl, Sl = (l1 - l2) / 2, (l1 + l2) / 2
            (Df, Sf), (Dz, Sz) = out
            print(f'{g:5g} {P:5g} {TI:5g} | {Dl * 1e7:9.4f} {Df * 1e7:9.4f} {Dz * 1e7:9.4f} {pct(Df, Dl):7.2f}% {pct(Dz, Dl):7.2f}% | '
                  f'{Sl * 1e7:9.4f} {Sf * 1e7:9.4f} {Sz * 1e7:9.4f} {pct(Sf, Sl):7.2f}% {pct(Sz, Sl):7.2f}%')
