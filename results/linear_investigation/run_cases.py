'''
Investigation of the differences between Tempestovsky and the linear Yarkovsky theory (yarko_eccentric).
Runs full and linearized Tempestovsky for given cases and compares them with the linear model.

    python results/linear_investigation/run_cases.py --a 1 --e 0 --TI 100 --P 12 --gamma 0 90 [--tag name]

Setup as in results/linear_comparison: 80-facet sphere (R = 238.975 m), rotation about a fixed axis, implicit
Crank-Nicolson solver, domain 4.5 seasonal skin depths, dz = 0.1 diurnal skin depth, deep-temperature correction,
rho 500, C 1000, eps 0.95, albedo 0. Linearized emission uses T_ref = T_star / sqrt(2) at the current distance.
For gamma = 0 the linear model is purely diurnal, for gamma = 90 purely seasonal.
'''
import os, re, sys, time, argparse, subprocess, itertools
import numpy as np
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
PY = os.environ.get('TEMPEST_PYTHON', '/home/dusan/anaconda3/envs/tempest/bin/python')
BASE = open(os.path.join(REPO, 'data/config/config_vokrouhlicky_test.yaml')).read()
sys.path.insert(0, os.path.join(REPO, 'Vokrouhlicky model'))
from linearni_model_eccentric import yarko_eccentric

R = 238.97541362458387          # volume-equivalent radius of the 80-facet sphere [m]
RHO, CP, EPS, ALBEDO = 500.0, 1000.0, 0.95, 0.0
DZ, N_SEASONAL = 0.1, 4.5


def setv(text, key, value):
    pat = re.compile(rf'^{key}:.*$', re.M)
    line = f'{key}: {value}'
    return pat.sub(line, text) if pat.search(text) else text + f'\n{line}\n'


def parse(path):
    if not os.path.exists(path):
        return None
    d = {}
    for line in open(path):
        k, _, v = line.partition(':')
        d[k.strip()] = v.strip()
    return d if 'drift (m/s)' in d else None


def run(job, a, e, threads):
    gamma, P, TI, mode, tag = job
    name = f'{tag}_g{gamma}_P{P}_TI{TI}_{mode}'
    gamma, P, TI = float(gamma), float(P), float(TI)
    out = f'{HERE}/out/{name}.txt'
    if parse(out):
        return name, parse(out)
    p_orb_h = 365.25 * 24 * a ** 1.5
    n_skin = N_SEASONAL * np.sqrt(p_orb_h / P)
    c = BASE
    for k, v in [('thermal_inertia', TI), ('density', RHO), ('specific_heat_capacity', CP), ('emissivity', EPS),
                 ('albedo', ALBEDO), ('a_au', a), ('ecc', e), ('beta_L', 90 - gamma), ('lambda_L', 0),
                 ('P_phi_h', P / 2), ('E_ratio', 1.0), ('n_skin_depths', round(n_skin, 2)),
                 ('n_layers', int(np.ceil(n_skin / DZ))), ('implicit_timesteps_per_day', 200),
                 ('n_jobs', threads), ('orbital_initialisation', 0),
                 ('linearized_emission', 'true' if mode == 'lin' else 'false'),
                 ('yarkovsky_tolerance', 1.0e-3), ('yarkovsky_abs_tolerance', 1.0e-10),
                 ('min_orbits', 3), ('max_orbits', 15), ('deep_temperature_correction', 'true'),
                 ('output_file', f'"{out}"'), ('progress_file', f'"{HERE}/out/{name}_p.txt"')]:
        c = setv(c, k, v)
    cfg = f'{HERE}/cfg/{name}.yaml'
    open(cfg, 'w').write(c)
    t0 = time.time()
    with open(f'{HERE}/log/{name}.log', 'w') as log:
        subprocess.run([PY, 'tempest.py', '--config', cfg], cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    print(f'{name}: {time.time() - t0:.0f} s', flush=True)
    return name, parse(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', type=float, default=1.0)
    ap.add_argument('--e', type=float, default=0.0)
    ap.add_argument('--TI', type=float, nargs='+', default=[100])
    ap.add_argument('--P', type=float, nargs='+', default=[12])
    ap.add_argument('--gamma', type=float, nargs='+', default=[0, 90])
    ap.add_argument('--tag', default=None)
    ap.add_argument('--parallel', type=int, default=4)
    ap.add_argument('--threads', type=int, default=2)
    args = ap.parse_args()
    tag = args.tag or f'a{args.a:g}_e{args.e:g}'
    for d in ('cfg', 'out', 'log'):
        os.makedirs(f'{HERE}/{d}', exist_ok=True)
    fmt = lambda x: f'{x:g}'
    jobs = [(fmt(g), fmt(P), fmt(TI), m, tag) for g, P, TI, m in
            itertools.product(args.gamma, args.P, args.TI, ('full', 'lin'))]
    with ThreadPoolExecutor(args.parallel) as ex:
        res = dict(ex.map(lambda j: run(j, args.a, args.e, args.threads), jobs))

    print(f'\na = {args.a} au, e = {args.e}; drift in m/s; differences relative to the linear model')
    print(f"{'gamma':>5} {'P[h]':>5} {'TI':>6} | {'linear':>11} {'full':>11} {'linearized':>11} | "
          f"{'full/lin-1':>10} {'linz/lin-1':>10} {'full/linz-1':>11} | orbits f/l, T range full [K]")
    for g, P, TI in itertools.product(args.gamma, args.P, args.TI):
        lin = yarko_eccentric(args.a, args.e, RHO, TI ** 2 / (RHO * CP), CP, R, g, P, 1 - ALBEDO, EPS, 0)
        f = res.get(f'{tag}_g{fmt(g)}_P{fmt(P)}_TI{fmt(TI)}_full')
        l = res.get(f'{tag}_g{fmt(g)}_P{fmt(P)}_TI{fmt(TI)}_lin')
        df = float(f['drift (m/s)']) if f else np.nan
        dl = float(l['drift (m/s)']) if l else np.nan
        print(f'{g:5g} {P:5g} {TI:6g} | {lin:11.4e} {df:11.4e} {dl:11.4e} | {100 * (df / lin - 1):9.2f}% '
              f'{100 * (dl / lin - 1):9.2f}% {100 * (df / dl - 1):10.2f}% | {f and f.get("orbits")}/{l and l.get("orbits")}, '
              f'{f and f.get("T surface min, max last orbit (K)")}')
