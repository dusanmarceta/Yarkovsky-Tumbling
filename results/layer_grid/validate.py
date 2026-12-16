'''
Validation of the geometric (non-uniform) layer grid of the implicit solver.

    python results/layer_grid/validate.py --label baseline --cases S1 S2 S3 AP

Every case is a config (sphere cases from config_vokrouhlicky_test.yaml as in results/linear_investigation,
Apophis from config_apophis.yaml) plus overrides. The label only names the output files, so the same case
can be run with the code before and after a change (label "baseline" = code before the geometric grid).
Grid variants are appended to the case name: S1@g1.05 = case S1 with layer_grid geometric, r = 1.05.
'''
import os, re, sys, time, argparse, subprocess
import numpy as np
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get('TEMPEST_REPO', os.path.abspath(os.path.join(HERE, '..', '..')))
PY = os.environ.get('TEMPEST_PYTHON', '/home/dusan/anaconda3/envs/tempest/bin/python')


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


def sphere(a, e, gamma, P, TI, mode):
    '''Sphere case as in results/linear_investigation/run_cases.py (domain 4.5 seasonal skin depths, dz 0.1).'''
    n_skin = round(4.5 * np.sqrt(365.25 * 24 * a ** 1.5 / P), 2)
    return 'data/config/config_vokrouhlicky_test.yaml', [
        ('thermal_inertia', TI), ('density', 500.0), ('specific_heat_capacity', 1000.0), ('emissivity', 0.95),
        ('albedo', 0.0), ('a_au', a), ('ecc', e), ('beta_L', 90 - gamma), ('lambda_L', 0), ('P_phi_h', P / 2),
        ('E_ratio', 1.0), ('n_skin_depths', n_skin), ('n_layers', int(np.ceil(n_skin / 0.1))),
        ('implicit_timesteps_per_day', 200), ('orbital_initialisation', 0),
        ('linearized_emission', 'true' if mode == 'lin' else 'false'),
        ('yarkovsky_tolerance', 1.0e-3), ('yarkovsky_abs_tolerance', 1.0e-10),
        ('min_orbits', 3), ('max_orbits', 15), ('deep_temperature_correction', 'true')]


CASES = {
    'S1': sphere(1.0, 0.5, 60, 48, 1000, 'full'),   # eccentric, diurnal + seasonal
    'S2': sphere(1.0, 0.5, 60, 48, 1000, 'lin'),    # the same with linearized emission
    'S3': sphere(1.0, 0.0, 90, 48, 500, 'full'),    # purely seasonal, low thermal inertia
    'AP': ('data/config/config_apophis.yaml', []),  # tumbling Apophis, 200 facets, 48 skin depths / 480 layers
    # 2024 YR4 (Mueller et al. 2026): ellipsoid a/b 1.28, b/c 1.45, D 60.8 m (80 facets), P 19.46341 min,
    # pole 2 (232, -11) ecliptic = (185.8, -8.8) in the orbital frame, Gamma 1000, rho 2500, C 700, eps 0.9,
    # Bond albedo 0.07; only usable with a geometric grid (variants Y@g<r>), 6 seasonal skin depths
    'Y': ('data/config/config_vokrouhlicky_test.yaml', [
        ('shape_model_file', '"YR4_ellipsoid_80.stl"'), ('shape_model_directory', f'"{HERE}/shapes/"'),
        ('thermal_inertia', 1000.0), ('density', 2500.0), ('specific_heat_capacity', 700.0), ('emissivity', 0.9),
        ('albedo', 0.07), ('a_au', 2.515989042462611), ('ecc', 0.6613330031901985),
        ('lambda_L', 185.8), ('beta_L', -8.8), ('P_phi_h', 19.46341 / 60 / 2), ('E_ratio', 1.0),
        ('n_seasonal_skin_depths', 6), ('implicit_timesteps_per_day', 100), ('orbital_initialisation', 0),
        ('linearized_emission', 'false'), ('yarkovsky_tolerance', 1.0e-3), ('yarkovsky_abs_tolerance', 0.0),
        ('min_orbits', 3), ('max_orbits', 8), ('deep_temperature_correction', 'true')]),
}
# quick check of the YR4 setup with a 12 h rotation (2900 instead of 107 846 rotations per orbit)
CASES['Ysmoke'] = (CASES['Y'][0], CASES['Y'][1] + [('P_phi_h', 6.0)])


def grid_overrides(base_overrides, variant):
    '''variant "g<r>": geometric grid, first layer as the uniform dz, same depth as the uniform grid.'''
    if not variant:
        return []
    r = float(variant[1:])
    ov = dict(base_overrides)
    if 'n_seasonal_skin_depths' in ov:      # depth already given in seasonal skin depths
        return [('layer_grid', 'geometric'), ('layer_growth_ratio', r), ('first_layer_thickness', 0.1)]
    n_skin, n_layers = float(ov.get('n_skin_depths', 48)), int(ov.get('n_layers', 480))
    dz = n_skin / n_layers
    # depth of the deepest node of the uniform grid, so that r = 1 gives the same nodes
    return [('layer_grid', 'geometric'), ('layer_growth_ratio', r), ('first_layer_thickness', dz),
            ('n_skin_depths', dz * (n_layers - 1))]


def run(name, label, threads):
    case, _, variant = name.partition('@')
    base, overrides = CASES[case]
    out = f'{HERE}/out/{label}_{name}.txt'
    if parse(out):
        return name, parse(out)
    c = open(os.path.join(REPO, base)).read()
    for k, v in overrides + grid_overrides(overrides, variant) + [
            ('n_jobs', threads), ('output_file', f'"{out}"'), ('progress_file', f'"{HERE}/out/{label}_{name}_p.txt"')]:
        c = setv(c, k, v)
    cfg = f'{HERE}/cfg/{label}_{name}.yaml'
    open(cfg, 'w').write(c)
    t0 = time.time()
    with open(f'{HERE}/log/{label}_{name}.log', 'w') as log:
        subprocess.run([PY, 'tempest.py', '--config', cfg], cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    res = parse(out)
    if res is not None:
        with open(out, 'a') as f:
            f.write(f'wall time (s): {dt:.1f}\n')
    print(f'{label}_{name}: {dt:.0f} s', flush=True)
    return name, parse(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', required=True)
    ap.add_argument('--cases', nargs='+', required=True)
    ap.add_argument('--parallel', type=int, default=3)
    ap.add_argument('--threads', type=int, default=2)
    args = ap.parse_args()
    for d in ('cfg', 'out', 'log'):
        os.makedirs(f'{HERE}/{d}', exist_ok=True)
    with ThreadPoolExecutor(args.parallel) as ex:
        res = dict(ex.map(lambda n: run(n, args.label, args.threads), args.cases))
    for n in args.cases:
        r = res.get(n)
        print(f'{n:12s} drift {r and r["drift (m/s)"]}  orbits {r and r.get("orbits")}  time {r and r.get("wall time (s)")}')
