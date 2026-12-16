'''
Seasonal memory of the surface temperature of 2024 YR4: the run WITH memory.

Full Tempestovsky run on a sphere (volume-equivalent D = 60.8 m) on the orbit of 2024 YR4 with pole 2 of
Mueller et al. (2026) in the orbital frame (lambda_L 185.8, beta_L -8.8, obliquity 98.8), P = 19.46341 min,
rho 2500, C 700, eps 0.9, Bond albedo 0.07, implicit solver, 100 steps per rotation, geometric layer grid
(r = 1.05, first layer 0.1 diurnal skin depth, 6 seasonal skin depths), as results/layer_grid case Y@g1.05
(only the shape and the thermal inertia differ). The orbit is repeated until the drift converges.

The solver is not changed; wrappers (as in results/paper/apophis_temperature.py) record, in every orbit, one
full rotation (timesteps_per_day steps) starting at each of the --positions true anomalies (equally spaced,
from perihelion): surface temperatures of all facets, the absorbed insolation of every step, the Sun direction
in the body frame, the distance, and the temperature profile of all facets at the start of the rotation.
These are the input of no_memory.py, which solves the same model periodically over that one rotation (the body
frozen at that point of the orbit, as a thermophysical model without seasonal memory).

    /home/dusan/anaconda3/envs/tempest/bin/python results/yr4_memory/run_memory.py --gamma 1000 [--shape sphere_320.stl]

Writes results/yr4_memory/out/mem_G<gamma>_<shape>.npz after every orbit (last two orbits in full, the
rotation means of all orbits), and the usual drift output file next to it.
'''
import argparse, os, sys, tempfile, time
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, REPO)

parser = argparse.ArgumentParser()
parser.add_argument('--gamma', type=float, required=True, help='thermal inertia [J m^-2 K^-1 s^-1/2]')
parser.add_argument('--shape', default='sphere_320.stl', help='shape in results/yr4_memory/shapes')
parser.add_argument('--positions', type=int, default=36, help='number of recorded positions on the orbit')
parser.add_argument('--threads', type=int, default=2)
parser.add_argument('--min-orbits', type=int, default=3)
parser.add_argument('--max-orbits', type=int, default=8)
parser.add_argument('--bench-steps', type=int, default=0,
                    help='only time this many orbit steps (insolation sections included), then stop')
parser.add_argument('--rotation-h', type=float, default=19.46341 / 60, help='rotation period [h] (test runs only)')
args = parser.parse_args()

os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
name = f"mem_G{args.gamma:g}_{os.path.splitext(args.shape)[0]}"
if args.rotation_h != 19.46341 / 60:
    name += f'_P{args.rotation_h:g}h'
OUT = os.path.join(HERE, 'out', name + '.npz')

with open(os.path.join(REPO, 'results', 'layer_grid', 'cfg', 'new_Y@g1.05.yaml')) as f:
    cfg = yaml.safe_load(f)
work = tempfile.mkdtemp(prefix='yr4_memory_')
cfg.update({'silent_mode': True, 'remote': False, 'shape_model_file': args.shape,
            'shape_model_directory': os.path.join(HERE, 'shapes') + os.sep,
            'thermal_inertia': args.gamma, 'n_jobs': args.threads, 'P_phi_h': args.rotation_h / 2,
            'min_orbits': args.min_orbits, 'max_orbits': args.max_orbits,
            'output_file': os.path.join(HERE, 'out', name + '.txt'),
            'progress_file': os.path.join(HERE, 'out', name + '_p.txt')})
config_path = os.path.join(work, 'config.yaml')
with open(config_path, 'w') as f:
    yaml.safe_dump(cfg, f)
open(cfg['progress_file'], 'w').close()

import src.model.insolation as insolation_module
import src.model.solvers.tempestovsky as solver_module
from src.model.solvers.tempestovsky_implicit import YarkovskyImplicitSolver

TARGETS = 2 * np.pi * np.arange(args.positions) / args.positions     # true anomalies of the recorded rotations
state = {'orbit': 0, 'k': 0, 'steps': 0, 'records': {}, 'previous': None, 'means': [], 't0': None}
orig_section = solver_module.calculate_insolation_orbit_section
orig_tumbling = insolation_module.compute_tumbling_dynamics
orig_step = YarkovskyImplicitSolver.orbit_step


def tumbling(*a, **kw):
    state['rotation'] = orig_tumbling(*a, **kw)
    return state['rotation']


def save():
    '''Write the completed orbits: the last two in full, the rotation-mean surface temperatures of all.'''
    sim, solver = state['simulation'], state['solver']
    a0, aW, aE = solver._grid[1:]
    theta, const1, rad_coeff, _ = solver._orbit_scheme
    normals = np.array([facet.normal for facet in state['shape_model']])
    areas = np.array([facet.area for facet in state['shape_model']])
    data = dict(gamma=args.gamma, shape=args.shape, targets=TARGETS, orbits_done=state['orbit_done'],
                normals=normals, areas=areas, layer_depths=sim.layer_depths, delta_t=sim.delta_t,
                steps_per_rotation=sim.timesteps_per_day, a0=a0, aW=aW, aE=aE, theta=theta, const1=const1,
                rad_coeff=rad_coeff, emissivity=sim.emissivity, albedo=sim.albedo, density=sim.density,
                specific_heat_capacity=sim.specific_heat_capacity, thermal_inertia=sim.thermal_inertia,
                T_mean_all_orbits=np.array(state['means']))
    for tag, rec in (('last', state['records_done']), ('prev', state['previous'])):
        if rec is None:
            continue
        for key in ('T', 'insolation', 'profile', 'sun_body', 'r_au', 'true_anomaly'):
            data[f'{tag}_{key}'] = np.array([rec[j][key] for j in range(len(TARGETS))])
    np.savez_compressed(OUT + '.tmp.npz', **data)
    os.replace(OUT + '.tmp.npz', OUT)


def finish_orbit():
    recs = state['records']
    if state['orbit'] == 0 or len(recs) < len(TARGETS) or any(len(r['T']) < state['n_rot'] for r in recs.values()):
        return
    for r in recs.values():
        for key in ('T', 'insolation', 'sun_body', 'r_au', 'true_anomaly'):
            r[key] = np.array(r[key])
    state['previous'] = state.get('records_done')
    state['records_done'] = recs
    state['orbit_done'] = state['orbit']
    state['means'].append([recs[j]['T'].mean(axis=0) for j in range(len(TARGETS))])
    save()


def section(thermal_data, shape_model, simulation, config, steps, orbit_section, **kw):
    out = orig_section(thermal_data, shape_model, simulation, config, steps, orbit_section, **kw)
    state.update(measured=kw.get('initialisation') == 0, true_anomaly=np.mod(out[1], 2 * np.pi), distance=out[2],
                 k=0, shape_model=shape_model, simulation=simulation, n_rot=simulation.timesteps_per_day)
    if state['measured'] and orbit_section == 0:
        if state['t0'] is None:
            state['t0'] = time.time()
        finish_orbit()
        state['orbit'] += 1
        state['records'] = {}
    return out


def step(self, thermal_data, current_insolation, simulation):
    state['solver'] = self
    k = state['k']
    state['k'] += 1
    recording = []
    if state['measured']:
        f = state['true_anomaly'][k]
        recs = state['records']
        for j, target in enumerate(TARGETS):
            if j not in recs and 0.0 <= np.mod(f - target, 2 * np.pi) < np.deg2rad(2.0):
                recs[j] = {'T': [], 'insolation': [], 'sun_body': [], 'r_au': [], 'true_anomaly': [],
                           'profile': np.array(thermal_data.layer_temperatures, copy=True)}
            if j in recs and len(recs[j]['T']) < state['n_rot']:
                recording.append(j)
    T = orig_step(self, thermal_data, current_insolation, simulation)
    for j in recording:
        r = state['records'][j]
        sun = state['rotation']['r_body'][k]
        r['T'].append(np.array(T[:, 0]))
        r['insolation'].append(np.array(current_insolation))
        r['sun_body'].append(sun / np.linalg.norm(sun))
        r['r_au'].append(state['distance'][k])
        r['true_anomaly'].append(state['true_anomaly'][k])
    if state['measured'] and args.bench_steps:
        state['steps'] += 1
        if state['steps'] == args.bench_steps:
            dt = (time.time() - state['t0']) / args.bench_steps
            print(f"BENCH {args.shape} G{args.gamma:g}: {dt * 1e6:.0f} us/step -> "
                  f"{dt * simulation.timesteps_per_orbit / 3600:.2f} h/orbit ({simulation.timesteps_per_orbit} steps)",
                  flush=True)
            os._exit(0)
    return T


insolation_module.compute_tumbling_dynamics = tumbling
solver_module.calculate_insolation_orbit_section = section
YarkovskyImplicitSolver.orbit_step = step

t_start = time.time()
os.chdir(work)
sys.argv = ['tempest.py', '--config', config_path]
import tempest
tempest.main()
finish_orbit()      # the last orbit (no further section 0 follows it)
print(f'{name}: {state.get("orbit_done")} orbits recorded, {time.time() - t_start:.0f} s, written {OUT}', flush=True)
