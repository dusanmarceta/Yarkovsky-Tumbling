'''
Seasonal memory of the surface temperature of 2024 YR4: the solution WITHOUT memory and the difference.

For every rotation recorded by run_memory.py the same model (same facets, absorbed insolation of every step,
depth grid, Crank-Nicolson scheme, implicit_orbit_step of the solver) is solved periodically over that one
rotation, i.e. with the body frozen at that point of the orbit, as in a thermophysical model without seasonal
memory (TPM): the periodic diurnal solution with an insulating bottom. In that state the mean conducted flux
is zero, so <S> = eps sigma <T_s^4> and the deep layers are uniform at the mean surface temperature. As in a
TPM the domain is shallow: the nodes of the same grid down to --tpm-depth diurnal skin depths (default 12; the
diurnal wave is e^-12 there), so that the start-up transient dies out in tens of rotations (on the full depth of
6 seasonal skin depths it would decay only algebraically). Facets without insolation during the rotation are at
0 K, as in such a TPM.

Iteration: every column starts uniform at (<S>/(eps sigma))^(1/4); after each rotation all layers of a facet
are shifted by the Newton step of the energy balance, (<S> - eps sigma <T_s^4>) / (4 eps sigma <T_s>^3).
Stops when the shift is < 1e-6 K and the surface temperatures change by < 1e-5 K between two rotations; the
result is then checked to be periodic (one more rotation without shift).

    /home/dusan/anaconda3/envs/tempest/bin/python results/yr4_memory/no_memory.py out/mem_G1000_sphere_320.npz [...]

Writes <input>_dT.npz: T_mem, T_nomem (positions, steps, facets), latitude of the facets, true anomaly,
distance and subsolar latitude of each position, iterations and periodicity check.
'''
import os, sys, argparse, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, REPO)
from src.model.solvers.tempestovsky_implicit import scheme_coefficients, implicit_orbit_step, conduction_coefficients

SIGMA = 5.670374419e-8


def periodic_rotation(S, spacings, kappa_dt, theta, const1, rad_coeff, emissivity, tol_shift=1e-6, tol_T=1e-5,
                      max_rotations=5000):
    '''Periodic solution over one rotation. S: (steps, facets) absorbed insolation [W/m^2]; spacings: (n-1,)
    node distances of the (shallow) grid [m]; kappa_dt: kappa * dt [m^2]. Returns T_surface (steps, facets), the
    number of rotations and the periodicity error [K].'''
    n_steps, n_facets = S.shape
    a0, aW, aE = conduction_coefficients(spacings, kappa_dt)
    n_layers = aW.shape[0]
    q, inv_d, tE, eW, eE = scheme_coefficients(aW, aE, theta, False)
    q_be, inv_d_be, tE_be, _, _ = scheme_coefficients(aW, aE, 1.0, False)
    S = np.ascontiguousarray(S, dtype=np.float64)
    S_mean = S.mean(axis=0)
    lit = S_mean > 0
    T = np.zeros((n_facets, n_layers))
    T[lit] = (S_mean[lit] / (emissivity * SIGMA))[:, None] ** 0.25
    Ts = np.zeros((n_steps, n_facets))
    Ts_old = None

    def rotation(T):
        for t in range(n_steps):
            implicit_orbit_step(T, S[t], S[t - 1], const1, rad_coeff, a0, q, inv_d, tE, eW, eE,
                                q_be, inv_d_be, tE_be, theta, 0.0)
            Ts[t] = T[:, 0]

    for it in range(1, max_rotations + 1):
        rotation(T)
        mean_T = Ts.mean(axis=0)
        mean_T4 = (Ts ** 4).mean(axis=0)
        shift = np.zeros(n_facets)
        shift[lit] = (S_mean[lit] - emissivity * SIGMA * mean_T4[lit]) / (4 * emissivity * SIGMA * mean_T[lit] ** 3)
        shift = np.clip(shift, -0.5 * mean_T, mean_T)      # damping for barely lit facets (small T^3)
        T += shift[:, None]
        change = np.inf if Ts_old is None else np.abs(Ts - Ts_old).max()
        Ts_old = Ts.copy()
        if np.abs(shift).max() < tol_shift and change < tol_T:
            break
    # periodicity check: one more rotation without shift, the whole column must return to its start
    T_start = T.copy()
    rotation(T)
    periodic_error = np.abs(T - T_start).max()
    return Ts.copy(), it, periodic_error


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--orbit', default='last', choices=['last', 'prev'], help='which recorded orbit')
    ap.add_argument('--tpm-depth', type=float, default=12.0, help='depth of the TPM domain [diurnal skin depths]')
    args = ap.parse_args()
    for path in args.files:
        path = path if os.path.isabs(path) else os.path.join(HERE, path)
        d = np.load(path)
        o = args.orbit
        normals = d['normals'] / np.linalg.norm(d['normals'], axis=1)[:, None]
        lat = np.degrees(np.arcsin(normals[:, 2]))          # body z = spin axis
        n_pos = len(d['targets'])
        T_mem = d[f'{o}_T']
        spacings = np.diff(d['layer_depths'])
        kappa_dt = float(d['a0']) * spacings[0] ** 2
        rho_c = float(d['density']) * float(d['specific_heat_capacity'])
        kappa = float(d['thermal_inertia']) ** 2 / rho_c ** 2
        skin = np.sqrt(kappa * int(d['steps_per_rotation']) * float(d['delta_t']) / (2 * np.pi))
        n_tpm = int(np.searchsorted(d['layer_depths'], args.tpm_depth * skin)) + 1
        spacings_tpm = spacings[:n_tpm - 1]
        T_nomem = np.zeros_like(T_mem)
        iters, per_err = np.zeros(n_pos, int), np.zeros(n_pos)
        t0 = time.time()
        for j in range(n_pos):
            T_nomem[j], iters[j], per_err[j] = periodic_rotation(
                d[f'{o}_insolation'][j], spacings_tpm, kappa_dt, float(d['theta']), float(d['const1']),
                float(d['rad_coeff']), float(d['emissivity']))
        f = np.degrees(d[f'{o}_true_anomaly'][:, 0])
        subsolar = np.degrees(np.arcsin(d[f'{o}_sun_body'][:, :, 2].mean(axis=1)))
        out = path.replace('.npz', f'_dT{"" if o == "last" else "_prev"}.npz')
        np.savez_compressed(out, T_mem=T_mem, T_nomem=T_nomem, lat=lat, areas=d['areas'], true_anomaly=f,
                            r_au=d[f'{o}_r_au'][:, 0], subsolar_lat=subsolar, iterations=iters, periodic_error=per_err, tpm_nodes=n_tpm,
                            insolation=d[f'{o}_insolation'], gamma=d['gamma'], orbits_done=d['orbits_done'])
        dT = T_mem - T_nomem
        print(f'{os.path.basename(path)} ({o} orbit = {int(d["orbits_done"]) - (o == "prev")}): {time.time() - t0:.0f} s, '
              f'rotations {iters.min()}..{iters.max()}, periodicity error max {per_err.max():.1e} K, TPM domain '
              f'{n_tpm} nodes, {np.sum(spacings_tpm) / skin:.1f} diurnal skin depths (full grid {len(spacings) + 1})')
        print(f"{'f':>6} {'r':>6} {'subsol':>7} | {'dT min':>7} {'dT max':>7} {'<|dT|>':>7} | T_mem range      T_nomem range")
        w = d['areas'] / d['areas'].sum()
        for j in range(n_pos):
            m = dT[j].mean(axis=0)
            print(f'{f[j]:6.1f} {d[f"{o}_r_au"][j, 0]:6.3f} {subsolar[j]:7.1f} | {dT[j].min():7.1f} {dT[j].max():7.1f} '
                  f'{np.sum(w * np.abs(m)):7.1f} | {T_mem[j].min():6.1f}..{T_mem[j].max():6.1f}  '
                  f'{T_nomem[j].min():6.1f}..{T_nomem[j].max():6.1f}')
        print('written', out)
