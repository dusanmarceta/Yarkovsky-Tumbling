import matplotlib.pyplot as plt

import numpy as np
from numba import jit
from .base_solver import TemperatureSolver
from src.utilities.utils import conditional_print, compute_tumbling_dynamics
from src.model.insolation import calculate_insolation, calculate_insolation_whole_orbit, calculate_insolation_orbit_section
from src.model.simulation import ThermalData_propagation
import astropy.constants as const
import time
import os

import sys

#from src.utilities.tumbling_final_2 import compute_tumbling_dynamics

# Standalone numba functions
@jit(nopython=True)
def calculate_secondary_radiation(temperatures, visible_facets, view_factors, self_heating_const):
    if len(visible_facets) == 0 or len(view_factors) == 0:
        return 0.0
    return self_heating_const * np.sum(temperatures[visible_facets]**4 * view_factors)

@jit(nopython=True)
def calculate_temperatures(temperatures, layer_temperatures, insolation, visible_facets_list, 
                        view_factors_list, const1, const2, const3, self_heating_const,
                        timesteps_per_day, n_layers, include_self_heating):

    n_facets = temperatures.shape[0]
    current_column = 0  # Use column 0 for current timestep
    prev_column = 1    # Use column 1 for previous timestep

    for time_step in range(timesteps_per_day):
        # Swap columns for next iteration
        current_column, prev_column = prev_column, current_column
        
        for i in range(n_facets):
            # Surface temperature calculation
            prev_temp = layer_temperatures[i, prev_column, 0]
            prev_temp_layer1 = layer_temperatures[i, prev_column, 1]
            
            insolation_term = insolation[i, time_step] * const1
            re_emitted_radiation_term = -const2 * (prev_temp**4)
            
            secondary_radiation_term = 0.0
            if include_self_heating:
                secondary_radiation_term = calculate_secondary_radiation(
                    layer_temperatures[:, prev_column, 0], 
                    visible_facets_list[i], 
                    view_factors_list[i], 
                    self_heating_const
                )
            
            conducted_heat_term = const3 * (prev_temp_layer1 - prev_temp)
            
            # The surface node holds half a layer (finite volume), hence the factor 2
            new_temp = (prev_temp + 2.0 * (
                    insolation_term + 
                    re_emitted_radiation_term + 
                    conducted_heat_term + 
                    secondary_radiation_term))

            temperatures[i, time_step] = new_temp
            layer_temperatures[i, current_column, 0] = new_temp
            
            # Update subsurface temperatures
            for layer in range(1, n_layers - 1):
                prev_layer = layer_temperatures[i, prev_column, layer]
                prev_layer_plus = layer_temperatures[i, prev_column, layer + 1]
                prev_layer_minus = layer_temperatures[i, prev_column, layer - 1]

                layer_temperatures[i, current_column, layer] = (
                    prev_layer + 
                    const3 * (prev_layer_plus - 
                            2 * prev_layer + 
                            prev_layer_minus)
                )
                    
    return temperatures



def update_thermal_state(thermal_data, current_insolation, simulation):
    '''
    thermal_data.layer_temperatures: (n_facets, n_layers) - trenutne temperature
    current_insolation: (n_facets) - fluks za ovaj specifični trenutak na orbiti
    '''
    T = thermal_data.layer_temperatures
    T_new = np.copy(T)

    coeff = simulation.thermal_diffusivity * simulation.delta_t / (simulation.layer_thickness**2)
    
    if coeff > 0.5:
        print("Upozorenje: Model je numerički nestabilan.")

    T_new[:, 1:-1] = T[:, 1:-1] + coeff * (T[:, 2:] - 2*T[:, 1:-1] + T[:, :-2])
    T_new[:, -1] = T_new[:, -2]
    
    # OVDE JE BILA GREŠKA: 
    # Dodajemo [:, 0] i [:, 1] da bi rezultat bio (1266,) a ne (1266, 45)
    conduction_to_subsurface = simulation.thermal_conductivity * (T[:, 0] - T[:, 1]) / simulation.layer_thickness

    # Sada će ova linija raditi jer su svi nizovi (1266,)
    # The surface node holds half a layer (finite volume): heat capacity rho*c*dz/2
    dT_surf = (simulation.delta_t / (simulation.density * simulation.specific_heat_capacity * 0.5 * simulation.layer_thickness)) * (current_insolation - simulation.emissivity * const.sigma_sb.value * T[:, 0]**4 - conduction_to_subsurface)
    
    T_new[:, 0] = T[:, 0] + dT_surf
    
    return T_new


def update_thermal_state_thickness(thermal_data, current_insolation, simulation):
    '''
    thermal_data.layer_temperatures: (n_facets, n_layers) - trenutne temperature
    current_insolation: (n_facets) - fluks za ovaj specifični trenutak na orbiti
    '''
    T = thermal_data.layer_temperatures
    T_new = np.copy(T)

    dz = simulation.layer_thickness

    coeff = simulation.thermal_diffusivity * simulation.delta_t / (np.min(dz)**2)
    
    if coeff > 0.5:
        print("Upozorenje: Model je numerički nestabilan.")

    # rastojanja između centara slojeva
    dz_center_up = (dz[1:-1] + dz[2:]) / 2
    dz_center_down = (dz[:-2] + dz[1:-1]) / 2

    # temperaturni gradijenti
    grad_up = (T[:, 2:] - T[:, 1:-1]) / dz_center_up
    grad_down = (T[:, 1:-1] - T[:, :-2]) / dz_center_down

    # divergencija fluksa
    laplacian = (grad_up - grad_down) / dz[1:-1]

    T_new[:, 1:-1] = T[:, 1:-1] + simulation.thermal_diffusivity * simulation.delta_t * laplacian

    # donja granica (adiabatska)
    T_new[:, -1] = T_new[:, -2]

    # provodjenje sa površine u podzemlje (centar-centar)
    dz_surface = (dz[0] + dz[1]) / 2
    conduction_to_subsurface = simulation.thermal_conductivity * (T[:, 0] - T[:, 1]) / dz_surface

    # energetski bilans površinskog sloja
    dT_surf = (simulation.delta_t / (simulation.density * simulation.specific_heat_capacity * dz[0])) * (
        current_insolation
        - simulation.emissivity * const.sigma_sb.value * T[:, 0]**4
        - conduction_to_subsurface
    )

    T_new[:, 0] = T[:, 0] + dT_surf

    thermal_data.layer_temperatures = T_new




    
'''
ADDED 

'''

# def geometry_for_yarko(shape_model):
#     positions = np.array([facet.position for facet in shape_model])
#     normals   = np.array([facet.normal   for facet in shape_model])
#     areas     = np.array([facet.area     for facet in shape_model])

#     volume = (1.0 / 3.0) * np.sum(
#         areas * np.einsum('ij,ij->i', positions, normals)
#     )

#     return abs(volume), normals, areas



import numpy as np

def geometry_for_yarko(shape_model):
    # Izvlačenje podataka preko atributa koji garantovano postoje
    positions = np.array([facet.position for facet in shape_model])
    raw_normals = np.array([facet.normal for facet in shape_model])
    areas = np.array([facet.area for facet in shape_model])

    # 1. Normalizacija normala (zaštita od loše zapisanih STL fajlova)
    norms = np.linalg.norm(raw_normals, axis=1, keepdims=True)
    # Sprečavanje deljenja sa nulom za degenerisane trouglove
    norms[norms == 0] = 1.0 
    normals = raw_normals / norms

    # 2. Računanje zapremine preko Teoreme o divergenciji
    # V = (1/3) * sum( Area * (Position . Normal) )
    dot_products = np.einsum('ij,ij->i', positions, normals)
    volume = (1.0 / 3.0) * np.sum(areas * dot_products)

    return abs(volume), normals, areas


def calculate_yarkovsky(simulation, normals, areas, asteroid_mass, r_rad, r_trans, true_anomaly, sun_distance, temperatures):
    
    # F points along the emitting normals; the recoil force on the body is -F.
    # r_rad points away from the Sun and r_trans against the orbital motion, so
    # B = (-F).(-r_trans) and R = (-F).r_rad.
    T_ref = getattr(simulation, 'T_lin_ref', 0.0)
    if T_ref > 0.0:
        # Linearized emission: T^4 -> T_ref^4 + 4 T_ref^3 (T - T_ref)
        T4 = T_ref**4 + 4.0 * T_ref**3 * (temperatures - T_ref)
    else:
        T4 = temperatures**4
    F=2/3*simulation.emissivity*const.sigma_sb.value / const.c.value * np.sum(T4[:, None] * normals * areas[:, None], axis=0)
     
    B = np.dot(F, r_trans)
        
    # Radial thermal force
    R = -np.dot(F, r_rad)

    
    dadt = 2 * simulation.mean_motion * (simulation.a_au * const.au.value)**2 / const.GM_sun.value * (
                   R * simulation.a_au * const.au.value * simulation.ecc * np.sin(true_anomaly) / np.sqrt(1-simulation.ecc**2) + 
                   B * simulation.a_au**2 * const.au.value * np.sqrt(1-simulation.ecc**2) / sun_distance)/asteroid_mass
            
    # dadt = 2 * simulation.a_au / simulation.mean_motion / sun_distance * np.sqrt(1 - simulation.ecc**2) * B / asteroid_mass
            
  
    return dadt


def orbit_sections(n_steps, n_facets, max_memory_mb):
    '''
    Split n_steps timesteps into sections such that the insolation data precomputed for a section fit
    into max_memory_mb. Per timestep these are the insolation of all facets (float64) plus ~1 kB for the
    rotation matrices, Sun directions and the tumbling solution. While a section is computed the arrays of
    the previous one are still alive, so the peak is twice one section. Returns the number of timesteps
    in each section (sizes differ by at most 1).
    '''
    bytes_per_step = 8 * n_facets + 1024
    max_steps = max(1, int(max_memory_mb * 1024**2 // (2 * bytes_per_step)))
    n_sections = max(1, int(np.ceil(n_steps / max_steps)))
    sizes = np.full(n_sections, n_steps // n_sections, dtype=int)
    sizes[:n_steps % n_sections] += 1
    return sizes


def aitken_limit(values, ratio_tolerance=0.1):
    '''
    Aitken extrapolation of a geometrically converging sequence from its last three values.
    The sequence is accepted as geometric only if the last two ratios of consecutive changes are both in
    (0, 1) and differ by less than ratio_tolerance (the first orbits are usually dominated by faster modes).
    Returns None otherwise or if there are fewer than four values.
    '''
    if len(values) < 4:
        return None
    changes = np.diff(values[-4:])
    if np.any(changes == 0):
        return values[-1]
    ratios = changes[1:] / changes[:-1]
    if np.any(ratios <= 0) or np.any(ratios >= 1) or abs(ratios[1] - ratios[0]) > ratio_tolerance:
        return None
    a, b = changes[1], changes[2]
    return values[-1] - b * b / (b - a)


class YarkovskySolver(TemperatureSolver):
    def __init__(self):
        super().__init__("tempest_standard_yarko")
        self.required_parameters = [
            "emissivity",
            "density",
            "specific_heat_capacity",
            "thermal_conductivity",
            "n_layers",
            "convergence_target",
            "beaming_factor"
        ]

    def diurnal_day(self, thermal_data, simulation, config, const1, const2, const3, self_heating_const):
        """Advance the temperatures over one rotation (diurnal initialisation). Overridden by the implicit solver."""
        return calculate_temperatures(
            thermal_data.temperatures,
            thermal_data.layer_temperatures,
            thermal_data.insolation,
            thermal_data.visible_facets,
            thermal_data.thermal_view_factors,
            const1, const2, const3, self_heating_const,
            simulation.timesteps_per_day, simulation.n_layers,
            config.include_self_heating
        )

    def orbit_step(self, thermal_data, current_insolation, simulation):
        """Advance the temperatures by one timestep along the orbit. Overridden by the implicit solver."""
        return update_thermal_state(thermal_data, current_insolation, simulation)

    def solve(self, thermal_data, shape_model, simulation, config):
        ''' 
        This is the main calculation function for the thermophysical body model. It calls the necessary functions to read in the shape model, set material and model properties, calculate 
        insolation and temperature arrays, and iterate until the model converges.
        '''

        # Geometry for Yarkovsky
        
        volume, normals, areas = geometry_for_yarko(shape_model)
        asteroid_mass = volume * simulation.density
        

#        # indeks najblizi ekvatoru
#        idx_equator = np.argmin(np.abs(normals[:,2]))
#
#        # indeks najblizi polu
#        idx_pole = np.argmax(np.abs(normals[:,2]))

        poluprecnik = (3 * volume /4 / np.pi)**(1/3)

        # Initialize constants
        const1 = simulation.delta_t / (simulation.layer_thickness * simulation.density * simulation.specific_heat_capacity)
        const2 = simulation.emissivity * simulation.beaming_factor * 5.67e-8 * simulation.delta_t / (simulation.layer_thickness * simulation.density * simulation.specific_heat_capacity)
        const3 = simulation.thermal_diffusivity * simulation.delta_t / simulation.layer_thickness**2
        self_heating_const = 5.670374419e-8 * simulation.delta_t * simulation.emissivity**2 / (simulation.layer_thickness * simulation.density * simulation.specific_heat_capacity)

        convergence_error = simulation.convergence_target + 1
        day = 0
        error_history = []
        comparison_temps = thermal_data.temperatures[:, 0].copy()
        
        # Initialization


        # unikuta dnevna inicijacija
        while day <= simulation.max_days and (day < simulation.min_days or convergence_error > simulation.convergence_target):
            current_day_temperature = self.diurnal_day(
                thermal_data, simulation, config,
                const1, const2, const3, self_heating_const
            )

            # Check for invalid temperatures
            for i in range(len(shape_model)):
                for time_step in range(simulation.timesteps_per_day):
                    if np.isnan(current_day_temperature[i, time_step]) or np.isinf(current_day_temperature[i, time_step]) or current_day_temperature[i, time_step] < 0:
                        conditional_print(config.silent_mode, f"Invalid temperature {current_day_temperature[i, time_step]} K detected for facet {i} at timestep {time_step}")
                        return {
                            "final_day_temperatures": None,
                            "final_day_temperatures_all_layers": None,
                            "final_timestep_temperatures": None,
                            "days_to_convergence": day,
                            "mean_temperature_error": None,
                            "max_temperature_error": None
                        }

            if config.calculate_energy_terms:
                energy_terms = self.calculate_energy_terms(
                    current_day_temperature, 
                    thermal_data.insolation,
                    simulation.delta_t,
                    simulation.emissivity,
                    simulation.beaming_factor,
                    simulation.density,
                    simulation.specific_heat_capacity,
                    simulation.layer_thickness,
                    simulation.thermal_conductivity,
                    simulation.timesteps_per_day,
                    simulation.n_layers
                )
                
                thermal_data.insolation_energy = energy_terms[:, :, 0]
                thermal_data.re_emitted_energy = energy_terms[:, :, 1]
                thermal_data.surface_energy_change = energy_terms[:, :, 2]
                thermal_data.conducted_energy = energy_terms[:, :, 3]
                thermal_data.unphysical_energy_loss = energy_terms[:, :, 4]

            # Calculate convergence
            temperature_errors = np.abs(current_day_temperature[:, 0] - comparison_temps)
            
            if config.convergence_method == 'mean':
                convergence_error = np.mean(temperature_errors)
            else:
                convergence_error = np.max(temperature_errors)

            max_temperature_error = np.max(temperature_errors)
            mean_temperature_error = np.mean(temperature_errors)

            conditional_print(config.silent_mode, f"Day: {day} | Mean Temperature error: {mean_temperature_error:.6f} K | Max Temp Error: {max_temperature_error:.6f} K")
            
            comparison_temps = current_day_temperature[:, 0].copy()
            error_history.append(convergence_error)
            day += 1
            
        # Check for invalid temperatures
        for i in range(len(shape_model)):
            for time_step in range(simulation.timesteps_per_day):
                if np.isnan(current_day_temperature[i, time_step]) or np.isinf(current_day_temperature[i, time_step]) or current_day_temperature[i, time_step] < 0:
                    conditional_print(config.silent_mode, f"Invalid temperature {current_day_temperature[i, time_step]} K detected for facet {i} at timestep {time_step}")
                    return {
                        "final_day_temperatures": None,
                        "final_day_temperatures_all_layers": None,
                        "final_timestep_temperatures": None,
                        "days_to_convergence": day,
                        "mean_temperature_error": None,
                        "max_temperature_error": None
                    }

        if config.calculate_energy_terms:
            energy_terms = self.calculate_energy_terms(
                current_day_temperature, 
                thermal_data.insolation,
                simulation.delta_t,
                simulation.emissivity,
                simulation.beaming_factor,
                simulation.density,
                simulation.specific_heat_capacity,
                simulation.layer_thickness,
                simulation.thermal_conductivity,
                simulation.timesteps_per_day,
                simulation.n_layers
            )
            
            thermal_data.insolation_energy = energy_terms[:, :, 0]
            thermal_data.re_emitted_energy = energy_terms[:, :, 1]
            thermal_data.surface_energy_change = energy_terms[:, :, 2]
            thermal_data.conducted_energy = energy_terms[:, :, 3]
            thermal_data.unphysical_energy_loss = energy_terms[:, :, 4]
            
        print('**********************************************')
        print('**********************************************')
        print('**********************************************')
        print('Diurnal Initialization finished') 
        print('delta t', simulation.delta_t)
        print('**********************************************')
        print('**********************************************')
        print('**********************************************')
        
        
        
        # The insolation is precomputed section by section, the number of sections follows from the memory limit
        max_insolation_memory_mb = float(getattr(simulation, 'max_insolation_memory_mb', 500))
        
        
        
# 

#        
        
        counter = 0
        thermal_data.layer_temperatures = thermal_data.layer_temperatures[:, 1, :]
        last_state = 0
        simulation.total_initialisation_time = 0.0
        
        if getattr(simulation, 'orbital_initialisation', 0) > 0:
            
            number_of_rotations = np.floor(simulation.orbital_period * simulation.orbital_initialisation/simulation.rotation_period_s) # OK
            
            total_number_of_initial_timesteps = (number_of_rotations * simulation.timesteps_per_day).astype(int)
            
            simulation.orbital_initialisation = number_of_rotations * simulation.rotation_period_s / simulation.orbital_period # OK
            timesteps_per_orbit_section = orbit_sections(total_number_of_initial_timesteps, len(shape_model), max_insolation_memory_mb)
            number_of_initial_sections = len(timesteps_per_orbit_section)
            
            
            simulation.total_initialisation_time = (total_number_of_initial_timesteps) * simulation.delta_t

#            surface_history = np.zeros([len(areas), np.sum(timesteps_per_orbit_section)])
#            mean_T = np.zeros(np.sum(timesteps_per_orbit_section))
#            mean_insolation = np.zeros(np.sum(timesteps_per_orbit_section))
#            true_anomaly_orbit = np.zeros(np.sum(timesteps_per_orbit_section))
#            r_sun = np.zeros(np.sum(timesteps_per_orbit_section))


            '''
            ovde treba da se izvrti u nazad da bi se dobilo inicijalno stanje
            
            
            
            
            '''
            
            # print('broj koraka')
            # print(timesteps_per_orbit_section)


            
         
            for orbit_section in range(number_of_initial_sections):
                
                if orbit_section == 0:
                    
                    reverse_rotation = compute_tumbling_dynamics(dt = -simulation.delta_t, timesteps = total_number_of_initial_timesteps, 
                                                         y0 = simulation.y0,
                                                         I = simulation.I, 
                                                         r_inertial = np.tile(np.array([1, 0, 0]), (total_number_of_initial_timesteps, 1)), # doesn't matter
                                                         lambda_L_deg = simulation.lambda_L,
                                                         beta_L_deg = simulation.beta_L,
                                                         initialisation = 1
                                                         )
                    initial_rotation_state = reverse_rotation['last_state']
                else:
                    initial_rotation_state = last_state
                    
                
                
                precomputed_insolation, true_anomaly, current_sun_distance, r_rad, r_trans, last_state = calculate_insolation_orbit_section(thermal_data, shape_model, simulation, config, timesteps_per_orbit_section, orbit_section, initial_rotation_state = initial_rotation_state, initialisation = 1)
    
    
                # print(f'initial insolation = {np.mean(precomputed_insolation)}')
    
                # print(f'last state = {initial_rotation_state}')
                
                for t in range(timesteps_per_orbit_section[orbit_section]):
        
    
                    simulation.current_r_au = current_sun_distance[t]  # heliocentric distance [au] for linearized emission
                    thermal_data.layer_temperatures = self.orbit_step(thermal_data, precomputed_insolation[:, t], simulation)
        
                    surface_temperatures = thermal_data.layer_temperatures[:, 0]

        
        print('**********************************************')
        print('**********************************************')
        print('**********************************************')
        print('       Seasonal Initialization finished       ')
        print('**********************************************')
        print('**********************************************')
        print('**********************************************')
        
        
        # Only the range of the surface temperature over an orbit is kept (a full history would need
        # n_facets x timesteps_per_orbit values, too much for fast rotators on long orbits)
        
        mean_T = np.zeros(simulation.timesteps_per_orbit)
        mean_insolation = np.zeros(simulation.timesteps_per_orbit)
        drift = np.zeros(simulation.timesteps_per_orbit)
        
        true_anomaly_orbit = np.zeros(simulation.timesteps_per_orbit)
        r_sun = np.zeros(simulation.timesteps_per_orbit)

        
        timesteps_per_orbit_section = orbit_sections(simulation.timesteps_per_orbit, len(shape_model), max_insolation_memory_mb)
        number_of_orbit_sections = len(timesteps_per_orbit_section)
        print(f"Orbit: {simulation.timesteps_per_orbit} timesteps in {number_of_orbit_sections} sections "
              f"(max_insolation_memory_mb = {max_insolation_memory_mb:g})")
        
        # if simulation.version == 'new':
        #     timesteps_per_orbit_section[-1] = simulation.timesteps_per_orbit - sum(timesteps_per_orbit_section[:-1]) + 100
        
        
        os.makedirs("output", exist_ok=True)

        # Convergence of the drift: the orbit is repeated (the thermal and rotation state carry over
        # from one orbit to the next) until the error of the mean drift is below
        # max(yarkovsky_tolerance * |drift|, yarkovsky_abs_tolerance). The error is the change of the drift
        # between the last two orbits or, once the drift converges geometrically (see aitken_limit), |d_k - d_inf|
        # if larger, with d_inf the Aitken extrapolation (the change underestimates the error by rho/(1 - rho)).
        # With yarkovsky_extrapolate, d_inf is reported as the result, otherwise the drift of the last orbit.
        yarkovsky_tolerance = float(getattr(simulation, 'yarkovsky_tolerance', 1e-3))
        yarkovsky_abs_tolerance = float(getattr(simulation, 'yarkovsky_abs_tolerance', 0.0))
        yarkovsky_extrapolate = bool(getattr(simulation, 'yarkovsky_extrapolate', True))
        min_orbits = int(getattr(simulation, 'min_orbits', 4))
        max_orbits = int(getattr(simulation, 'max_orbits', 20))

        # Deep temperature correction: in the periodic steady state the time mean of the heat equation
        # gives d2<T>/dz2 = 0, and with the insulating bottom <T(z)> is the same at every depth, equal to the
        # mean surface temperature. The slowest transient (relaxation of the deep layers, ~L^2/kappa) is
        # removed by shifting every layer by <T_surface> - <T(z)> after each orbit (zero in the steady state).
        deep_temperature_correction = bool(getattr(simulation, 'deep_temperature_correction', True))

        last_state = simulation.y0
        drift_history = []
        yarkovsky_converged = False

        for orbit in range(max_orbits):
            counter = 0
            T_surface_min, T_surface_max = np.inf, -np.inf
            if deep_temperature_correction:
                layer_temperature_sum = np.zeros(thermal_data.layer_temperatures.shape)

    #        thermal_data.layer_temperatures = thermal_data.layer_temperatures[:, 1, :]
            for orbit_section in range(number_of_orbit_sections):
            
                (
                    precomputed_insolation,
                    true_anomaly,
                    current_sun_distance,
                    r_rad,
                    r_trans,
                    last_state
                ) = calculate_insolation_orbit_section(
                    thermal_data,
                    shape_model,
                    simulation,
                    config,
                    timesteps_per_orbit_section,
                    orbit_section,
                    initial_rotation_state = last_state,
                    initialisation=0
                )
        
                # # Dodavanje rezultata na kraj fajlova
                # with open(f"output/precomputed_insolation_{simulation.version}.npy", "ab") as f:
                #     np.save(f, precomputed_insolation)
        
                # with open(f"output/true_anomaly_{simulation.version}.npy", "ab") as f:
                #     np.save(f, true_anomaly)
        
                # with open(f"output/current_sun_distance_{simulation.version}.npy", "ab") as f:
                #     np.save(f, current_sun_distance)
        
                # with open(f"output/r_rad_{simulation.version}.npy", "ab") as f:
                #     np.save(f, r_rad)
        
                # with open(f"output/r_trans_{simulation.version}.npy", "ab") as f:
                #     np.save(f, r_trans)
        
                # with open(f"output/last_state_{simulation.version}.npy", "ab") as f:
                #     np.save(f, last_state)
                
                
                # print(timesteps_per_orbit_section[0])
                
                # if orbit_section == 5:

                #     raise SystemExit
        
                for t in range(timesteps_per_orbit_section[orbit_section]):
    
                
                
                    # KLJUČNI MOMENAT: 
                    # Pozivamo funkciju i REZULTAT upisujemo nazad u thermal_data.
                    # Tako u sledećoj iteraciji (t+1) funkcija uzima temperaturu od (t).
                    simulation.current_r_au = current_sun_distance[t]  # heliocentric distance [au] for linearized emission
                    thermal_data.layer_temperatures = self.orbit_step(thermal_data, precomputed_insolation[:, t], simulation)
    
                    surface_temperatures = thermal_data.layer_temperatures[:, 0]
                    # Ovde možeš sačuvati površinsku temperaturu za ovaj trenutak ako ti treba za grafikon
                    T_surface_min = np.minimum(T_surface_min, surface_temperatures.min())   # NaN propagates
                    T_surface_max = np.maximum(T_surface_max, surface_temperatures.max())
                    if deep_temperature_correction:
                        layer_temperature_sum += thermal_data.layer_temperatures
                
                    drift[counter] = calculate_yarkovsky(simulation, normals, areas, asteroid_mass, 
                                                   r_rad[t], r_trans[t], true_anomaly[t], 
                                                   current_sun_distance[t], 
                                                   surface_temperatures)
                
                    mean_T[counter] = np.mean(surface_temperatures)
                    mean_insolation[counter] = np.mean(precomputed_insolation[:, t])
                
                    true_anomaly_orbit[counter] = true_anomaly[t]
                    r_sun[counter] = current_sun_distance[t]
                
                    # if np.mod(counter, 1000) == 0:
                    #     print(f'step {counter} out of {simulation.timesteps_per_orbit}, section: {orbit_section}')
    
                
        
                    # angles_rad = np.rad2deg(np.arctan2(r_rad[:,1], r_rad[:,0]))
                    # angles_trans = np.rad2deg(np.arctan2(r_trans[:,1], r_trans[:,0]))
                
                
                    # vertikal_trans = np.rad2deg(np.arcsin(r_trans[:,2]))
                
                    # vertikal_rad = np.rad2deg(np.arcsin(r_rad[:,2]))
                
                    counter += 1
                

                # with open(f"output/precomputed_insolation_{simulation.version}.npy", "ab") as f:
                #     np.save(f, precomputed_insolation)
        
                # with open(f"output/true_anomaly_{simulation.version}.npy", "ab") as f:
                #     np.save(f, true_anomaly)
        
                # with open(f"output/current_sun_distance_{simulation.version}.npy", "ab") as f:
                #     np.save(f, current_sun_distance)
                
                # if orbit_section == 5:
            
                #     raise SystemExit

            # print('poluprecnik', poluprecnik)
            # print('zapremina', volume)
            # print('povrsina', np.sum(areas))
            # print('drift', np.mean(drift))
        
            drift_history.append(np.mean(drift))
            # surface temperature range of this orbit; a negative or non-finite value means a failed solve
            # (0 K is possible in the first orbit: facets without insolation on the first day start at 0 K)
            T_surface_min, T_surface_max = float(T_surface_min), float(T_surface_max)
            temperatures_valid = bool(np.isfinite(T_surface_min) and np.isfinite(T_surface_max) and T_surface_min >= 0)

            if deep_temperature_correction:
                layer_temperature_mean = layer_temperature_sum / counter
                temperature_correction = layer_temperature_mean[:, :1] - layer_temperature_mean
                thermal_data.layer_temperatures += temperature_correction

            drift_limit = max(yarkovsky_tolerance * abs(drift_history[-1]), yarkovsky_abs_tolerance)
            drift_extrapolated = aitken_limit(drift_history)
            if len(drift_history) > 1:
                drift_error = abs(drift_history[-1] - drift_history[-2])
                if drift_extrapolated is not None:
                    drift_error = max(drift_error, abs(drift_history[-1] - drift_extrapolated))
            else:
                drift_error = np.inf

            message = f"Orbit {orbit + 1}: drift = {drift_history[-1]:.6e} m/s"
            if len(drift_history) > 1:
                message += f" | change = {drift_history[-1] - drift_history[-2]:.3e} m/s"
            if drift_extrapolated is not None:
                message += f" | extrapolated = {drift_extrapolated:.6e} m/s"
            if np.isfinite(drift_error):
                message += f" | error = {drift_error:.3e} m/s ({drift_error / abs(drift_history[-1]):.2e} rel.)"
            if deep_temperature_correction:
                message += f" | max deep correction = {np.max(np.abs(temperature_correction)):.3f} K"
            message += f" | T surface {T_surface_min:.1f}..{T_surface_max:.1f} K"
            print(message)
            with open(simulation.progress_file, 'a') as ff:
                ff.write(message + '\n')

            if not (temperatures_valid and np.isfinite(drift_history[-1])):
                print("WARNING: invalid temperatures or drift, stopping (use more implicit_timesteps_per_day)")
                break

            if orbit + 1 >= min_orbits and drift_error <= drift_limit:
                yarkovsky_converged = True
                break

        if not yarkovsky_converged:
            print(f"WARNING: Yarkovsky drift not converged after {max_orbits} orbits")

        if yarkovsky_extrapolate and drift_extrapolated is not None:
            yarkovsky_drift = drift_extrapolated
        else:
            yarkovsky_drift = drift_history[-1]

        with open(simulation.output_file, 'w') as ff:
            ff.write(f"drift (m/s): {yarkovsky_drift}\n")
            ff.write(f"drift last orbit (m/s): {drift_history[-1]}\n")
            ff.write(f"drift extrapolated (m/s): {drift_extrapolated}\n")
            ff.write(f"estimated error (m/s): {drift_error}\n")
            ff.write(f"converged: {yarkovsky_converged}\n")
            ff.write(f"valid: {temperatures_valid and bool(np.isfinite(yarkovsky_drift))}\n")
            ff.write(f"T surface min, max last orbit (K): {T_surface_min} {T_surface_max}\n")
            ff.write(f"backward Euler fallback steps: {getattr(self, 'fallback_steps', 0)}\n")
            ff.write(f"orbits: {len(drift_history)}\n")
            for k, d in enumerate(drift_history):
                ff.write(f"orbit {k + 1}: {d}\n")


        # plt.figure()
        # plt.plot(np.arange(simulation.timesteps_per_orbit)*simulation.delta_t/3600, mean_insolation)
        # plt.title('INSOLATION')
        # plt.grid()
        # plt.show()
        
        # plt.figure()
        # plt.plot(np.arange(simulation.timesteps_per_orbit)*simulation.delta_t/3600, mean_T)
        # plt.title('MEAN t')
        # plt.grid()
        # plt.show()
        
        # plt.figure()
        # plt.plot(np.arange(simulation.timesteps_per_orbit)*simulation.delta_t/3600, true_anomaly_orbit)
        # plt.title('true anomaly')
        # plt.grid()
        # plt.show()
        
        # plt.figure()
        # plt.plot(np.arange(simulation.timesteps_per_orbit)*simulation.delta_t/3600, r_sun)
        # plt.title('r Sun')
        # plt.grid()
        # plt.show()
        
#        plt.figure()
#        plt.plot(np.arange(simulation.timesteps_per_orbit)*simulation.delta_t/3600, angles_rad)
#        plt.title('RAD')
#        plt.show()
#        
#        plt.figure()
#        plt.plot(np.arange(simulation.timesteps_per_orbit)*simulation.delta_t/3600, angles_trans)
#        plt.title('TRANS')
#        plt.show()
#        
#        
#        plt.figure()
#        plt.plot(np.arange(simulation.timesteps_per_orbit)*simulation.delta_t/3600, vertikal_rad)
#        plt.title('vertikal RAD')
#        plt.show()
#        
#        plt.figure()
#        plt.plot(np.arange(simulation.timesteps_per_orbit)*simulation.delta_t/3600, vertikal_trans)
#        plt.title('vertikal TRANS')
#        plt.show()

        
        # plt.figure()
        # plt.plot(np.arange(simulation.timesteps_per_day)*simulation.delta_t/3600, np.rad2deg())
        # plt.title('DRIFT')
        # plt.show()
        
        
        
        
        
        return {
            "final_day_temperatures": current_day_temperature,
            "final_day_temperatures_all_layers": thermal_data.layer_temperatures,
            "final_timestep_temperatures": current_day_temperature[:, -1],
            "days_to_convergence": day,
            "mean_temperature_error": mean_temperature_error,
            "max_temperature_error": max_temperature_error,
            "Yarkovsky drift": yarkovsky_drift,
            "Yarkovsky drift history": drift_history,
            "Yarkovsky converged": yarkovsky_converged
        } 
            
