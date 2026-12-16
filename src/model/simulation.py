# src/model/simulation.py

import numpy as np
from src.utilities.locations import Locations
import astropy.constants as const
from src.utilities.tumbling_final_2 import mean_euler_rates, max_angular_speed


class Simulation:
    def __init__(self, config):
        """
        Initialize the simulation using the provided Config object.
        """
        self.config = config
        self.load_configuration()

    def load_configuration(self):
        """
        Load configuration directly from the Config object.
        """
        
        
        t_scale = 1
        # Assign configuration to attributes, converting lists to numpy arrays as needed
        for key, value in self.config.config_data.items():
            if isinstance(value, list):
                value = np.array(value)
            setattr(self, key, value)
        
        
        
        self.I3 = 1
        
        # 2. IZDVAJANJE PARAMETARA I KONVERZIJA U SI JEDINICE
        self.I = (self.I1, self.I2, self.I3)
        
        

        # Uglovi iz stepeni u radijane

        phi_0 = np.deg2rad(self.phi_0)
        psi_0 = np.deg2rad(self.psi_0)

        # Periodi, energija i epoha

        A = (np.sin(psi_0) ** 2 / self.I1) + (np.cos(psi_0) ** 2 / self.I2)
        sin2_theta0 = (self.E_ratio - 1.0) / (self.I3 * A - 1.0)
        if 1.0 < sin2_theta0 <= 1.0 + 1e-6:   # rounding of psi_0 for a state with theta_0 = 90 deg
            sin2_theta0 = 1.0
        if not 0.0 <= sin2_theta0 <= 1.0:
            # In long axis mode only some psi_0 are reachable: E_ratio <= I3 * A is required
            raise ValueError(f'E_ratio = {self.E_ratio} is not reachable with psi_0 = {self.psi_0} deg '
                             f'(sin^2 theta_0 = {sin2_theta0:.4f}); choose psi_0 with I3*(sin^2 psi_0/I1 + cos^2 psi_0/I2) >= E_ratio')
        theta_0 = np.arcsin(np.sqrt(sin2_theta0))

        # 4. PRORAČUN UGAONIH BRZINA I VEKTORA POČETNOG STANJA y0
        w_phi = (2 * np.pi) / (self.P_phi_h * 3600.0)

        # UNIVERZALNO: Deljenje sa A radi i za I1 != I2 i za I1 == I2
        L_mag = w_phi / A

        w1_0 = (L_mag * np.sin(theta_0) * np.sin(psi_0)) / self.I1
        w2_0 = (L_mag * np.sin(theta_0) * np.cos(psi_0)) / self.I2
        w3_0 = (L_mag * np.cos(theta_0)) / self.I3

        self.y0 = [w1_0, w2_0, w3_0, phi_0, theta_0, psi_0]
        
        # 5. Proračun P_psi_h (egzaktno za fiksiranu rotaciju theta_0 = 0)
        # 5. Proračun P_psi_h i perioda rotacije u sekundama
        if np.isclose(self.E_ratio, 1.0) or theta_0 < 1e-7:
            self.P_psi_h_calculated = self.P_phi_h * A * self.I3
            self.mode = "Fixed-Axis Rotation"
            print(f'Fiksna rotacija sa periodom od {self.P_psi_h_calculated:.4f} h')
            print(f'izracunati period: {self.P_psi_h_calculated}')
        else:
            # L_mag = w_phi / A gives the instantaneous phi-dot at t = 0. For I1 != I2 phi-dot varies,
            # so the angular velocity is rescaled such that the MEAN precession period equals P_phi_h
            # (E_ratio and the initial angles do not change under this scaling).
            mean_phi_dot, mean_psi_dot, T_omega = mean_euler_rates(self.y0, self.I)
            scale = w_phi / mean_phi_dot
            w1_0, w2_0, w3_0 = w1_0 * scale, w2_0 * scale, w3_0 * scale
            self.y0 = [w1_0, w2_0, w3_0, phi_0, theta_0, psi_0]
            self.P_psi_mean_h = 2 * np.pi / abs(mean_psi_dot * scale) / 3600.0
            print(f'Tumbling: theta_0 = {np.rad2deg(theta_0):.3f} deg, mean P_phi = {self.P_phi_h:.4f} h, '
                  f'mean |P_psi| = {self.P_psi_mean_h:.4f} h, omega period = {T_omega / scale / 3600.0:.4f} h')

            # Rotation period that sets the time step and the skin depth: 2*pi / max|omega|. The fastest
            # change of the Sun direction in the body frame is |omega|; omega_3 alone is not usable because
            # in long axis mode it oscillates around zero.
            w_max = max_angular_speed(self.y0[:3], self.I, T_omega / scale)
            self.P_psi_h_calculated = (2 * np.pi / w_max) / 3600.0

            self.mode = "General Tumbling"
            print(f'Tumbling: rotation period for the time step 2pi/max|omega| = {self.P_psi_h_calculated:.4f} h '
                  f'({"SAM" if self.I3 / self.E_ratio > self.I2 else "LAM"}, I_d/I3 = {1.0 / self.E_ratio:.5f})')
            
            
        # ADDED
        self.mean_motion = np.sqrt(const.GM_sun.value / (self.a_au * const.au.value)**3)
        self.orbital_period = 2*np.pi / self.mean_motion
        # -----------------------------------------------------------------
        # Initialization calculations based on the loaded parameters
#        self.solar_distance_m = self.solar_distance_au * 1.496e11  # Convert AU to meters
        if self.P_psi_h_calculated is not None and not np.isnan(self.P_psi_h_calculated):
            self.rotation_period_s = self.P_psi_h_calculated * 3600.0
        else:
            # Fallback ako je w3_0 = 0
            self.rotation_period_s = (2 * np.pi / w_phi)
        
        
        self.angular_velocity = (2 * np.pi) / self.rotation_period_s
        self.thermal_conductivity = (self.thermal_inertia**2 / (self.density * self.specific_heat_capacity))
        self.skin_depth = (self.thermal_conductivity / (self.density * self.specific_heat_capacity * self.angular_velocity)) ** 0.5
        self.layer_thickness = self.n_skin_depths *  self.skin_depth / self.n_layers


        self.thermal_diffusivity = self.thermal_conductivity / (self.density * self.specific_heat_capacity)
        self.setup_layer_grid()
        self.timesteps_per_day = self.calculate_adaptive_timesteps() * t_scale # Adaptive timestep for low thermal inertia stability
        if self.config.temp_solver == 'tempestovsky':
            # The half-layer surface node is stable only for kappa*dt/dz^2 <= ~0.25
            self.timesteps_per_day *= 2
        if self.config.temp_solver == 'tempestovsky_implicit':
            # Implicit solver is unconditionally stable, so the timestep is set by the required time resolution
            self.timesteps_per_day = int(getattr(self, 'implicit_timesteps_per_day', 200))
        self.delta_t = self.rotation_period_s / self.timesteps_per_day
 
        
        self.timesteps_per_orbit = int(np.ceil(self.orbital_period / self.delta_t))
        
        
        
        

        
#        self.timesteps_per_orbit = int(np.ceil(self.orbital_period / self.delta_t))
        
        # Compute unit vector from RA and Dec
        ra_radians = np.radians(self.lambda_L)
        dec_radians = np.radians(self.beta_L)
        
        self.rotation_axis = np.array([np.cos(ra_radians) * np.cos(dec_radians), 
                                       np.sin(ra_radians) * np.cos(dec_radians), 
                                       np.sin(dec_radians)])
    
        self.orbital_period = 2*np.pi / np.sqrt(const.GM_sun.value /(self.a_au * const.au.value)**3)
        self.timesteps_per_year = int(np.ceil(self.orbital_period / self.delta_t))
        
        
        
        
        
        
        
        
        

    def calculate_adaptive_timesteps(self):
        """
        Calculate timesteps with stability constraints for low thermal inertia.
        np.sqrt(const.GM_sun.value /(simulation.a_au * const.au.value)**3)
        This method adds an adaptive constraint that limits const1 to reasonable
        values, ensuring stability for low thermal inertia materials.
        """
        # Original CFL calculation
        cfl_denominator = self.layer_thickness**2 / (2 * self.thermal_diffusivity)
        timesteps_cfl = int(round(self.rotation_period_s / cfl_denominator))
        delta_t_cfl = self.rotation_period_s / timesteps_cfl
        
        # Calculate insolation coefficient with CFL timestep
        const1_cfl = delta_t_cfl / (self.layer_thickness * self.density * self.specific_heat_capacity)
        
        # Adaptive constraint: limit const1 for stability
        max_const1 = 0.1  # Maximum allowed insolation coefficient
        
        if const1_cfl > max_const1:
            # Calculate timestep that keeps const1 reasonable
            required_delta_t = max_const1 * self.layer_thickness * self.density * self.specific_heat_capacity
            adaptive_timesteps = int(np.ceil(self.rotation_period_s / required_delta_t))
            
            # Apply additional safety factor for very low thermal inertia
            if self.thermal_inertia < 100:
                safety_factor = 0.5
                adaptive_timesteps = int(adaptive_timesteps / safety_factor)
            
            return adaptive_timesteps
        else:
            return timesteps_cfl
        
        
    def setup_layer_grid(self):
        """
        Depth grid of the heat conduction: self.layer_spacings, the distances between consecutive nodes
        (n_layers - 1 values; the surface node holds half of the first one). self.layer_thickness is set to
        the first spacing, which is what the surface energy balance uses.

        layer_grid: "uniform" (default): n_layers nodes, spacing n_skin_depths * skin_depth / n_layers.
        layer_grid: "geometric" (implicit solver only): the spacings grow with depth by a constant factor,
            h_k = h_1 * r**k, so the thin diurnal and the thick seasonal temperature wave are both resolved
            with few layers. n_layers follows from the depth (the config value is not used):
              first_layer_thickness:  h_1 in diurnal skin depths (default 0.1)
              layer_growth_ratio:     r (default 1.05; 1 gives a uniform grid)
              n_seasonal_skin_depths: depth of the domain in seasonal skin depths sqrt(kappa/n), n the mean
                                      motion; if absent, n_skin_depths (diurnal skin depths) is used
            The deepest node is at the first depth h_1 * (r**N - 1) / (r - 1) not shallower than requested.
        """
        grid = str(getattr(self, 'layer_grid', 'uniform'))
        if grid == 'uniform':
            self.layer_spacings = np.full(self.n_layers - 1, self.layer_thickness)
        elif grid == 'geometric':
            if self.config.temp_solver != 'tempestovsky_implicit':
                raise ValueError('layer_grid: geometric needs temp_solver: tempestovsky_implicit')
            h1 = float(getattr(self, 'first_layer_thickness', 0.1)) * self.skin_depth
            r = float(getattr(self, 'layer_growth_ratio', 1.05))
            if r < 1.0:
                raise ValueError(f'layer_growth_ratio must be >= 1, got {r}')
            if getattr(self, 'n_seasonal_skin_depths', None) is not None:
                self.seasonal_skin_depth = np.sqrt(self.thermal_diffusivity / self.mean_motion)
                depth = float(self.n_seasonal_skin_depths) * self.seasonal_skin_depth
            else:
                depth = float(self.n_skin_depths) * self.skin_depth
            # number of spacings; the small tolerance keeps an exactly matching depth from adding a layer
            x = depth / h1 if r == 1.0 else np.log1p((r - 1.0) * depth / h1) / np.log(r)
            n_spacings = max(int(np.ceil(x - 1e-6)), 2)
            self.layer_spacings = h1 * r ** np.arange(n_spacings)
            self.n_layers = n_spacings + 1
            self.layer_thickness = h1
        else:
            raise ValueError(f'unknown layer_grid "{grid}" (uniform or geometric)')
        self.layer_depths = np.concatenate(([0.0], np.cumsum(self.layer_spacings)))
        if grid == 'geometric':
            print(f'Geometric layer grid: {self.n_layers} nodes, first spacing {self.layer_spacings[0]:.4g} m '
                  f'({self.layer_spacings[0] / self.skin_depth:.3g} diurnal skin depths), last spacing '
                  f'{self.layer_spacings[-1]:.4g} m, depth {self.layer_depths[-1]:.4g} m '
                  f'({self.layer_depths[-1] / self.skin_depth:.4g} diurnal skin depths)')


class ThermalData:
    def __init__(self, n_facets, timesteps_per_day, n_layers, max_days, calculate_energy_terms):
        # Surface temperatures for one day only
        self.temperatures = np.zeros((n_facets, timesteps_per_day), dtype=np.float64)
        # Two columns for current and previous timestep subsurface temperatures
        self.layer_temperatures = np.zeros((n_facets, 2, n_layers), dtype=np.float64)
        self.insolation = np.zeros((n_facets, timesteps_per_day), dtype=np.float64)
        self.visible_facets = [np.array([], dtype=np.int64) for _ in range(n_facets)]
        self.secondary_radiation_view_factors = [np.array([], dtype=np.float64) for _ in range(n_facets)]
        self.thermal_view_factors = [np.array([], dtype=np.float64) for _ in range(n_facets)]

        if calculate_energy_terms:
            # Energy terms for one day only
            self.insolation_energy = np.zeros((n_facets, timesteps_per_day))
            self.re_emitted_energy = np.zeros((n_facets, timesteps_per_day))
            self.surface_energy_change = np.zeros((n_facets, timesteps_per_day))
            self.conducted_energy = np.zeros((n_facets, timesteps_per_day))
            self.unphysical_energy_loss = np.zeros((n_facets, timesteps_per_day))

    def set_visible_facets(self, visible_facets):
        self.visible_facets = [np.array(facets, dtype=np.int64) for facets in visible_facets]

    def set_secondary_radiation_view_factors(self, view_factors):
        self.secondary_radiation_view_factors = [np.array(view_factor, dtype=np.float64) for view_factor in view_factors]
        
    def set_thermal_view_factors(self, view_factors):
        """Set thermal view factors for all facets."""
        self.thermal_view_factors = [np.array(view_factor, dtype=np.float64) for view_factor in view_factors]
        
             
class ThermalData_propagation:
    def __init__(self, n_facets, n_layers, calculate_energy_terms):
        # Surface temperatures for one day only
        self.temperatures = np.zeros((n_facets, 1), dtype=np.float64)
        # Two columns for current and previous timestep subsurface temperatures
        self.layer_temperatures = np.zeros((n_facets, 2, n_layers), dtype=np.float64)
        self.insolation = np.zeros((n_facets, 1), dtype=np.float64)
        self.visible_facets = [np.array([], dtype=np.int64) for _ in range(n_facets)]
        self.secondary_radiation_view_factors = [np.array([], dtype=np.float64) for _ in range(n_facets)]
        self.thermal_view_factors = [np.array([], dtype=np.float64) for _ in range(n_facets)]

        if calculate_energy_terms:
            # Energy terms for one day only
            self.insolation_energy = np.zeros((n_facets, 1))
            self.re_emitted_energy = np.zeros((n_facets, 1))
            self.surface_energy_change = np.zeros((n_facets, 1))
            self.conducted_energy = np.zeros((n_facets, 1))
            self.unphysical_energy_loss = np.zeros((n_facets, 1))

    def set_visible_facets(self, visible_facets):
        self.visible_facets = [np.array(facets, dtype=np.int64) for facets in visible_facets]

    def set_secondary_radiation_view_factors(self, view_factors):
        self.secondary_radiation_view_factors = [np.array(view_factor, dtype=np.float64) for view_factor in view_factors]
        
    def set_thermal_view_factors(self, view_factors):
        """Set thermal view factors for all facets."""
        self.thermal_view_factors = [np.array(view_factor, dtype=np.float64) for view_factor in view_factors]