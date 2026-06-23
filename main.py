import sys
import os
import warnings

warnings.filterwarnings('ignore')

os.environ['QT_API'] = 'pyqt5'

try:
    from PyQt5.QtWidgets import *
    from PyQt5.QtCore import *
    from PyQt5.QtGui import *
    from PyQt5 import QtCore
except ImportError:
    print("PyQt5 не установлен. Выполните: pip install PyQt5")
    sys.exit(1)

import numpy as np
from scipy.integrate import odeint
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter
from scipy.interpolate import griddata, interp1d

import matplotlib

matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

try:
    import pyqtgraph.opengl as gl
except ImportError:
    print("pyqtgraph не установлен. Выполните: pip install pyqtgraph")
    sys.exit(1)

import json
from datetime import datetime
from enum import Enum
from dataclasses import dataclass
from typing import Dict, List, Optional
import pickle


class WeatherType(Enum):
    CLEAR = "Ясная погода"
    CLOUDY = "Облачность"
    RAIN = "Дождь"
    HEAVY_RAIN = "Ливень"
    FOG = "Туман"
    SNOW = "Снег"
    SANDSTORM = "Песчаная буря"


class AntennaType(Enum):
    PARABOLIC = "Параболическая антенна"
    PHASED_ARRAY = "Фазированная антенная решетка"
    HORN = "Рупорная антенна"
    HELICAL = "Спиральная антенна"
    SLOTTED_WAVEGUIDE = "Щелевая волноводная решетка"


class TargetType(Enum):
    DRONE = "Беспилотник"
    MISSILE = "Крылатая ракета"
    AIRCRAFT = "Самолет"
    HELICOPTER = "Вертолет"
    SATELLITE = "Спутник"
    CUSTOM = "Пользовательская цель"


class MaterialType(Enum):
    ALUMINUM = "Алюминий"
    TITANIUM = "Титан"
    COMPOSITE = "Композит"
    STEEL = "Сталь"
    COPPER = "Медь"
    CARBON_FIBER = "Углеволокно"


@dataclass
class TargetMaterial:
    name: str
    density: float
    heat_capacity: float
    conductivity: float
    melting_point: float
    absorptivity: float
    reflectivity: float
    electrical_resistivity: float


MATERIALS_DB = {
    MaterialType.ALUMINUM: TargetMaterial("Алюминий", 2700, 900, 237, 933, 0.15, 0.85, 2.82e-8),
    MaterialType.TITANIUM: TargetMaterial("Титан", 4500, 520, 21.9, 1941, 0.45, 0.55, 4.2e-7),
    MaterialType.COMPOSITE: TargetMaterial("Композит", 1800, 1200, 0.5, 500, 0.8, 0.2, 1e10),
    MaterialType.STEEL: TargetMaterial("Сталь", 7800, 460, 50, 1643, 0.35, 0.65, 1.6e-7),
    MaterialType.COPPER: TargetMaterial("Медь", 8960, 385, 401, 1358, 0.1, 0.9, 1.68e-8),
    MaterialType.CARBON_FIBER: TargetMaterial("Углеволокно", 1600, 800, 100, 600, 0.75, 0.25, 1e-5)
}


@dataclass
class SimulationParameters:
    frequency: float = 10.0
    power: float = 100.0
    distance: float = 5.0
    antenna_type: AntennaType = AntennaType.PARABOLIC
    weather: WeatherType = WeatherType.CLEAR
    target_type: TargetType = TargetType.DRONE
    target_material: MaterialType = MaterialType.ALUMINUM
    target_size: float = 1.0
    target_speed: float = 0.0
    pulse_duration: float = 60.0
    pulse_repetition: float = 100.0
    beam_width: float = 2.0
    polarization_angle: float = 0.0
    tracking_accuracy: float = 0.95
    atmospheric_pressure: float = 101325.0
    humidity: float = 60.0
    ambient_temperature: float = 20.0
    noise_level: float = 0.01
    num_emitters: int = 1
    phase_coherence: float = 1.0
    emitter_spacing: float = 0.5


@dataclass
class SimulationResults:
    time_points: np.ndarray = None
    temperature: np.ndarray = None
    power_density: float = 0.0
    temperature_map: np.ndarray = None
    failure_probability: float = 0.0
    effective_range: float = 0.0
    penetration_depth: float = 0.0
    reflection_coefficient: float = 0.0
    absorbed_energy: float = 0.0
    thermal_stress: np.ndarray = None
    signal_to_noise: float = 0.0
    beam_profile_3d: np.ndarray = None
    coherence_gain: float = 1.0
    total_effective_power: float = 0.0
    beam_focusing_factor: float = 1.0


class AdvancedPhysicsEngine:
    SPEED_OF_LIGHT = 299792458
    BOLTZMANN_CONSTANT = 1.380649e-23
    STEFAN_BOLTZMANN = 5.670367e-8
    VACUUM_PERMITTIVITY = 8.854187817e-12
    VACUUM_PERMEABILITY = 1.25663706212e-6

    WEATHER_ATTENUATION = {
        WeatherType.CLEAR: {'oxygen': 0.006, 'water_vapor': 0.001, 'aerosols': 0.001},
        WeatherType.CLOUDY: {'oxygen': 0.006, 'water_vapor': 0.008, 'aerosols': 0.003},
        WeatherType.RAIN: {'oxygen': 0.006, 'water_vapor': 0.015, 'aerosols': 0.02, 'rain_rate': 12.5},
        WeatherType.HEAVY_RAIN: {'oxygen': 0.006, 'water_vapor': 0.025, 'aerosols': 0.04, 'rain_rate': 50},
        WeatherType.FOG: {'oxygen': 0.006, 'water_vapor': 0.02, 'aerosols': 0.08, 'visibility': 200},
        WeatherType.SNOW: {'oxygen': 0.006, 'water_vapor': 0.01, 'aerosols': 0.03, 'snow_rate': 5},
        WeatherType.SANDSTORM: {'oxygen': 0.006, 'water_vapor': 0.003, 'aerosols': 0.5, 'visibility': 100}
    }

    def __init__(self):
        self.params = SimulationParameters()
        self.results = SimulationResults()

    def set_parameters(self, params: SimulationParameters):
        self.params = params

    def calculate_skin_depth(self, material: MaterialType, frequency: float) -> float:
        mat = MATERIALS_DB[material]
        omega = 2 * np.pi * frequency * 1e9
        mu = self.VACUUM_PERMEABILITY
        skin_depth = np.sqrt(2 * mat.electrical_resistivity / (omega * mu))
        return skin_depth

    def calculate_reflection_coefficient(self, material: MaterialType, frequency: float,
                                         polarization_angle: float) -> float:
        mat = MATERIALS_DB[material]
        omega = 2 * np.pi * frequency * 1e9
        epsilon_imag = mat.electrical_resistivity / (omega * self.VACUUM_PERMITTIVITY)
        n_complex = np.sqrt(complex(1.0, epsilon_imag))

        theta = np.radians(polarization_angle)
        Z0 = 377.0
        Z_material = Z0 / abs(n_complex)

        gamma = (Z_material * np.cos(theta) - Z0) / (Z_material * np.cos(theta) + Z0)
        return abs(gamma) ** 2

    def calculate_atmospheric_attenuation(self, distance: float, weather: WeatherType,
                                          frequency: float, humidity: float,
                                          pressure: float, temperature: float) -> float:
        weather_params = self.WEATHER_ATTENUATION[weather]

        T = temperature + 273.15
        e = humidity / 100 * 6.112 * np.exp(17.67 * temperature / (temperature + 243.5))

        gamma_oxygen = weather_params['oxygen'] * (pressure / 101325) * (300 / T) ** 0.85
        gamma_water = weather_params['water_vapor'] * (e / 1013) * (300 / T) ** 1.5 * (frequency / 10) ** 2

        gamma_rain = 0
        if 'rain_rate' in weather_params:
            R = weather_params['rain_rate']
            gamma_rain = 0.01 * R ** 0.7 * (frequency / 10) ** 0.3

        gamma_vis = weather_params['aerosols'] * (frequency / 10) ** 0.2
        if 'visibility' in weather_params:
            V = weather_params['visibility']
            gamma_vis = 0.1 * (1000 / V) ** 1.3 * (frequency / 10) ** 0.5

        total_gamma = gamma_oxygen + gamma_water + gamma_rain + gamma_vis
        tau = np.exp(-total_gamma * distance * 1000)
        return max(tau, 1e-10)

    def calculate_emitter_array_gain(self) -> dict :
        num_emitters = self.params.num_emitters
        phase_coherence = self.params.phase_coherence
        spacing = self.params.emitter_spacing

        wavelength = self.SPEED_OF_LIGHT / (self.params.frequency * 1e9)

        if num_emitters <= 1:
            return {
                'coherence_gain': 1.0,
                'beam_focusing_factor': 1.0,
                'total_gain_dbi': 0,
                'array_efficiency': 1.0,
                'sidelobe_level': 0
            }
        
        theoretical_max_gain = num_emitters ** 2
        coherence_penalty = phase_coherence ** 2

        array_efficiency = coherence_penalty * (1 - 0.1 * (1 - phase_coherence) * np.log(num_emitters + 1))

        if self.params.antenna_type == AntennaType.PHASED_ARRAY:
            beam_focusing = min(1.0, phase_coherence * (1 + 0.5 * np.log10(num_emitters)))
        else:
            beam_focusing = min(1.0, phase_coherence * (0.7 + 0.3 * np.log10(num_emitters + 1)))

        coherence_gain = theoretical_max_gain * array_efficiency

        if phase_coherence > 0.9:
            sidelobe_level = -13 - 10 * np.log10(num_emitters)  # дБ
        else:
            sidelobe_level = -10 - 5 * (1 - phase_coherence) * 10
        
        return {
            'coherence_gain': coherence_gain,
            'beam_focusing_factor': beam_focusing,
            'total_gain_dbi': 10 * np.log10(coherence_gain + 1),
            'array_efficiency': array_efficiency,
            'sidelobe_level': sidelobe_level
        }

    def calculate_antenna_gain(self) -> dict:
        wavelength = self.SPEED_OF_LIGHT / (self.params.frequency * 1e9)
        D = self.params.beam_width

        if self.params.antenna_type == AntennaType.PARABOLIC:
            aperture_area = np.pi * (D / 2) ** 2
            efficiency = 0.6
            gain = efficiency * (4 * np.pi * aperture_area) / (wavelength ** 2)
            beamwidth_3db = 70 * wavelength / D

        elif self.params.antenna_type == AntennaType.PHASED_ARRAY:
            num_elements = 64
            element_spacing = wavelength / 2
            efficiency = 0.8
            aperture_area = num_elements * element_spacing ** 2
            gain = efficiency * (4 * np.pi * aperture_area) / (wavelength ** 2)
            beamwidth_3db = 50 * wavelength / (np.sqrt(num_elements) * element_spacing)

        elif self.params.antenna_type == AntennaType.HORN:
            aperture_area = 0.5 * wavelength ** 2
            efficiency = 0.51
            gain = efficiency * (4 * np.pi * aperture_area) / (wavelength ** 2)
            beamwidth_3db = 45

        elif self.params.antenna_type == AntennaType.HELICAL:
            turns = 10
            circumference = wavelength
            spacing = wavelength / 4
            gain = 15 * (circumference / wavelength) ** 2 * turns * spacing / wavelength
            beamwidth_3db = 52 / np.sqrt(gain)

        else:
            num_slots = 20
            slot_spacing = wavelength / 2
            aperture_area = num_slots * slot_spacing * wavelength / 4
            efficiency = 0.55
            gain = efficiency * (4 * np.pi * aperture_area) / (wavelength ** 2)
            beamwidth_3db = 50 * wavelength / aperture_area

        emitter_gain = self.calculate_emitter_array_gain()

        total_gain = gain * emitter_gain['coherence_gain']

        if self.params.num_emitters > 1 and emitter_gain['beam_focusing_factor'] > 0.5:
            beam_narrowing = 1 / np.sqrt(emitter_gain['beam_focusing_factor'] + 0.5)
            beamwidth_3db = max(beamwidth_3db * beam_narrowing, 0.5)

        return {
            'gain_linear': gain,
            'gain_dbi': 10 * np.log10(gain),
            'beamwidth': beamwidth_3db,
            'wavelength': wavelength,
            'coherence_gain': emitter_gain['coherence_gain'],
            'array_efficiency': emitter_gain['array_efficiency'],
            'sidelobe_level': emitter_gain['sidelobe_level']
        }

    def calculate_power_density(self, distance: float, weather: WeatherType) -> dict:
        antenna_params = self.calculate_antenna_gain()

        atmospheric_transmission = self.calculate_atmospheric_attenuation(
            distance, weather, self.params.frequency, self.params.humidity,
            self.params.atmospheric_pressure, self.params.ambient_temperature
        )

        wavelength = antenna_params['wavelength']
        rayleigh_range = np.pi * (self.params.beam_width / 2) ** 2 / wavelength
        if self.params.num_emitters > 1:
            focusing_boost = antenna_params.get('coherence_gain', 1.0) ** 0.5
            constructive_interference = self.params.phase_coherence ** 2 * self.params.num_emitters
        else:
            focusing_boost = 1.0
            constructive_interference = 1.0
        
        beam_area = np.pi * (distance * 1000 * np.tan(np.radians(antenna_params['beamwidth']) / 2)) ** 2

        if distance * 1000 < rayleigh_range:
            beam_area *= (1 + (distance * 1000 / rayleigh_range) ** 2)

        power_density_ideal = self.params.power * 1e6 * antenna_params['gain_linear'] / beam_area
        
        power_density_ideal *= focusing_boost
        
        power_density_ideal *= constructive_interference
        
        power_density_real = power_density_ideal * atmospheric_transmission

        tracking_efficiency = self.params.tracking_accuracy ** 2
        power_density_real *= tracking_efficiency

        return {
            'power_density': max(power_density_real, 0),
            'atmospheric_transmission': atmospheric_transmission,
            'beam_area': beam_area,
            'rayleigh_range': rayleigh_range,
            'coherence_gain': antenna_params.get('coherence_gain', 1.0),
            'array_efficiency': antenna_params.get('array_efficiency', 1.0)
        }

    def calculate_temperature_dynamics(self, power_density: float, material: MaterialType,
                                       target_size: float, time: float) -> float:
        mat = MATERIALS_DB[material]

        target_mass = target_size ** 3 * mat.density
        target_heat_capacity = target_mass * mat.heat_capacity

        absorption_coefficient = 1 - self.calculate_reflection_coefficient(
            material, self.params.frequency, self.params.polarization_angle
        )

        absorbed_power = power_density * target_size ** 2 * absorption_coefficient

        T_ambient = self.params.ambient_temperature + 273.15

        def temp_ode(T, t):
            radiation_loss = self.STEFAN_BOLTZMANN * 0.9 * (T ** 4 - T_ambient ** 4) * target_size ** 2
            convection_loss = 25 * (T - T_ambient) * target_size ** 2
            conduction_loss = mat.conductivity * (T - T_ambient) * target_size

            dTdt = (absorbed_power - radiation_loss - convection_loss - conduction_loss) / target_heat_capacity
            return dTdt

        t_span = np.linspace(0, time, 100)
        T0 = T_ambient
        solution = odeint(temp_ode, T0, t_span)

        return solution[-1][0]

    def calculate_thermal_distribution(self, power_density: float) -> np.ndarray:
        grid_size = 60
        x = np.linspace(-self.params.target_size, self.params.target_size, grid_size)
        y = np.linspace(-self.params.target_size, self.params.target_size, grid_size)
        X, Y = np.meshgrid(x, y)

        sigma = self.params.target_size / 3
        
        # Учет интерференционной картины от нескольких излучателей
        if self.params.num_emitters > 1 and self.params.phase_coherence > 0.5:
            # Создание интерференционной картины
            k = 2 * np.pi / (self.SPEED_OF_LIGHT / (self.params.frequency * 1e9))
            interference_pattern = np.ones_like(X)
            
            spacing = self.params.emitter_spacing
            num_x = int(np.sqrt(self.params.num_emitters))
            num_y = int(np.ceil(self.params.num_emitters / num_x))
            
            for i in range(num_x):
                for j in range(num_y):
                    if i * num_y + j >= self.params.num_emitters:
                        break
                    x_offset = (i - (num_x - 1) / 2) * spacing
                    y_offset = (j - (num_y - 1) / 2) * spacing
                    
                    # Фазовая задержка с учетом синфазности
                    phase = self.params.phase_coherence * k * (X * x_offset + Y * y_offset) / self.params.distance
                    interference_pattern += np.cos(phase) * self.params.phase_coherence
            
            interference_pattern /= self.params.num_emitters
            gaussian_beam = np.exp(-(X ** 2 + Y ** 2) / (2 * sigma ** 2)) * interference_pattern
        else:
            gaussian_beam = np.exp(-(X ** 2 + Y ** 2) / (2 * sigma ** 2))

        material = MATERIALS_DB[self.params.target_material]
        absorption = 1 - self.calculate_reflection_coefficient(
            self.params.target_material, self.params.frequency, self.params.polarization_angle
        )

        base_temperature = self.params.ambient_temperature + 273.15
        temperature_rise = power_density * absorption * gaussian_beam * 10 / (material.density * material.heat_capacity)

        temperature_map = base_temperature + gaussian_filter(temperature_rise, sigma=2)
        return temperature_map

    def calculate_thermal_stress(self, temperature_map: np.ndarray) -> np.ndarray:
        temp_gradient_x = np.gradient(temperature_map, axis=0)
        temp_gradient_y = np.gradient(temperature_map, axis=1)

        alpha = 2.3e-5
        young_modulus = 70e9

        stress_x = young_modulus * alpha * temp_gradient_x
        stress_y = young_modulus * alpha * temp_gradient_y

        von_mises_stress = np.sqrt(stress_x ** 2 + stress_y ** 2 - stress_x * stress_y)
        return von_mises_stress / 1e6

    def calculate_failure_probability(self, max_temperature: float,
                                      thermal_stress: np.ndarray) -> dict:
        material = MATERIALS_DB[self.params.target_material]

        thermal_failure = max(0, (max_temperature - material.melting_point * 0.7) /
                              (material.melting_point * 0.3))

        max_stress = np.max(thermal_stress)
        critical_stress = 200
        mechanical_failure = max(0, max_stress / critical_stress)

        total_failure = 1 - np.exp(-(thermal_failure + mechanical_failure))

        electronics_failure = 1 - np.exp(-(max_temperature - 350) / 50) if max_temperature > 350 else 0

        return {
            'total_probability': min(total_failure, 0.99),
            'thermal_failure': thermal_failure,
            'mechanical_failure': mechanical_failure,
            'electronics_failure': electronics_failure
        }

    def run_full_simulation(self) -> SimulationResults:
        time_array = np.linspace(0, self.params.pulse_duration, 500)
        temperature_array = np.zeros_like(time_array)

        power_density_result = self.calculate_power_density(
            self.params.distance, self.params.weather
        )
        effective_power_density = power_density_result['power_density']

        for i, t in enumerate(time_array):
            if t > 0:
                target_movement = self.params.target_speed * t
                current_distance = self.params.distance + target_movement / 1000

                pd_result = self.calculate_power_density(current_distance, self.params.weather)
                current_power = pd_result['power_density']
            else:
                current_power = effective_power_density

            modulated_power = current_power * (1 + 0.3 * np.sin(2 * np.pi * self.params.pulse_repetition * t))

            temperature_array[i] = self.calculate_temperature_dynamics(
                modulated_power, self.params.target_material, self.params.target_size, t
            )

        temperature_map = self.calculate_thermal_distribution(effective_power_density)
        thermal_stress = self.calculate_thermal_stress(temperature_map)

        failure_result = self.calculate_failure_probability(
            np.max(temperature_array), thermal_stress
        )

        test_distances = np.linspace(0.1, self.params.distance * 2, 100)
        effective_range = 0
        for dist in test_distances:
            pd_test = self.calculate_power_density(dist, self.params.weather)
            if pd_test['power_density'] > 1000:
                effective_range = dist

        skin_depth = self.calculate_skin_depth(self.params.target_material, self.params.frequency)
        reflection = self.calculate_reflection_coefficient(
            self.params.target_material, self.params.frequency, self.params.polarization_angle
        )

        self.results = SimulationResults(
            time_points=time_array,
            temperature=temperature_array,
            power_density=effective_power_density,
            temperature_map=temperature_map,
            failure_probability=failure_result['total_probability'],
            effective_range=effective_range,
            penetration_depth=skin_depth,
            reflection_coefficient=reflection,
            absorbed_energy=np.trapz(temperature_array, time_array),
            thermal_stress=thermal_stress,
            signal_to_noise=10 * np.log10(effective_power_density / (self.params.noise_level * 1e-3))
        )

        return self.results


class EnhancedDataManager:

    def __init__(self):
        self.scenarios_dir = "scenarios"
        self.results_dir = "results"
        self.libraries_dir = "libraries"
        self.reports_dir = "reports"
        self._ensure_directories()

    def _ensure_directories(self):
        for directory in [self.scenarios_dir, self.results_dir,
                          self.libraries_dir, self.reports_dir]:
            if not os.path.exists(directory):
                os.makedirs(directory)

    def save_scenario(self, params: SimulationParameters, filename: str):
        data = {
            "frequency": params.frequency,
            "power": params.power,
            "distance": params.distance,
            "antenna_type": params.antenna_type.value,
            "weather": params.weather.value,
            "target_type": params.target_type.value,
            "target_material": params.target_material.value,
            "target_size": params.target_size,
            "target_speed": params.target_speed,
            "pulse_duration": params.pulse_duration,
            "pulse_repetition": params.pulse_repetition,
            "beam_width": params.beam_width,
            "polarization_angle": params.polarization_angle,
            "tracking_accuracy": params.tracking_accuracy,
            "atmospheric_pressure": params.atmospheric_pressure,
            "humidity": params.humidity,
            "ambient_temperature": params.ambient_temperature,
            "noise_level": params.noise_level,
            "timestamp": datetime.now().isoformat()
        }

        filepath = os.path.join(self.scenarios_dir, f"{filename}.json")
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

    def load_scenario(self, filename: str) -> SimulationParameters:
        filepath = os.path.join(self.scenarios_dir, f"{filename}.json")
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        params = SimulationParameters()
        params.frequency = data["frequency"]
        params.power = data["power"]
        params.distance = data["distance"]
        params.antenna_type = AntennaType(data["antenna_type"])
        params.weather = WeatherType(data["weather"])
        params.target_type = TargetType(data["target_type"])
        params.target_material = MaterialType(data["target_material"])
        params.target_size = data["target_size"]
        params.target_speed = data.get("target_speed", 0)
        params.pulse_duration = data["pulse_duration"]
        params.pulse_repetition = data["pulse_repetition"]
        params.beam_width = data["beam_width"]
        params.polarization_angle = data.get("polarization_angle", 0)
        params.tracking_accuracy = data.get("tracking_accuracy", 0.95)
        params.atmospheric_pressure = data.get("atmospheric_pressure", 101325)
        params.humidity = data.get("humidity", 60)
        params.ambient_temperature = data.get("ambient_temperature", 20)
        params.noise_level = data.get("noise_level", 0.01)
        params.num_emitters = data.get("num_emitters", 1)
        params.phase_coherence = data.get("phase_coherence", 1.0)
        params.emitter_spacing = data.get("emitter_spacing", 0.5)

        return params

    def save_results(self, results: SimulationResults, params: SimulationParameters, filename: str):
        data = {
            "parameters": {
                "frequency": params.frequency,
                "power": params.power,
                "distance": params.distance,
                "antenna_type": params.antenna_type.value,
                "weather": params.weather.value,
                "target_material": params.target_material.value
            },
            "results": {
                "time_points": results.time_points.tolist(),
                "temperature": results.temperature.tolist(),
                "power_density": float(results.power_density),
                "failure_probability": results.failure_probability,
                "effective_range": results.effective_range,
                "penetration_depth": results.penetration_depth,
                "reflection_coefficient": results.reflection_coefficient,
                "absorbed_energy": results.absorbed_energy,
                "signal_to_noise": results.signal_to_noise,
                "temperature_map": results.temperature_map.tolist(),
                "thermal_stress": results.thermal_stress.tolist() if results.thermal_stress is not None else None
            },
            "timestamp": datetime.now().isoformat()
        }

        filepath = os.path.join(self.results_dir, f"{filename}.json")
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

    def export_report(self, results: SimulationResults, params: SimulationParameters,
                      filename: str):
        filepath = os.path.join(self.reports_dir, f"{filename}.txt")

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("ОТЧЕТ О РЕЗУЛЬТАТАХ СИМУЛЯЦИИ СВЧ-ОРУЖИЯ\n")
            f.write("=" * 80 + "\n\n")

            f.write(f"Дата и время: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write("ПАРАМЕТРЫ СИМУЛЯЦИИ:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Частота излучения: {params.frequency:.2f} ГГц\n")
            f.write(f"Мощность излучения: {params.power:.2f} МВт\n")
            f.write(f"Дальность до цели: {params.distance:.2f} км\n")
            f.write(f"Тип антенны: {params.antenna_type.value}\n")
            f.write(f"Погодные условия: {params.weather.value}\n")
            f.write(f"Материал цели: {params.target_material.value}\n")
            f.write(f"Размер цели: {params.target_size:.2f} м\n")
            f.write(f"Длительность импульса: {params.pulse_duration:.2f} с\n\n")

            f.write("РЕЗУЛЬТАТЫ:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Максимальная температура: {np.max(results.temperature) - 273.15:.2f} °C\n")
            f.write(f"Плотность мощности: {results.power_density / 1e6:.2f} МВт/м²\n")
            f.write(f"Вероятность отказа: {results.failure_probability * 100:.1f}%\n")
            f.write(f"Эффективная дальность: {results.effective_range:.2f} км\n")
            f.write(f"Глубина проникновения: {results.penetration_depth * 1000:.2f} мм\n")
            f.write(f"Коэффициент отражения: {results.reflection_coefficient:.3f}\n")
            f.write(f"Поглощенная энергия: {results.absorbed_energy / 1e6:.2f} МДж\n")
            f.write(f"Отношение сигнал/шум: {results.signal_to_noise:.2f} дБ\n")

    def get_scenarios_list(self) -> list:
        if not os.path.exists(self.scenarios_dir):
            return []
        scenarios = []
        for file in os.listdir(self.scenarios_dir):
            if file.endswith('.json'):
                scenarios.append(file.replace('.json', ''))
        return scenarios


class ThermalMapWidget(FigureCanvas):

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)
        self.setMinimumSize(600, 500)

    def update_thermal_map(self, temperature_map: np.ndarray, target_size: float,
                           stress_map: np.ndarray = None):
        self.ax.clear()

        x = np.linspace(-target_size, target_size, temperature_map.shape[0])
        y = np.linspace(-target_size, target_size, temperature_map.shape[1])
        X, Y = np.meshgrid(x, y)

        temp_celsius = temperature_map - 273.15

        contourf = self.ax.contourf(X, Y, temp_celsius, levels=25,
                                    cmap='plasma', alpha=0.8)

        if stress_map is not None:
            stress_levels = np.linspace(stress_map.min(), stress_map.max(), 5)
            self.ax.contour(X, Y, stress_map, levels=stress_levels,
                            colors='white', linewidths=0.5, alpha=0.5)

        cbar = self.fig.colorbar(contourf, ax=self.ax, label='Температура (°C)')

        self.ax.set_xlabel('X координата (м)', fontsize=11)
        self.ax.set_ylabel('Y координата (м)', fontsize=11)
        self.ax.set_title('Температурная карта поверхности цели', fontsize=13, fontweight='bold')
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.2, linestyle='--')

        max_temp_pos = np.unravel_index(temp_celsius.argmax(), temp_celsius.shape)
        max_temp_x = x[max_temp_pos[1]]
        max_temp_y = y[max_temp_pos[0]]
        self.ax.plot(max_temp_x, max_temp_y, 'w*', markersize=15,
                     label=f'Макс. температура: {temp_celsius.max():.1f}°C')
        self.ax.legend(loc='upper right')

        self.draw()


class ResultsDashboard(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_dashboard()

    def init_dashboard(self):
        layout = QVBoxLayout(self)

        self.tab_widget = QTabWidget()

        self.temperature_plot = self.create_temperature_plot()
        self.tab_widget.addTab(self.temperature_plot, "Температура")

        self.power_plot = self.create_power_plot()
        self.tab_widget.addTab(self.power_plot, "Мощность")

        self.frequency_plot = self.create_frequency_plot()
        self.tab_widget.addTab(self.frequency_plot, "Спектр")

        layout.addWidget(self.tab_widget)

        self.stats_label = QLabel()
        self.stats_label.setFont(QFont('Courier New', 10))
        self.stats_label.setStyleSheet("""
            QLabel {
                background-color: #2b2b2b;
                color: #00ff00;
                padding: 10px;
                border-radius: 5px;
                font-family: 'Courier New';
            }
        """)
        layout.addWidget(self.stats_label)

    def create_temperature_plot(self):
        fig = Figure(figsize=(10, 6), dpi=100)
        canvas = FigureCanvas(fig)
        self.temp_ax = fig.add_subplot(111)
        return canvas

    def create_power_plot(self):
        fig = Figure(figsize=(10, 6), dpi=100)
        canvas = FigureCanvas(fig)
        self.power_ax = fig.add_subplot(111)
        return canvas

    def create_frequency_plot(self):
        fig = Figure(figsize=(10, 6), dpi=100)
        canvas = FigureCanvas(fig)
        self.freq_ax = fig.add_subplot(111)
        return canvas

    def update_dashboard(self, results: SimulationResults, params: SimulationParameters):
        self.update_temperature_plot(results, params)
        self.update_power_plot(results, params)
        self.update_frequency_plot(results)
        self.update_statistics(results, params)

    def update_temperature_plot(self, results, params):
        self.temp_ax.clear()

        temp_celsius = results.temperature - 273.15
        time = results.time_points

        self.temp_ax.plot(time, temp_celsius, 'r-', linewidth=2.5, label='Температура')
        self.temp_ax.fill_between(time, 0, temp_celsius, alpha=0.3, color='red')

        peaks, _ = find_peaks(temp_celsius, height=100)
        if len(peaks) > 0:
            self.temp_ax.plot(time[peaks], temp_celsius[peaks], 'bo', markersize=8, label='Пики')

        self.temp_ax.axhline(y=params.ambient_temperature, color='g', linestyle='--',
                             alpha=0.5, label=f'Окр. среда ({params.ambient_temperature}°C)')

        material = MATERIALS_DB[params.target_material]
        melting_celsius = material.melting_point - 273.15
        self.temp_ax.axhline(y=melting_celsius, color='orange', linestyle=':',
                             alpha=0.7, label=f'Т. плавления ({melting_celsius:.0f}°C)')

        self.temp_ax.set_xlabel('Время (с)', fontsize=11)
        self.temp_ax.set_ylabel('Температура (°C)', fontsize=11)
        self.temp_ax.set_title('Динамика нагрева цели', fontsize=13, fontweight='bold')
        self.temp_ax.grid(True, alpha=0.3)
        self.temp_ax.legend(loc='upper left')

        self.temp_ax.figure.canvas.draw()

    def update_power_plot(self, results, params):
        self.power_ax.clear()

        distances = np.linspace(0.5, params.distance * 2, 100)
        engine = AdvancedPhysicsEngine()
        engine.set_parameters(params)

        power_densities = []
        transmissions = []
        for d in distances:
            result = engine.calculate_power_density(d, params.weather)
            power_densities.append(result['power_density'] / 1e6)
            transmissions.append(result['atmospheric_transmission'])

        power_densities = np.array(power_densities)
        transmissions = np.array(transmissions)

        ax2 = self.power_ax.twinx()

        self.power_ax.plot(distances, power_densities, 'b-', linewidth=2.5, label='Плотность мощности')
        ax2.plot(distances, transmissions * 100, 'g--', linewidth=2, label='Пропускание атмосферы')

        self.power_ax.axvline(x=params.distance, color='red', linestyle='--',
                              label=f'Цель ({params.distance} км)', alpha=0.7)

        self.power_ax.set_xlabel('Расстояние (км)', fontsize=11)
        self.power_ax.set_ylabel('Плотность мощности (МВт/м²)', color='b', fontsize=11)
        ax2.set_ylabel('Пропускание атмосферы (%)', color='g', fontsize=11)
        self.power_ax.set_title('Характеристики распространения луча', fontsize=13, fontweight='bold')

        self.power_ax.grid(True, alpha=0.3)
        lines1, labels1 = self.power_ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        self.power_ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

        self.power_ax.figure.canvas.draw()

    def update_frequency_plot(self, results):
        self.freq_ax.clear()

        temp_signal = results.temperature - np.mean(results.temperature)
        fft = np.fft.fft(temp_signal)
        freqs = np.fft.fftfreq(len(temp_signal), results.time_points[1] - results.time_points[0])

        positive_freqs = freqs[:len(freqs) // 2]
        positive_fft = np.abs(fft[:len(fft) // 2])

        self.freq_ax.semilogy(positive_freqs[1:], positive_fft[1:], 'purple', linewidth=1.5)
        self.freq_ax.set_xlabel('Частота (Гц)', fontsize=11)
        self.freq_ax.set_ylabel('Амплитуда', fontsize=11)
        self.freq_ax.set_title('Спектральный анализ температурного отклика', fontsize=13, fontweight='bold')
        self.freq_ax.grid(True, alpha=0.3)

        self.freq_ax.figure.canvas.draw()

    def update_statistics(self, results, params):
        stats_text = f"""
╔══════════════════════════════════════════════════════════════╗
║                   СТАТИСТИЧЕСКИЕ ДАННЫЕ                      ║
╠══════════════════════════════════════════════════════════════╣
║ Максимальная температура: {np.max(results.temperature) - 273.15:8.2f} °C                  ║
║ Средняя температура:     {np.mean(results.temperature) - 273.15:8.2f} °C                  ║
║ Скорость нагрева:        {np.max(np.gradient(results.temperature)):8.2f} °C/с               ║
║ Плотность мощности:      {results.power_density / 1e6:8.2f} МВт/м²              ║
║ Отношение сигнал/шум:     {results.signal_to_noise:8.2f} дБ                  ║
║ Вероятность отказа:       {results.failure_probability * 100:8.2f} %                    ║
╚══════════════════════════════════════════════════════════════╝
        """
        self.stats_label.setText(stats_text)


class Visualization3D(gl.GLViewWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setBackgroundColor((0.1, 0.1, 0.15, 1))
        self.setup_scene()

    def setup_scene(self):
        grid = gl.GLGridItem()
        grid.setSize(30, 30)
        grid.setSpacing(2, 2)
        grid.translate(0, 0, -10)
        self.addItem(grid)

        x_axis = gl.GLLinePlotItem(pos=np.array([[0, 0, -10], [3, 0, -10]]),
                                   color=(1, 0, 0, 1), width=3)
        y_axis = gl.GLLinePlotItem(pos=np.array([[0, 0, -10], [0, 3, -10]]),
                                   color=(0, 1, 0, 1), width=3)
        z_axis = gl.GLLinePlotItem(pos=np.array([[0, 0, -10], [0, 0, -7]]),
                                   color=(0, 0, 1, 1), width=3)
        self.addItem(x_axis)
        self.addItem(y_axis)
        self.addItem(z_axis)

        self.antenna_model = None
        self.target_model = None
        self.beam_visual = None

    def create_antenna(self, antenna_type: AntennaType):
        if self.antenna_model:
            self.removeItem(self.antenna_model)

        vertices = []
        faces = []

        if antenna_type == AntennaType.PARABOLIC:
            resolution = 30
            for i in range(resolution):
                theta = i * np.pi / (resolution - 1)
                for j in range(resolution):
                    phi = j * 2 * np.pi / (resolution - 1)
                    r = 1.5 * np.sin(theta / 2) ** 2
                    x = r * np.sin(theta) * np.cos(phi)
                    y = r * np.sin(theta) * np.sin(phi)
                    z = r * np.cos(theta)
                    vertices.append([x, y, z])

            for i in range(resolution - 1):
                for j in range(resolution - 1):
                    idx = i * resolution + j
                    faces.append([idx, idx + 1, idx + resolution])
                    faces.append([idx + 1, idx + resolution + 1, idx + resolution])

        elif antenna_type == AntennaType.PHASED_ARRAY:
            for i in range(8):
                for j in range(8):
                    x = (i - 3.5) * 0.3
                    y = (j - 3.5) * 0.3
                    vertices.append([x, y, 0.1])
                    vertices.append([x + 0.25, y, 0.1])
                    vertices.append([x + 0.25, y + 0.25, 0.1])
                    vertices.append([x, y + 0.25, 0.1])

                    base = len(vertices) - 4
                    faces.append([base, base + 1, base + 2])
                    faces.append([base, base + 2, base + 3])

        if vertices and faces:
            self.antenna_model = gl.GLMeshItem(
                vertexes=np.array(vertices),
                faces=np.array(faces),
                color=(0.6, 0.6, 0.7, 0.8),
                smooth=True,
                drawEdges=False
            )
            self.antenna_model.translate(0, 0, -1)
            self.addItem(self.antenna_model)

    def create_target(self, target_type: TargetType):
        if self.target_model:
            self.removeItem(self.target_model)

        vertices = []

        if target_type == TargetType.DRONE:
            for z in [-0.15, 0.15]:
                for angle in np.linspace(0, 2 * np.pi, 8)[:-1]:
                    x = 0.5 * np.cos(angle)
                    y = 0.5 * np.sin(angle)
                    vertices.append([x, y, z])

            for angle in [0, np.pi / 2, np.pi, 3 * np.pi / 2]:
                x1 = 0.3 * np.cos(angle)
                y1 = 0.3 * np.sin(angle)
                x2 = 1.2 * np.cos(angle)
                y2 = 1.2 * np.sin(angle)
                vertices.extend([
                    [x1, y1, 0.05],
                    [x2, y2, 0.0],
                ])

        elif target_type == TargetType.MISSILE:
            for z in np.linspace(-1.5, 1.5, 15):
                radius = 0.3 * (1 - (z / 1.5) ** 2)
                for angle in np.linspace(0, 2 * np.pi, 12)[:-1]:
                    vertices.append([radius * np.cos(angle), radius * np.sin(angle), z])

        else:
            for z in [-1, 1]:
                for angle in np.linspace(0, 2 * np.pi, 12)[:-1]:
                    x = 1.2 * np.cos(angle)
                    y = 0.8 * np.sin(angle)
                    vertices.append([x, y, z])

        if vertices:
            self.target_model = gl.GLScatterPlotItem(
                pos=np.array(vertices),
                color=(0.8, 0.8, 0.8, 0.8),
                size=5,
                pxMode=False
            )
            self.target_model.translate(0, 0, 5)
            self.addItem(self.target_model)

    def create_beam(self, power_density: float):
        if self.beam_visual:
            self.removeItem(self.beam_visual)

        intensity = min(power_density / 100000, 1.0)

        if intensity < 0.3:
            color = (0.2, 0.6, 1.0, 0.4)
        elif intensity < 0.6:
            color = (1.0, 1.0, 0.2, 0.6)
        elif intensity < 0.8:
            color = (1.0, 0.6, 0.1, 0.8)
        else:
            color = (1.0, 0.1, 0.1, 1.0)

        beam_points = []

        for i in range(100):
            t = i / 99
            z = t * 6

            radius = 0.05 + 0.15 * t * (1 + intensity)

            for j in range(12):
                angle = 2 * np.pi * j / 12
                x = radius * np.cos(angle)
                y = radius * np.sin(angle)
                beam_points.append([x, y, z])

        self.beam_visual = gl.GLScatterPlotItem(
            pos=np.array(beam_points),
            color=color,
            size=6 * (1 + intensity),
            pxMode=False
        )
        self.addItem(self.beam_visual)

    def update_target_color(self, temperature_map: np.ndarray):
        if self.target_model:
            avg_temp = np.mean(temperature_map)
            temp_celsius = avg_temp - 273.15

            if temp_celsius < 50:
                color = (0.7, 0.7, 0.7, 0.8)
            elif temp_celsius < 200:
                t = (temp_celsius - 50) / 150
                color = (0.7 + 0.3 * t, 0.7 - 0.2 * t, 0.7 - 0.5 * t, 0.8)
            elif temp_celsius < 500:
                t = (temp_celsius - 200) / 300
                color = (1.0, 0.5 - 0.3 * t, 0.2 - 0.15 * t, 0.8)
            else:
                color = (1.0, 0.2, 0.05, 0.8)

            self.target_model.setData(color=color)


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.engine = AdvancedPhysicsEngine()
        self.data_manager = EnhancedDataManager()
        self.current_results = None
        self.current_params = None
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle('Профессиональный симулятор СВЧ-оружия')
        self.setGeometry(50, 50, 1920, 1080)

        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e1e;
            }
            QLabel {
                color: #e0e0e0;
                font-size: 11px;
            }
            QGroupBox {
                color: #ffffff;
                font-weight: bold;
                border: 2px solid #555;
                border-radius: 8px;
                margin-top: 1em;
                padding-top: 10px;
                background-color: #2d2d2d;
            }
            QPushButton {
                background-color: #3d3d3d;
                color: white;
                border: 1px solid #555;
                padding: 8px;
                border-radius: 5px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #4a4a4a;
            }
            QComboBox, QDoubleSpinBox, QSpinBox {
                background-color: #3d3d3d;
                color: white;
                border: 1px solid #555;
                padding: 5px;
                border-radius: 3px;
            }
        """)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        left_panel = self.create_control_panel()
        main_layout.addWidget(left_panel, stretch=1)

        right_panel = QSplitter(Qt.Vertical)
        main_layout.addWidget(right_panel, stretch=3)

        self.scene_3d = Visualization3D()
        right_panel.addWidget(self.scene_3d)

        bottom_panel = QTabWidget()
        right_panel.addWidget(bottom_panel)

        self.thermal_map = ThermalMapWidget()
        bottom_panel.addTab(self.thermal_map, "Тепловая карта")

        self.results_dashboard = ResultsDashboard()
        bottom_panel.addTab(self.results_dashboard, "Графики")

        self.report_widget = QTextEdit()
        self.report_widget.setReadOnly(True)
        self.report_widget.setStyleSheet("""
            QTextEdit {
                background-color: #1e1e1e;
                color: #00ff00;
                font-family: 'Courier New';
                font-size: 12px;
            }
        """)
        bottom_panel.addTab(self.report_widget, "Отчет")

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage('Готов к работе')

    def create_control_panel(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumWidth(400)

        panel = QWidget()
        layout = QVBoxLayout(panel)

        title = QLabel("ПАРАМЕТРЫ СИМУЛЯЦИИ")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 16px; font-weight: bold; color: #00bfff; padding: 10px;")
        layout.addWidget(title)

        basic_group = QGroupBox("Основные параметры")
        basic_layout = QGridLayout(basic_group)

        basic_layout.addWidget(QLabel("Частота (ГГц):"), 0, 0)
        self.freq_input = QDoubleSpinBox()
        self.freq_input.setRange(0.1, 300)
        self.freq_input.setValue(10)
        basic_layout.addWidget(self.freq_input, 0, 1)

        basic_layout.addWidget(QLabel("Мощность (МВт):"), 1, 0)
        self.power_input = QDoubleSpinBox()
        self.power_input.setRange(0.01, 10000)
        self.power_input.setValue(100)
        basic_layout.addWidget(self.power_input, 1, 1)

        basic_layout.addWidget(QLabel("Дальность (км):"), 2, 0)
        self.distance_input = QDoubleSpinBox()
        self.distance_input.setRange(0.01, 1000)
        self.distance_input.setValue(5)
        basic_layout.addWidget(self.distance_input, 2, 1)

        layout.addWidget(basic_group)

        antenna_group = QGroupBox("Антенная система")
        antenna_layout = QGridLayout(antenna_group)

        antenna_layout.addWidget(QLabel("Тип антенны:"), 0, 0)
        self.antenna_combo = QComboBox()
        self.antenna_combo.addItems([e.value for e in AntennaType])
        antenna_layout.addWidget(self.antenna_combo, 0, 1)

        antenna_layout.addWidget(QLabel("Ширина луча (м):"), 1, 0)
        self.beam_width_input = QDoubleSpinBox()
        self.beam_width_input.setRange(0.1, 50)
        self.beam_width_input.setValue(2)
        antenna_layout.addWidget(self.beam_width_input, 1, 1)

        layout.addWidget(antenna_group)

        target_group = QGroupBox("Параметры цели")
        target_layout = QGridLayout(target_group)

        target_layout.addWidget(QLabel("Тип цели:"), 0, 0)
        self.target_type_combo = QComboBox()
        self.target_type_combo.addItems([e.value for e in TargetType])
        target_layout.addWidget(self.target_type_combo, 0, 1)

        target_layout.addWidget(QLabel("Материал:"), 1, 0)
        self.material_combo = QComboBox()
        self.material_combo.addItems([e.value for e in MaterialType])
        target_layout.addWidget(self.material_combo, 1, 1)

        target_layout.addWidget(QLabel("Размер (м):"), 2, 0)
        self.target_size_input = QDoubleSpinBox()
        self.target_size_input.setRange(0.1, 50)
        self.target_size_input.setValue(1)
        target_layout.addWidget(self.target_size_input, 2, 1)

        layout.addWidget(target_group)

        environment_group = QGroupBox("Окружающая среда")
        env_layout = QGridLayout(environment_group)

        env_layout.addWidget(QLabel("Погода:"), 0, 0)
        self.weather_combo = QComboBox()
        self.weather_combo.addItems([e.value for e in WeatherType])
        env_layout.addWidget(self.weather_combo, 0, 1)

        env_layout.addWidget(QLabel("Температура (°C):"), 1, 0)
        self.ambient_temp_input = QDoubleSpinBox()
        self.ambient_temp_input.setRange(-50, 50)
        self.ambient_temp_input.setValue(20)
        env_layout.addWidget(self.ambient_temp_input, 1, 1)

        env_layout.addWidget(QLabel("Влажность (%):"), 2, 0)
        self.humidity_input = QDoubleSpinBox()
        self.humidity_input.setRange(0, 100)
        self.humidity_input.setValue(60)
        env_layout.addWidget(self.humidity_input, 2, 1)

        layout.addWidget(environment_group)

        pulse_group = QGroupBox("Импульсный режим")
        pulse_layout = QGridLayout(pulse_group)

        pulse_layout.addWidget(QLabel("Длительность (с):"), 0, 0)
        self.pulse_duration_input = QDoubleSpinBox()
        self.pulse_duration_input.setRange(0.1, 1000)
        self.pulse_duration_input.setValue(60)
        pulse_layout.addWidget(self.pulse_duration_input, 0, 1)

        pulse_layout.addWidget(QLabel("Частота повт. (Гц):"), 1, 0)
        self.pulse_repetition_input = QDoubleSpinBox()
        self.pulse_repetition_input.setRange(0.1, 10000)
        self.pulse_repetition_input.setValue(100)
        pulse_layout.addWidget(self.pulse_repetition_input, 1, 1)

        layout.addWidget(pulse_group)

        run_btn = QPushButton("🚀 ЗАПУСТИТЬ СИМУЛЯЦИЮ")
        run_btn.setStyleSheet("""
            QPushButton {
                background-color: #007acc;
                color: white;
                font-size: 14px;
                padding: 12px;
                border-radius: 8px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #0098ff;
            }
        """)
        run_btn.clicked.connect(self.run_simulation)
        layout.addWidget(run_btn)

        save_btn = QPushButton("💾 Сохранить сценарий")
        save_btn.clicked.connect(self.save_scenario)
        layout.addWidget(save_btn)

        load_btn = QPushButton("📂 Загрузить сценарий")
        load_btn.clicked.connect(self.load_scenario)
        layout.addWidget(load_btn)

        export_btn = QPushButton("📊 Экспорт отчета")
        export_btn.clicked.connect(self.export_report)
        layout.addWidget(export_btn)

        layout.addStretch()

        scroll.setWidget(panel)
        return scroll

    def collect_parameters(self) -> SimulationParameters:
        params = SimulationParameters()
        params.frequency = self.freq_input.value()
        params.power = self.power_input.value()
        params.distance = self.distance_input.value()
        params.antenna_type = AntennaType(self.antenna_combo.currentText())
        params.beam_width = self.beam_width_input.value()
        params.target_type = TargetType(self.target_type_combo.currentText())
        params.target_material = MaterialType(self.material_combo.currentText())
        params.target_size = self.target_size_input.value()
        params.weather = WeatherType(self.weather_combo.currentText())
        params.ambient_temperature = self.ambient_temp_input.value()
        params.humidity = self.humidity_input.value()
        params.pulse_duration = self.pulse_duration_input.value()
        params.pulse_repetition = self.pulse_repetition_input.value()
        return params

    def run_simulation(self):
        try:
            self.status_bar.showMessage('Выполняется расчет...')
            QApplication.processEvents()

            self.current_params = self.collect_parameters()
            self.engine.set_parameters(self.current_params)
            self.current_results = self.engine.run_full_simulation()

            self.update_all_displays()

            self.status_bar.showMessage('✅ Симуляция успешно завершена')
        except Exception as e:
            QMessageBox.critical(self, 'Ошибка', f'Ошибка симуляции:\n{str(e)}')
            self.status_bar.showMessage('❌ Ошибка симуляции')

    def update_all_displays(self):
        if not self.current_results or not self.current_params:
            return

        self.thermal_map.update_thermal_map(
            self.current_results.temperature_map,
            self.current_params.target_size,
            self.current_results.thermal_stress
        )

        self.results_dashboard.update_dashboard(
            self.current_results,
            self.current_params
        )

        self.scene_3d.create_antenna(self.current_params.antenna_type)
        self.scene_3d.create_target(self.current_params.target_type)
        self.scene_3d.create_beam(self.current_results.power_density)
        self.scene_3d.update_target_color(self.current_results.temperature_map)

        report_text = f"""
═══════════════════════════════════════════════════════════════
                ТЕХНИЧЕСКИЙ ОТЧЕТ СИМУЛЯЦИИ
═══════════════════════════════════════════════════════════════

Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

ПАРАМЕТРЫ УСТАНОВКИ:
───────────────────────────────────────────────────────────────
• Частота излучения: {self.current_params.frequency:.2f} ГГц
• Мощность: {self.current_params.power:.2f} МВт
• Тип антенны: {self.current_params.antenna_type.value}
• Ширина луча: {self.current_params.beam_width:.2f} м

УСЛОВИЯ ПОРАЖЕНИЯ:
───────────────────────────────────────────────────────────────
• Дальность до цели: {self.current_params.distance:.2f} км
• Тип цели: {self.current_params.target_type.value}
• Материал: {self.current_params.target_material.value}
• Погодные условия: {self.current_params.weather.value}

РЕЗУЛЬТАТЫ ВОЗДЕЙСТВИЯ:
───────────────────────────────────────────────────────────────
• Максимальная температура: {np.max(self.current_results.temperature) - 273.15:.2f} °C
• Плотность мощности: {self.current_results.power_density / 1e6:.2f} МВт/м²
• Глубина проникновения: {self.current_results.penetration_depth * 1000:.3f} мм
• Коэффициент отражения: {self.current_results.reflection_coefficient:.4f}
• Поглощенная энергия: {self.current_results.absorbed_energy / 1e6:.3f} МДж

ВЕРОЯТНОСТЬ ПОРАЖЕНИЯ:
───────────────────────────────────────────────────────────────
• Отказ электроники: {self.current_results.failure_probability * 100:.1f}%
• Эффективная дальность: {self.current_results.effective_range:.2f} км
• Сигнал/шум: {self.current_results.signal_to_noise:.1f} дБ
        """
        self.report_widget.setText(report_text)

    def save_scenario(self):
        filename, ok = QInputDialog.getText(
            self, 'Сохранение сценария', 'Введите название сценария:'
        )
        if ok and filename:
            params = self.collect_parameters()
            self.data_manager.save_scenario(params, filename)
            QMessageBox.information(self, 'Успех', f'Сценарий "{filename}" сохранен')

    def load_scenario(self):
        scenarios = self.data_manager.get_scenarios_list()
        if not scenarios:
            QMessageBox.warning(self, 'Предупреждение', 'Нет сохраненных сценариев')
            return

        scenario, ok = QInputDialog.getItem(
            self, 'Загрузка сценария', 'Выберите сценарий:', scenarios, 0, False
        )

        if ok and scenario:
            params = self.data_manager.load_scenario(scenario)
            self.apply_parameters(params)

    def apply_parameters(self, params: SimulationParameters):
        self.freq_input.setValue(params.frequency)
        self.power_input.setValue(params.power)
        self.distance_input.setValue(params.distance)
        self.antenna_combo.setCurrentText(params.antenna_type.value)
        self.beam_width_input.setValue(params.beam_width)
        self.target_type_combo.setCurrentText(params.target_type.value)
        self.material_combo.setCurrentText(params.target_material.value)
        self.target_size_input.setValue(params.target_size)
        self.weather_combo.setCurrentText(params.weather.value)
        self.ambient_temp_input.setValue(params.ambient_temperature)
        self.humidity_input.setValue(params.humidity)
        self.pulse_duration_input.setValue(params.pulse_duration)
        self.pulse_repetition_input.setValue(params.pulse_repetition)

    def export_report(self):
        if not self.current_results:
            QMessageBox.warning(self, 'Предупреждение', 'Сначала выполните симуляцию')
            return

        filename, ok = QInputDialog.getText(
            self, 'Экспорт отчета', 'Введите название отчета:'
        )
        if ok and filename:
            self.data_manager.export_report(
                self.current_results, self.current_params, filename
            )
            QMessageBox.information(self, 'Успех', f'Отчет "{filename}" экспортирован')


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    window = MainWindow()
    window.show()

    sys.exit(app.exec_())


if __name__ == '__main__':
    main()