from dataclasses import dataclass
from typing import Dict


@dataclass
class RiskModelParameters:

    strike_decay_z_min: float = 0.0
    strike_decay_z_max: float = 120.0
    strike_residual: float = 0.10
    reference_altitude: float = 100.0

    building_distance_threshold_m: float = 75.0

    minimum_clearance_m: float = 12.0

    population_reference_density: float = 5000.0

    lambda_scale: float = 1.0

    min_cell_size: float = 50.0
    max_tree_depth: int = 12

    def get_altitude_severity(self, altitude_agl: float) -> float:
        return min(1.0, altitude_agl / self.reference_altitude)

    def get_strike_probability(self, altitude_agl: float) -> float:
        if altitude_agl <= self.strike_decay_z_min:
            return 1.0
        if altitude_agl >= self.strike_decay_z_max:
            return self.strike_residual
        frac = (altitude_agl - self.strike_decay_z_min) / \
               (self.strike_decay_z_max - self.strike_decay_z_min)
        return 1.0 - frac * (1.0 - self.strike_residual)

    def get_altitude_factor(self, altitude_agl: float) -> float:
        if altitude_agl <= 0:
            return 0.0
        return self.get_strike_probability(altitude_agl) * \
               self.get_altitude_severity(altitude_agl)


DEFAULT_RISK_PARAMS = RiskModelParameters()


def get_risk_parameters() -> RiskModelParameters:
    return DEFAULT_RISK_PARAMS


def create_altitude_sensitivity_variants() -> Dict[str, RiskModelParameters]:
    variants = {}

    aggressive = RiskModelParameters()
    aggressive.strike_decay_z_max = 100.0
    aggressive.reference_altitude = 80.0
    variants["aggressive"] = aggressive

    variants["default"] = DEFAULT_RISK_PARAMS

    conservative = RiskModelParameters()
    conservative.strike_decay_z_max = 150.0
    conservative.reference_altitude = 200.0
    variants["conservative"] = conservative

    return variants


if __name__ == "__main__":
    params = get_risk_parameters()
    print("Two-factor altitude (P_strike * s, defaults):")
    for alt in [0, 30, 60, 90, 120, 150, 200]:
        pstr = params.get_strike_probability(alt)
        sev = params.get_altitude_severity(alt)
        prod = params.get_altitude_factor(alt)
        print(f"  {alt:3d}m AGL: P_strike={pstr:.3f}  s={sev:.3f}  product={prod:.3f}")
    print("[OK] Parameters loaded successfully!")
