import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Optional

import numpy as np

from common.types import NodeRiskIndices, Point3D, RiskAndVariationResult, SamplePoint
from risk import RiskCalculator

logger = logging.getLogger(__name__)


class RegularGridSampling:

    RADIUS_BUFFER_M = 125.0

    def __init__(
        self,
        risk_calculator: Optional[RiskCalculator] = None,
        num_workers: int = 4,
    ):
        self.risk_calculator = risk_calculator if risk_calculator else RiskCalculator()
        self.num_workers = num_workers

    def generate_sample_points(
        self,
        top_left: Point3D,
        bottom_right: Point3D,
        num_divisions: int = None,
        grid_size: int = None,
    ) -> list[SamplePoint]:
        assert top_left.z == bottom_right.z, "Altitude mismatch"

        if grid_size is not None:
            n = grid_size
        elif num_divisions is not None:
            assert num_divisions >= 1, "num_divisions must be >= 1"
            n = 2 ** (num_divisions + 1)
        else:
            n = 8

        x_offset = abs(bottom_right.x - top_left.x) / n
        y_offset = abs(top_left.y - bottom_right.y) / n

        cell_diagonal = (x_offset**2 + y_offset**2) ** 0.5
        radius = cell_diagonal + self.RADIUS_BUFFER_M

        sample_points = []
        for i in range(1, n, 2):
            for j in range(1, n, 2):
                point = Point3D(
                    x=top_left.x + (x_offset * i),
                    y=top_left.y - (y_offset * j),
                    z=top_left.z,
                )
                sample_points.append(SamplePoint(point=point, size=radius))

        if not sample_points:
            raise RuntimeError(
                f"No sample points generated for region "
                f"(top_left={top_left}, bottom_right={bottom_right}, divisions={num_divisions})"
            )

        return sample_points

    def calculate_risk_single(
        self, sample_points: list[SamplePoint]
    ) -> RiskAndVariationResult:
        return self.risk_calculator.calculate_risk_and_variation(sample_points)

    def calculate_indices_single(
        self, sample_points: list[SamplePoint]
    ) -> NodeRiskIndices:
        return self.risk_calculator.calculate_node_risk_indices(sample_points)

    def calculate_risk_parallel(
        self, sample_points_list: list[list[SamplePoint]]
    ) -> list[RiskAndVariationResult]:
        if not sample_points_list:
            return []

        results = [None] * len(sample_points_list)

        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            future_to_idx = {
                executor.submit(
                    _calculate_risk_worker, sample_pts
                ): idx
                for idx, sample_pts in enumerate(sample_points_list)
            }

            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    logger.error(f"Risk calculation failed for set {idx}: {e}")
                    results[idx] = RiskAndVariationResult(risk=None, variation=None)

        return results

    def close(self):
        self.risk_calculator.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def _calculate_risk_worker(sample_points: list[SamplePoint]) -> RiskAndVariationResult:
    with RiskCalculator() as calculator:
        return calculator.calculate_risk_and_variation(sample_points)


def calculate_grid_statistics(sample_points: list[SamplePoint]) -> dict:
    if not sample_points:
        return {
            "count": 0,
            "mean_radius": 0.0,
            "min_radius": 0.0,
            "max_radius": 0.0,
        }

    radii = [pt.size for pt in sample_points]

    x_coords = [pt.point.x for pt in sample_points]
    y_coords = [pt.point.y for pt in sample_points]

    return {
        "count": len(sample_points),
        "mean_radius": float(np.mean(radii)),
        "min_radius": float(np.min(radii)),
        "max_radius": float(np.max(radii)),
        "x_range": (min(x_coords), max(x_coords)),
        "y_range": (min(y_coords), max(y_coords)),
        "altitude": sample_points[0].point.z,
    }
