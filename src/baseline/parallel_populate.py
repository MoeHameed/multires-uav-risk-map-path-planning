from __future__ import annotations

import logging
import time
from multiprocessing import Pool
from typing import Optional

logger = logging.getLogger(__name__)


def _calc_one(args: tuple) -> tuple[int, int, int, Optional[float]]:
    from common.types import SamplePoint
    from risk.risk_calculator import RiskCalculator

    layer_idx, row, col, center, cell_radius = args
    with RiskCalculator() as calc:
        sample = SamplePoint(point=center, size=cell_radius)
        indices = calc.calculate_node_risk_indices([sample])
        risk = 1.0 if indices.mean_risk is None else float(indices.mean_risk)
    return (layer_idx, row, col, risk)


def populate_lsg_parallel(lsg, num_workers: int = 4, buffer_m: float = 125.0) -> None:
    logger.info(
        f"Parallel populate ({lsg.total_nodes:,} nodes, {num_workers} workers)..."
    )
    t0 = time.perf_counter()

    tasks: list[tuple] = []
    cell_index: list[tuple] = []
    for layer_idx, layer in enumerate(lsg.layers):
        cell_radius = (layer.node_size / 2.0) + buffer_m
        for r, row in enumerate(layer.grid):
            for c, node in enumerate(row):
                if node is None:
                    continue
                tasks.append((layer_idx, r, c, node.center, cell_radius))
                cell_index.append((layer_idx, r, c))

    logger.info(f"  {len(tasks):,} cells queued")

    with Pool(num_workers) as pool:
        results = pool.map(_calc_one, tasks, chunksize=max(1, len(tasks) // (num_workers * 8)))

    for layer_idx, r, c, risk in results:
        lsg.layers[layer_idx].grid[r][c].risk_value = risk

    elapsed = time.perf_counter() - t0
    logger.info(f"Parallel populate completed in {elapsed:.2f}s")
