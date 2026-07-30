from __future__ import annotations

import argparse
import hashlib
import logging

from config.regions import REGIONS
from experiments.runner import build_lsq

logger = logging.getLogger(__name__)


def _fingerprint(lsq) -> str:
    rows = []
    for layer in lsq.layers:
        for leaf in layer.iterate_leaves():
            rows.append((
                round(layer.altitude, 3),
                round(leaf.top_left.x, 3), round(leaf.top_left.y, 3),
                round(leaf.bottom_right.x, 3), round(leaf.bottom_right.y, 3),
                round(leaf.risk_value, 6) if leaf.risk_value is not None else None,
                bool(leaf.is_impassable),
            ))
    rows.sort()
    h = hashlib.sha256(repr(rows).encode("utf-8")).hexdigest()
    return h, len(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", default="calgary")
    parser.add_argument("--threshold", type=float, default=0.30)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--min-distance-m", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    region = REGIONS[args.region]
    fingerprints = []
    for i in range(args.runs):
        lsq = build_lsq(region, args.threshold, args.max_depth, args.min_distance_m,
                        args.num_workers)
        h, n = _fingerprint(lsq)
        fingerprints.append(h)
        print(f"Run {i+1}: {n} leaves, fingerprint {h[:16]}...")

    if len(set(fingerprints)) == 1:
        print(f"DETERMINISTIC: all {args.runs} runs produced identical leaf risk fields.")
    else:
        print(f"NON-DETERMINISTIC: {len(set(fingerprints))} distinct fingerprints across {args.runs} runs.")


if __name__ == "__main__":
    main()
