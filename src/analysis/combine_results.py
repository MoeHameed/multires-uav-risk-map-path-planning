from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def combine(base_dir: Path) -> None:
    region_dirs = [p for p in base_dir.iterdir() if p.is_dir() and p.name != "leaf_dumps"]
    env_frames: list[pd.DataFrame] = []
    paths_frames: list[pd.DataFrame] = []
    for d in sorted(region_dirs):
        env_csv = d / "env_stats.csv"
        paths_csv = d / "paths.csv"
        if env_csv.exists():
            env_frames.append(pd.read_csv(env_csv))
            logger.info(f"loaded {env_csv}: {len(env_frames[-1])} rows")
        if paths_csv.exists():
            paths_frames.append(pd.read_csv(paths_csv))
            logger.info(f"loaded {paths_csv}: {len(paths_frames[-1])} rows")

    if env_frames:
        env = pd.concat(env_frames, ignore_index=True)
        env.to_csv(base_dir / "env_stats.csv", index=False)
        logger.info(f"wrote {base_dir / 'env_stats.csv'}: {len(env)} rows")
    if paths_frames:
        paths = pd.concat(paths_frames, ignore_index=True)
        paths.to_csv(base_dir / "paths.csv", index=False)
        logger.info(f"wrote {base_dir / 'paths.csv'}: {len(paths)} rows")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-dir", type=Path,
        default=Path(__file__).resolve().parents[2] / "results" / "v8_full",
    )
    args = parser.parse_args()
    combine(args.base_dir)


if __name__ == "__main__":
    main()
