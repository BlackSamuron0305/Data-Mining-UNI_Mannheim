"""Dropped: random selection. Its test games missed the month's blunder rate in 8.6 % of the buckets (stratified: 0 %).

Still drawn by src.pipeline, only as the yardstick of step 1's comparison (src/01_selection/comparison/compare.py).

Usage:  uv run python -m src.07_abandoned.dropped_approaches.01_selection.random_sampling.select_random
Output: data/01_selection/random/
"""
import importlib
import logging
import time

import numpy as np

from src.config import CFG, SELECTION_ROOT, log_path, setup_log
from src.common.buckets import uniform

draw = importlib.import_module("src.01_selection.sampling.draw")
write = importlib.import_module("src.01_selection.sampling.write")

N = CFG["selection"]["n_games"]
NAME = "random"


def random_draw(pool):
    u = np.array([uniform(g, "ie500-random") for g in pool.games["game_id"]])
    sel = draw.draw_random(u, N)
    test = draw.test_part(np.zeros(len(sel)), pool.v[sel])
    train, test = sel[~test], sel[test]
    games = draw.same_chance(write.make_games(pool, train, test), pool.meta["n_complete_games"])
    return games, {"train": train, "test": test}, None


def run():
    setup_log(log_path(SELECTION_ROOT, f"select_{NAME}"))
    log = logging.getLogger(NAME)
    t0 = time.time()
    pool = draw.Pool()
    games, parts, stats = random_draw(pool)
    write.write_selection(NAME, pool, games, parts, stats, time.time() - t0)
    log.info("%s: %s training and %s test games, %.1f min", NAME, f"{len(parts['train']):,}",
             f"{len(parts['test']):,}", (time.time() - t0) / 60)


if __name__ == "__main__":
    run()
