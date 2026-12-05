"""A small sample of our data for the Ilias upload: 1,000 training and 250 test games of the balanced run.

Usage:  uv run python submission/data_sample/make_sample.py

Writes next to this file, for the same games:
  games.csv                      the selected games: id, speed, ratings, group, training or test
  games.pgn                      their moves as Lichess wrote them (with clocks, evaluations and marks)
  moves_train.csv, moves_test.csv   one row per move with every feature and the target (the tables the models read)
"""
from compression import zstd
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUN = "stratified_balanced"
SELECTION = ROOT / "data" / "01_selection" / RUN
TABLES = ROOT / "data" / "03_transformation" / RUN
OUT = Path(__file__).resolve().parent
GAMES = {"train": 1000, "test": 250}
SEED = 42


def pick_games():
    games = pd.read_csv(SELECTION / "games.csv")
    parts = []
    for split, n in GAMES.items():
        parts.append(games[games["split"] == split].sample(n, random_state=SEED))
    return pd.concat(parts)


def copy_pgn(ids):
    """Copy the PGN text of the chosen games from both parts of the selection."""
    found = 0
    with open(OUT / "games.pgn", "w", encoding="utf-8", newline="\n") as out:
        for split in GAMES:
            with zstd.open(SELECTION / f"{split}.pgn.zst", "rt", encoding="utf-8") as text:
                game = []
                for line in text:
                    if line.startswith("[Event ") and game:
                        found += write_if_chosen(game, ids, out)
                        game = []
                    game.append(line)
                if game:
                    found += write_if_chosen(game, ids, out)
    return found


def write_if_chosen(lines, ids, out):
    for line in lines:
        if line.startswith("[Site "):
            game_id = line.split("/")[-1].split('"')[0]
            if game_id in ids:
                out.writelines(lines)
                return 1
            return 0
    return 0


def main():
    games = pick_games()
    ids = set(games["game_id"])
    games.to_csv(OUT / "games.csv", index=False)
    print(f"{len(games):,} games chosen")
    print(f"{copy_pgn(ids):,} games copied to games.pgn")
    for split in GAMES:
        moves = pd.read_parquet(TABLES / f"{split}.parquet", filters=[("game_id", "in", list(ids))])
        moves.to_csv(OUT / f"moves_{split}.csv", index=False)
        print(f"moves_{split}.csv: {len(moves):,} moves, {moves['blunder'].mean():.2%} blunders")


if __name__ == "__main__":
    main()
