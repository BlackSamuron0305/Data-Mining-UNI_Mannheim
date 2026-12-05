# Data sample (for Ilias)

A small sample of the data of our paper: 1,000 training and 250 test games of the balanced run
(`stratified_balanced`), drawn at random with seed 42. The full data (about 81 GB) is on our server; the appendix
of the paper explains how to download it.

| File | Content |
|---|---|
| `games.csv` | the 1,250 games: Lichess id, training or test, speed, ratings, group |
| `games.pgn` | their moves as Lichess published them, with clocks, evaluations and the marks `?!`, `?`, `??` |
| `moves_train.csv` | 66,612 moves of the training games: every feature and the target `blunder` (5.44 % blunders) |
| `moves_test.csv` | 17,184 moves of the test games, the same columns (5.07 % blunders) |

The move tables are the tables our models read (step 3, `data/03_transformation/stratified_balanced/`), cut to
these games. `make_sample.py` builds this folder again from the full data:

```
uv run python submission/data_sample/make_sample.py
```

Source: Lichess Open Database, September 2026, licence CC0.
