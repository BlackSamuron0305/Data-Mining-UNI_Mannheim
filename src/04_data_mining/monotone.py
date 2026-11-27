"""The features whose effect on the blunder risk has a known direction, for the boosting models' monotone
constraints (xgboost and gradient_boosting, fit(..., monotone=True); tune.py --monotone).

+1: more of it, never less risk; -1: more of it, never more risk. A feature is here only if, on 20,000 training
games, the blunder rate moves its way across at least 9 of 10 deciles, the direction is the same in every speed,
and it makes sense in chess. Left out although they lean one way: the clocks (the deciles disagree, and time
pressure may not act in a straight line), opp_last_loss, sf_share_inaccuracy and sf_gap_5 (8 of 10 deciles).
"""

MONOTONE = {
    "sf_share_blunder": 1,        # share of the legal moves that lose a lot: a harder position
    "sf_gap_2": 1,                # the best move stands out from the second: only one move holds
    "sf_n_close": -1,             # moves close to the best: many ways to stay safe
    "own_loss_recent": 1,
    "own_loss_mean": 1,
    "own_loss_max": 1,
    "own_mistakes": 1,
    "opp_loss_recent": 1,
    "opp_mistakes": 1,
    "own_moves_since_error": -1,  # a calm stretch since the player's last error
    "mover_elo": -1,
}


def constraints(cols):
    """The constraints of the given feature columns, as {column: +1 or -1}."""
    return {c: MONOTONE[c] for c in cols if c in MONOTONE}
