"""Move-selection policies for Xiangqi MCTS rollouts."""

from __future__ import annotations

import random
from typing import Callable, Dict, Optional, Tuple

try:
    from .game import XiangqiGame
except ImportError:  # pragma: no cover
    from game import XiangqiGame

Move = Tuple[int, int, int, int]
RolloutPolicy = Callable[[XiangqiGame], Optional[Move]]


def random_rollout(game: XiangqiGame) -> Optional[Move]:
    """Choose a uniformly random legal move for a rollout."""
    valid_moves = game.get_valid_moves()
    return random.choice(valid_moves) if valid_moves else None


def heuristic_rollout(game: XiangqiGame) -> Optional[Move]:
    """Choose a tactically promising legal move for an Xiangqi rollout."""
    candidates = game.get_valid_moves()
    if not candidates:
        return None

    player = game.current_player
    scores = [(game.score_move(move, player), move) for move in candidates]
    best_score = max(score for score, _ in scores)
    best_moves = [move for score, move in scores if score == best_score]
    return random.choice(best_moves)


ROLLOUT_POLICIES = {
    "random": random_rollout,
    "heuristic": heuristic_rollout,
}
