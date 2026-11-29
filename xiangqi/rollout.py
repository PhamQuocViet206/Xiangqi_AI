"""Move-selection policies for Xiangqi MCTS rollouts."""

from __future__ import annotations

import random
from typing import Callable, Dict, List, Optional, Tuple

try:
    from .game import KING, XiangqiGame
except ImportError:  # pragma: no cover
    from game import KING, XiangqiGame

Move = Tuple[int, int, int, int]
RolloutPolicy = Callable[[XiangqiGame], Optional[Move]]
_REPLY_LOOKAHEAD_WIDTH = 2


def random_rollout(game: XiangqiGame) -> Optional[Move]:
    """Choose a uniformly random legal move for a rollout."""
    valid_moves = game.get_valid_moves()
    return random.choice(valid_moves) if valid_moves else None


def _score_with_reply_lookahead(game: XiangqiGame, move: Move, player: int) -> float:
    position = game.copy()
    captured = position._apply_unchecked(move, player)
    if abs(captured) == KING:
        return 1_000_000.0
    if position.moves_count >= position.max_plies:
        return 0.0

    replies = position.get_legal_moves(-player)
    if not replies:
        return 1_000_000.0

    worst_score = float("inf")
    for reply in replies:
        response = position.copy()
        captured = response._apply_unchecked(reply, -player)
        if abs(captured) == KING:
            score = -1_000_000.0
        elif response.moves_count >= response.max_plies:
            score = 0.0
        elif response.is_in_check(player) and not response.get_legal_moves(player):
            score = -1_000_000.0
        else:
            score = float(response.evaluate_position(player))
        worst_score = min(worst_score, score)
    return worst_score


def heuristic_rollout(game: XiangqiGame) -> Optional[Move]:
    """Choose a promising move after checking the opponent's best reply."""
    candidates = game.get_valid_moves()
    if not candidates:
        return None

    player = game.current_player
    scored_candidates: List[Tuple[int, int, Move]] = []
    for move in candidates:
        position = game.copy()
        captured = position._apply_unchecked(move, player)
        if abs(captured) == KING:
            score = 1_000_000
        elif position.moves_count >= position.max_plies:
            score = 0
        else:
            score = position.evaluate_position(player)
        scored_candidates.append((score, game.score_move(move, player), move))

    random.shuffle(scored_candidates)
    shortlisted = sorted(
        scored_candidates,
        key=lambda candidate: (candidate[0], candidate[1]),
        reverse=True,
    )[:_REPLY_LOOKAHEAD_WIDTH]
    scores = [
        (_score_with_reply_lookahead(game, move, player), move)
        for _, _, move in shortlisted
    ]
    best_score = max(score for score, _ in scores)
    best_moves = [move for score, move in scores if score == best_score]
    return random.choice(best_moves)


ROLLOUT_POLICIES = {
    "random": random_rollout,
    "heuristic": heuristic_rollout,
}
