"""Minimax and alpha-beta search for Xiangqi."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

try:
    from .constants import BLACK, RED
    from .game import XiangqiGame
except ImportError:  # pragma: no cover
    from constants import BLACK, RED
    from game import XiangqiGame

Move = Tuple[int, int, int, int]
WIN_SCORE = 1_000_000
INFINITY = WIN_SCORE * 10
DEFAULT_DEPTH = 3


class MinimaxAI:
    """Depth-limited Xiangqi Minimax agent with optional alpha-beta pruning."""

    def __init__(
        self,
        depth: Optional[int] = None,
        max_depth: Optional[int] = None,
        alpha_beta: bool = True,
        use_alpha_beta: Optional[bool] = None,
        max_nodes: Optional[int] = None,
        time_limit: Optional[float] = None,
        **kwargs,
    ):
        if max_depth is not None:
            depth = max_depth
        if use_alpha_beta is not None:
            alpha_beta = use_alpha_beta
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected MinimaxAI argument(s): {unexpected}")
        if depth is not None and (
            isinstance(depth, bool) or not isinstance(depth, int) or depth < 1
        ):
            raise ValueError("depth must be a positive integer or None.")
        if not isinstance(alpha_beta, bool):
            raise ValueError("alpha_beta must be a boolean.")
        if max_nodes is not None and (
            isinstance(max_nodes, bool)
            or not isinstance(max_nodes, int)
            or max_nodes < 1
        ):
            raise ValueError("max_nodes must be a positive integer or None.")
        if time_limit is not None:
            try:
                time_limit = float(time_limit)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "time_limit must be a positive number or None."
                ) from exc
            if time_limit < 0:
                raise ValueError("time_limit must be a positive number or None.")

        self.depth = depth
        self.max_depth = depth
        self.pruning_enabled = alpha_beta
        self.use_alpha_beta = alpha_beta
        self.alpha_beta_enabled = alpha_beta
        self.max_nodes = max_nodes
        self.time_limit = time_limit
        self.last_stats: Dict[str, object] = {}
        self.nodes_searched = 0
        self.pruned_nodes = 0
        self._ai_player = RED
        self._search_started = 0.0
        self._search_aborted = False

    @property
    def name(self) -> str:
        depth = self.depth if self.depth is not None else DEFAULT_DEPTH
        return f"Minimax(depth={depth})"

    def get_move(self, game: XiangqiGame) -> Optional[Move]:
        """Return a legal Xiangqi move without modifying the supplied position."""
        moves = game.get_valid_moves()
        if game.is_terminal() or not moves:
            self.last_stats = self._make_stats(0, 0, 0.0, None, [])
            return None

        started = time.perf_counter()
        self.nodes_searched = 0
        self.pruned_nodes = 0
        self._search_started = started
        self._search_aborted = False
        self._ai_player = game.current_player
        search_depth = self.depth if self.depth is not None else DEFAULT_DEPTH
        ordered = self._order_moves(game, moves, self._ai_player)
        best_move = ordered[0]
        best_score = -INFINITY
        alpha, beta = -INFINITY, INFINITY

        for move in ordered:
            child = game.copy()
            if not child.make_move(move):
                continue
            score = self._search(
                child,
                search_depth - 1,
                alpha,
                beta,
                self.pruning_enabled,
            )
            if score > best_score:
                best_score = score
                best_move = move
            if self.pruning_enabled:
                alpha = max(alpha, best_score)
            if self._search_aborted:
                break

        elapsed = time.perf_counter() - started
        warnings = ["Search limit reached."] if self._search_aborted else []
        self.last_stats = self._make_stats(
            self.nodes_searched,
            self.pruned_nodes,
            elapsed,
            best_move,
            warnings,
        )
        return best_move

    def _search(
        self,
        game: XiangqiGame,
        depth: int,
        alpha: float,
        beta: float,
        pruning: bool,
    ) -> float:
        self.nodes_searched += 1
        if self.max_nodes is not None and self.nodes_searched > self.max_nodes:
            self._search_aborted = True
        if (
            self.time_limit is not None
            and time.perf_counter() - self._search_started >= self.time_limit
        ):
            self._search_aborted = True
        if self._search_aborted:
            return self.evaluate(game)

        result = game.get_result()
        if result is not None:
            return self._terminal_score(result, depth, self._ai_player)

        moves = game.get_valid_moves()
        if not moves:
            return self._terminal_score(
                -game.current_player, depth, self._ai_player
            )
        if depth <= 0:
            return self.evaluate(game)

        maximizing = game.current_player == self._ai_player
        ordered = self._order_moves(game, moves, game.current_player)
        value = -INFINITY if maximizing else INFINITY

        for move in ordered:
            child = game.copy()
            if not child.make_move(move):
                continue
            score = self._search(child, depth - 1, alpha, beta, pruning)
            if maximizing:
                value = max(value, score)
                alpha = max(alpha, value)
            else:
                value = min(value, score)
                beta = min(beta, value)
            if pruning and beta <= alpha:
                self.pruned_nodes += 1
                break
            if self._search_aborted:
                break
        return value

    def evaluate(self, game: XiangqiGame) -> int:
        return game.evaluate_position(self._ai_player)

    @staticmethod
    def _terminal_score(result: int, depth: int, ai_player: int) -> int:
        if result == ai_player:
            return WIN_SCORE + depth
        if result == -ai_player:
            return -WIN_SCORE - depth
        return 0

    @staticmethod
    def _order_moves(
        game: XiangqiGame, moves: List[Move], player: int
    ) -> List[Move]:
        return sorted(
            moves,
            key=lambda move: (
                -game.score_move(move, player),
                move[2],
                move[3],
            ),
        )

    def minimax(
        self,
        game: XiangqiGame,
        depth: int,
        alpha: float = -INFINITY,
        beta: float = INFINITY,
        maximizing: Optional[bool] = None,
    ) -> float:
        return self._run_search(game, depth, alpha, beta, maximizing, pruning=False)

    def alpha_beta(
        self,
        game: XiangqiGame,
        depth: int,
        alpha: float = -INFINITY,
        beta: float = INFINITY,
        maximizing: Optional[bool] = None,
    ) -> float:
        return self._run_search(game, depth, alpha, beta, maximizing, pruning=True)

    def _run_search(
        self,
        game: XiangqiGame,
        depth: int,
        alpha: float,
        beta: float,
        maximizing: Optional[bool],
        pruning: bool,
    ) -> float:
        if depth < 0:
            raise ValueError("depth must be >= 0.")
        self._ai_player = (
            game.current_player
            if maximizing is None or maximizing
            else -game.current_player
        )
        self._search_started = time.perf_counter()
        self.nodes_searched = 0
        self.pruned_nodes = 0
        self._search_aborted = False
        return self._search(game, depth, alpha, beta, pruning)

    def alphabeta(self, *args, **kwargs) -> float:
        return self.alpha_beta(*args, **kwargs)

    def _alphabeta(self, *args, **kwargs) -> float:
        return self.alpha_beta(*args, **kwargs)

    def _minimax(self, *args, **kwargs) -> float:
        return self.minimax(*args, **kwargs)

    def _make_stats(
        self,
        nodes: int,
        pruned: int,
        time_s: float,
        best_move: Optional[Move],
        warnings: List[str],
    ) -> Dict[str, object]:
        return {
            "nodes": nodes,
            "nodes_searched": nodes,
            "pruned": pruned,
            "pruned_nodes": pruned,
            "time_s": time_s,
            "depth": self.depth if self.depth is not None else DEFAULT_DEPTH,
            "alpha_beta": self.pruning_enabled,
            "best_move": best_move,
            "warnings": warnings,
        }
