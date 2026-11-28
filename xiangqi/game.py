"""Game state implementations used by the search algorithms and GUI."""

from __future__ import annotations

from typing import List, Optional, Tuple

try:
    from .constants import BLACK, EMPTY, RED
except ImportError:  # pragma: no cover
    from constants import BLACK, EMPTY, RED

Move = Tuple[int, int, int, int]

# Xiangqi pieces are signed: positive pieces belong to Red, negative to Black.
KING = 1
ADVISOR = 2
ELEPHANT = 3
HORSE = 4
ROOK = 5
CANNON = 6
SOLDIER = 7

PIECE_VALUES = {
    KING: 100_000,
    ADVISOR: 120,
    ELEPHANT: 120,
    HORSE: 300,
    ROOK: 600,
    CANNON: 300,
    SOLDIER: 70,
}


class XiangqiGame:
    """Rules-complete Xiangqi position with legal move and check validation."""

    board_rows = 10
    board_cols = 9
    max_plies = 120

    def __init__(self):
        self.board = [[EMPTY for _ in range(self.board_cols)] for _ in range(self.board_rows)]
        self._setup_board()
        self.current_player = RED
        self.moves_count = 0
        self.winner: Optional[int] = None

    def _setup_board(self) -> None:
        back_rank = (ROOK, HORSE, ELEPHANT, ADVISOR, KING, ADVISOR, ELEPHANT, HORSE, ROOK)
        self.board[0] = [-piece for piece in back_rank]
        self.board[9] = list(back_rank)
        self.board[2][1] = self.board[2][7] = -CANNON
        self.board[7][1] = self.board[7][7] = CANNON
        for col in (0, 2, 4, 6, 8):
            self.board[3][col] = -SOLDIER
            self.board[6][col] = SOLDIER

    def is_inside_board(self, row: int, col: int) -> bool:
        return 0 <= row < self.board_rows and 0 <= col < self.board_cols

    @staticmethod
    def _side(piece: int) -> int:
        return RED if piece > 0 else BLACK

    @staticmethod
    def _in_palace(row: int, col: int, side: int) -> bool:
        return 3 <= col <= 5 and (7 <= row <= 9 if side == RED else 0 <= row <= 2)

    @staticmethod
    def _crossed_river(row: int, side: int) -> bool:
        return row <= 4 if side == RED else row >= 5

    def _find_king(self, side: int) -> Optional[Tuple[int, int]]:
        target = side * KING
        for row, line in enumerate(self.board):
            for col, piece in enumerate(line):
                if piece == target:
                    return row, col
        return None

    def _path_clear(self, source: Tuple[int, int], target: Tuple[int, int]) -> int:
        r1, c1 = source
        r2, c2 = target
        if r1 != r2 and c1 != c2:
            return -1
        dr = 0 if r1 == r2 else (1 if r2 > r1 else -1)
        dc = 0 if c1 == c2 else (1 if c2 > c1 else -1)
        row, col = r1 + dr, c1 + dc
        blockers = 0
        while (row, col) != (r2, c2):
            blockers += self.board[row][col] != EMPTY
            row += dr
            col += dc
        return blockers

    def _attacks(self, source: Tuple[int, int], target: Tuple[int, int]) -> bool:
        r, c = source
        tr, tc = target
        piece = self.board[r][c]
        side, kind = self._side(piece), abs(piece)
        dr, dc = tr - r, tc - c
        if kind == ROOK:
            return self._path_clear(source, target) == 0
        if kind == CANNON:
            return self._path_clear(source, target) == 1
        if kind == HORSE:
            if (abs(dr), abs(dc)) not in ((2, 1), (1, 2)):
                return False
            leg = (r + (1 if dr > 0 else -1), c) if abs(dr) == 2 else (r, c + (1 if dc > 0 else -1))
            return self.board[leg[0]][leg[1]] == EMPTY
        if kind == ELEPHANT:
            if abs(dr) != 2 or abs(dc) != 2:
                return False
            eye = (r + dr // 2, c + dc // 2)
            return (
                self.board[eye[0]][eye[1]] == EMPTY
                and (tr >= 5 if side == RED else tr <= 4)
            )
        if kind == ADVISOR:
            return abs(dr) == 1 and abs(dc) == 1 and self._in_palace(tr, tc, side)
        if kind == KING:
            if abs(dr) + abs(dc) == 1 and self._in_palace(tr, tc, side):
                return True
            return dc == 0 and self._path_clear(source, target) == 0
        if kind == SOLDIER:
            forward = -1 if side == RED else 1
            if (dr, dc) == (forward, 0):
                return True
            return self._crossed_river(r, side) and dr == 0 and abs(dc) == 1
        return False

    def is_in_check(self, side: int) -> bool:
        king = self._find_king(side)
        if king is None:
            return True
        for row, line in enumerate(self.board):
            for col, piece in enumerate(line):
                if piece and self._side(piece) != side and self._attacks((row, col), king):
                    return True
        return False

    def _pseudo_moves(self, side: int) -> List[Move]:
        moves: List[Move] = []
        for row, line in enumerate(self.board):
            for col, piece in enumerate(line):
                if not piece or self._side(piece) != side:
                    continue
                kind = abs(piece)
                targets: List[Tuple[int, int]] = []
                if kind in (ROOK, CANNON):
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        tr, tc = row + dr, col + dc
                        while self.is_inside_board(tr, tc):
                            targets.append((tr, tc))
                            if self.board[tr][tc] != EMPTY and kind == ROOK:
                                break
                            tr += dr
                            tc += dc
                elif kind == HORSE:
                    for dr, dc in (
                        (2, 1), (2, -1), (-2, 1), (-2, -1),
                        (1, 2), (1, -2), (-1, 2), (-1, -2),
                    ):
                        targets.append((row + dr, col + dc))
                elif kind == ELEPHANT:
                    targets.extend(
                        (row + dr, col + dc)
                        for dr in (-2, 2)
                        for dc in (-2, 2)
                    )
                elif kind == ADVISOR:
                    targets.extend(
                        (row + dr, col + dc)
                        for dr in (-1, 1)
                        for dc in (-1, 1)
                    )
                elif kind == KING:
                    targets.extend(
                        (row + dr, col + dc)
                        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                    )
                elif kind == SOLDIER:
                    forward = -1 if side == RED else 1
                    targets.append((row + forward, col))
                    if self._crossed_river(row, side):
                        targets.extend(((row, col - 1), (row, col + 1)))

                for tr, tc in targets:
                    if not self.is_inside_board(tr, tc):
                        continue
                    target = self.board[tr][tc]
                    if target and (self._side(target) == side or abs(target) == KING):
                        continue
                    if kind == CANNON:
                        blockers = self._path_clear((row, col), (tr, tc))
                        can_move = blockers == (1 if target else 0)
                    else:
                        can_move = self._attacks((row, col), (tr, tc))
                    if can_move:
                        moves.append((row, col, tr, tc))
        return moves

    def get_valid_moves(self) -> List[Move]:
        if self.is_terminal():
            return []
        return self.get_legal_moves(self.current_player)

    def get_legal_moves(self, side: int) -> List[Move]:
        if self._find_king(side) is None:
            return []
        legal: List[Move] = []
        for move in self._pseudo_moves(side):
            fr, fc, tr, tc = move
            moving, captured = self.board[fr][fc], self.board[tr][tc]
            self.board[tr][tc], self.board[fr][fc] = moving, EMPTY
            safe = not self.is_in_check(side)
            self.board[fr][fc], self.board[tr][tc] = moving, captured
            if safe:
                legal.append(move)
        return legal

    def _apply_unchecked(self, move: Move, side: int) -> int:
        fr, fc, tr, tc = move
        captured = self.board[tr][tc]
        self.board[tr][tc] = self.board[fr][fc]
        self.board[fr][fc] = EMPTY
        self.current_player = -side
        self.moves_count += 1
        return captured

    def make_move(self, move: Move, player: Optional[int] = None) -> bool:
        mover = self.current_player if player is None else player
        if (
            len(move) != 4
            or self.is_terminal()
            or mover != self.current_player
            or move not in self.get_legal_moves(mover)
        ):
            return False
        captured = self._apply_unchecked(move, mover)
        if abs(captured) == KING:
            self.winner = mover
        elif self.moves_count >= self.max_plies:
            self.winner = EMPTY
        elif not self.get_legal_moves(self.current_player):
            self.winner = mover
        return True

    def get_result(self) -> Optional[int]:
        if self.moves_count >= self.max_plies:
            return EMPTY
        return self.winner

    def is_terminal(self) -> bool:
        return self.winner is not None or self.moves_count >= self.max_plies

    def copy(self) -> "XiangqiGame":
        clone = XiangqiGame.__new__(XiangqiGame)
        clone.board = [line[:] for line in self.board]
        clone.current_player = self.current_player
        clone.moves_count = self.moves_count
        clone.winner = self.winner
        return clone

    def evaluate_position(self, perspective: int) -> int:
        if self.winner is not None:
            if self.winner == EMPTY:
                return 0
            return 1_000_000 if self.winner == perspective else -1_000_000
        score = 0
        for row, line in enumerate(self.board):
            for col, piece in enumerate(line):
                if not piece:
                    continue
                side = self._side(piece)
                kind = abs(piece)
                value = PIECE_VALUES[kind]
                if kind == SOLDIER:
                    advance = 6 - row if side == RED else row - 3
                    value += max(0, advance) * 8
                    if self._crossed_river(row, side):
                        value += 30
                sign = 1 if side == perspective else -1
                score += sign * value
        if self.is_in_check(-perspective):
            score += 35
        if self.is_in_check(perspective):
            score -= 45
        return score

    def score_move(self, move: Move, side: int) -> int:
        fr, fc, tr, tc = move
        moving = self.board[fr][fc]
        captured = self.board[tr][tc]
        score = PIECE_VALUES.get(abs(captured), 0) * 10
        score -= PIECE_VALUES.get(abs(moving), 0) // 20
        score += (4 - abs(4 - tc)) * 2
        if abs(moving) == SOLDIER:
            score += (6 - tr if side == RED else tr - 3) * 3
        return score

    def is_winning_move(self, move: Move, side: int) -> bool:
        """Detect a one-move checkmate for MCTS tactical move prioritization."""
        if move not in self.get_legal_moves(side):
            return False
        clone = self.copy()
        clone.current_player = side
        clone._apply_unchecked(move, side)
        return not clone.get_legal_moves(-side)
