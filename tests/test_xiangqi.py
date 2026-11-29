import unittest

from xiangqi.constants import BLACK, RED
from xiangqi.game import CANNON, HORSE, KING, ROOK, SOLDIER, XiangqiGame
from xiangqi.mcts import MCTSAgent
from xiangqi.minimax import MinimaxAI
from xiangqi.rollout import _score_with_reply_lookahead, heuristic_rollout


class XiangqiRulesTests(unittest.TestCase):
    def empty_position(self):
        game = XiangqiGame()
        game.board = [[0 for _ in range(9)] for _ in range(10)]
        game.board[9][4] = KING
        game.board[0][3] = -KING
        game.current_player = RED
        game.moves_count = 0
        game.winner = None
        return game

    def test_initial_position_has_legal_red_moves_and_is_not_in_check(self):
        game = XiangqiGame()
        moves = game.get_valid_moves()

        self.assertTrue(moves)
        self.assertFalse(game.is_in_check(RED))
        self.assertTrue(all(game.board[move[0]][move[1]] > 0 for move in moves))
        self.assertTrue(all(len(move) == 4 for move in moves))

    def test_horse_leg_blocks_knight_move(self):
        game = self.empty_position()
        game.board[9][1] = HORSE
        game.board[8][1] = SOLDIER

        moves = game.get_valid_moves()

        self.assertNotIn((9, 1, 7, 0), moves)
        self.assertNotIn((9, 1, 7, 2), moves)
        self.assertIn((9, 1, 8, 3), moves)

    def test_cannon_capture_requires_exactly_one_screen(self):
        game = self.empty_position()
        game.board[7][0] = CANNON
        game.board[4][0] = -SOLDIER
        self.assertNotIn((7, 0, 4, 0), game.get_valid_moves())

        game.board[5][0] = SOLDIER
        self.assertIn((7, 0, 4, 0), game.get_valid_moves())

    def test_generals_may_not_face_each_other(self):
        game = self.empty_position()
        game.board[0][3] = 0
        game.board[0][4] = -KING
        game.board[9][1] = HORSE

        self.assertTrue(game.is_in_check(RED))
        self.assertNotIn((9, 1, 7, 0), game.get_valid_moves())

    def test_move_updates_turn_and_undo_snapshot_is_independent(self):
        game = XiangqiGame()
        before = game.copy()
        move = game.get_valid_moves()[0]

        self.assertTrue(game.make_move(move))
        self.assertEqual(game.current_player, BLACK)
        self.assertEqual(before.moves_count, 0)
        self.assertNotEqual(game.board, before.board)

    def test_move_limit_is_a_draw(self):
        game = XiangqiGame()
        game.moves_count = game.max_plies

        self.assertTrue(game.is_terminal())
        self.assertEqual(game.get_result(), 0)
        self.assertEqual(game.get_valid_moves(), [])

    def test_heuristic_rollout_accounts_for_an_immediate_capture_reply(self):
        game = self.empty_position()
        game.board[6][2] = ROOK
        game.board[4][0] = -ROOK
        original_board = [row[:] for row in game.board]
        exposed_move = (6, 2, 4, 2)
        safe_move = (6, 2, 5, 2)

        self.assertIn(exposed_move, game.get_valid_moves())
        self.assertIn(safe_move, game.get_valid_moves())
        self.assertLess(
            _score_with_reply_lookahead(game, exposed_move, RED),
            _score_with_reply_lookahead(game, safe_move, RED),
        )
        self.assertEqual(game.board, original_board)

    def test_terminal_score_is_relative_to_ai_player(self):
        for ai_player, opponent in ((RED, BLACK), (BLACK, RED)):
            with self.subTest(ai_player=ai_player):
                self.assertGreater(
                    MinimaxAI._terminal_score(ai_player, 1, ai_player), 0
                )
                self.assertLess(
                    MinimaxAI._terminal_score(opponent, 1, ai_player), 0
                )
                self.assertEqual(MinimaxAI._terminal_score(0, 1, ai_player), 0)

    def test_existing_search_algorithms_return_legal_xiangqi_moves(self):
        game = XiangqiGame()
        agents = (
            MinimaxAI(depth=1),
            MCTSAgent(iterations=1, rollout_policy=heuristic_rollout),
        )

        for agent in agents:
            with self.subTest(agent=agent.name):
                move = agent.get_move(game)
                self.assertIn(move, game.get_valid_moves())


if __name__ == "__main__":
    unittest.main()
