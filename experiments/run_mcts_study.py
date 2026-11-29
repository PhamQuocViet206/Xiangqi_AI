"""Reproducible MCTS UCT and rollout-policy experiments for Xiangqi."""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xiangqi.constants import BLACK, RED
from xiangqi.game import XiangqiGame
from xiangqi.mcts import MCTSAgent
from xiangqi.rollout import RolloutPolicy, heuristic_rollout, random_rollout

C_VALUES = (0.5, 1.0, 1.4, 2.0)
ITERATION_VALUES = (10, 25, 50, 100)
ROLLOUT_ITERATIONS = 50
BASE_SEED = 206
DEFAULT_RESULTS_DIR = ROOT / "experiments" / "results"

CSV_FIELDS = (
    "experiment",
    "c",
    "iterations",
    "rollout_policy",
    "final_policy",
    "opponent",
    "pairs",
    "games",
    "wins",
    "draws",
    "losses",
    "win_rate",
    "score_rate",
    "avg_plies",
    "avg_seconds",
    "seed",
    "win_rate_delta_vs_random",
    "score_rate_delta_vs_random",
)


def _play_game(
    ai_side: int,
    iterations: int,
    uct_c: float,
    rollout_policy: RolloutPolicy,
    game_seed: int,
) -> Dict[str, object]:
    random.seed(game_seed)
    game = XiangqiGame()
    agent = MCTSAgent(
        iterations=iterations,
        uct_c=uct_c,
        rollout_policy=rollout_policy,
        final_policy="max_n",
        seed=game_seed + 1,
    )
    started = time.perf_counter()

    while not game.is_terminal():
        if game.current_player == ai_side:
            move = agent.get_move(game)
        else:
            move = random_rollout(game)
        if move is None:
            raise RuntimeError("A non-terminal game returned no legal move.")
        if not game.make_move(move):
            raise RuntimeError(f"An agent returned an illegal move: {move!r}.")

    result = game.get_result()
    if result == ai_side:
        outcome = "win"
    elif result == -ai_side:
        outcome = "loss"
    else:
        outcome = "draw"

    return {
        "outcome": outcome,
        "plies": game.moves_count,
        "seconds": time.perf_counter() - started,
    }


def _run_config(
    *,
    experiment: str,
    uct_c: float,
    iterations: int,
    rollout_name: str,
    rollout_policy: RolloutPolicy,
    pairs: int,
    seed: int,
) -> Dict[str, object]:
    outcomes: List[str] = []
    plies: List[int] = []
    elapsed: List[float] = []

    for pair_index in range(pairs):
        for side_index, side in enumerate((RED, BLACK)):
            game_seed = seed + pair_index * 10_000 + side_index * 1_000
            result = _play_game(
                side,
                iterations,
                uct_c,
                rollout_policy,
                game_seed,
            )
            outcomes.append(str(result["outcome"]))
            plies.append(int(result["plies"]))
            elapsed.append(float(result["seconds"]))

    wins = outcomes.count("win")
    draws = outcomes.count("draw")
    losses = outcomes.count("loss")
    games = len(outcomes)
    score_rate = (wins + 0.5 * draws) / games
    return {
        "experiment": experiment,
        "c": uct_c,
        "iterations": iterations,
        "rollout_policy": rollout_name,
        "final_policy": "max_n",
        "opponent": "random_legal",
        "pairs": pairs,
        "games": games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": round(wins / games, 6),
        "score_rate": round(score_rate, 6),
        "avg_plies": round(sum(plies) / games, 2),
        "avg_seconds": round(sum(elapsed) / games, 3),
        "seed": seed,
        "win_rate_delta_vs_random": "",
        "score_rate_delta_vs_random": "",
    }


def _write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def run_c_sweep(
    *,
    pairs: int = 1,
    iterations: Iterable[int] = ITERATION_VALUES,
    c_values: Iterable[float] = C_VALUES,
    seed: int = BASE_SEED,
    output_path: Path = DEFAULT_RESULTS_DIR / "uct_c_sweep.csv",
) -> List[Dict[str, object]]:
    """Run the UCT-c sweep with random rollouts and color-swapped game pairs."""
    rows: List[Dict[str, object]] = []
    config_index = 0
    for uct_c in c_values:
        for iteration_count in iterations:
            config_seed = seed + config_index * 100_000
            row = _run_config(
                experiment="uct_c_sweep",
                uct_c=uct_c,
                iterations=iteration_count,
                rollout_name="random",
                rollout_policy=random_rollout,
                pairs=pairs,
                seed=config_seed,
            )
            rows.append(row)
            _write_csv(output_path, rows)
            print(
                f"c={uct_c:g}, iterations={iteration_count}: "
                f"{row['wins']}W/{row['draws']}D/{row['losses']}L "
                f"({row['avg_seconds']} s/game)"
            )
            config_index += 1
    return rows


def run_rollout_comparison(
    c_sweep_rows: Sequence[Dict[str, object]],
    *,
    pairs: int = 1,
    iterations: int = ROLLOUT_ITERATIONS,
    uct_c: float = 1.4,
    seed: int = BASE_SEED + 9_000_000,
    output_path: Path = DEFAULT_RESULTS_DIR / "rollout_comparison.csv",
) -> List[Dict[str, object]]:
    """Compare heuristic rollouts to a matching random-rollout baseline."""
    baseline = next(
        (
            dict(row)
            for row in c_sweep_rows
            if float(row["c"]) == uct_c
            and int(row["iterations"]) == iterations
            and row["rollout_policy"] == "random"
        ),
        None,
    )
    if baseline is None:
        baseline = _run_config(
            experiment="rollout_comparison",
            uct_c=uct_c,
            iterations=iterations,
            rollout_name="random",
            rollout_policy=random_rollout,
            pairs=pairs,
            seed=seed,
        )
    baseline["experiment"] = "rollout_comparison"
    baseline["win_rate_delta_vs_random"] = 0.0
    baseline["score_rate_delta_vs_random"] = 0.0

    heuristic = _run_config(
        experiment="rollout_comparison",
        uct_c=uct_c,
        iterations=iterations,
        rollout_name="heuristic",
        rollout_policy=heuristic_rollout,
        pairs=pairs,
        seed=seed + 1_000_000,
    )
    heuristic["win_rate_delta_vs_random"] = round(
        float(heuristic["win_rate"]) - float(baseline["win_rate"]), 6
    )
    heuristic["score_rate_delta_vs_random"] = round(
        float(heuristic["score_rate"]) - float(baseline["score_rate"]), 6
    )
    rows = [baseline, heuristic]
    _write_csv(output_path, rows)
    for row in rows:
        print(
            f"rollout={row['rollout_policy']}, c={uct_c:g}, "
            f"iterations={iterations}: "
            f"{row['wins']}W/{row['draws']}D/{row['losses']}L"
        )
    return rows


def run_study(
    *,
    pairs: int = 1,
    iterations: Iterable[int] = ITERATION_VALUES,
    c_values: Iterable[float] = C_VALUES,
    seed: int = BASE_SEED,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> None:
    c_rows = run_c_sweep(
        pairs=pairs,
        iterations=iterations,
        c_values=c_values,
        seed=seed,
        output_path=results_dir / "uct_c_sweep.csv",
    )
    run_rollout_comparison(
        c_rows,
        pairs=pairs,
        seed=seed + 9_000_000,
        output_path=results_dir / "rollout_comparison.csv",
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=1)
    parser.add_argument("--iterations", type=int, nargs="+", default=ITERATION_VALUES)
    parser.add_argument("--c-values", type=float, nargs="+", default=C_VALUES)
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be at least 1")
    if any(value < 1 for value in args.iterations):
        parser.error("all iteration counts must be at least 1")
    if any(value < 0 for value in args.c_values):
        parser.error("all c values must be non-negative")
    return args


def main() -> None:
    args = _parse_args()
    run_study(
        pairs=args.pairs,
        iterations=args.iterations,
        c_values=args.c_values,
        seed=args.seed,
        results_dir=args.results_dir,
    )


if __name__ == "__main__":
    main()
