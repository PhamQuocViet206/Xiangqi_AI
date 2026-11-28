"""Tkinter desktop interface for human and AI Xiangqi games."""

from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Dict, List, Optional, Tuple

try:
    from .ai_controller import AIController
    from .constants import BLACK, EMPTY, RED
    from .game import (
        ADVISOR,
        CANNON,
        ELEPHANT,
        HORSE,
        KING,
        ROOK,
        SOLDIER,
        XiangqiGame,
    )
except ImportError:  # pragma: no cover
    from ai_controller import AIController
    from constants import BLACK, EMPTY, RED
    from game import ADVISOR, CANNON, ELEPHANT, HORSE, KING, ROOK, SOLDIER, XiangqiGame

Move = Tuple[int, int, int, int]
Position = Tuple[XiangqiGame, Optional[Move], List[Tuple[Move, int]]]

COLOR_BG = "#f8fafc"
COLOR_PANEL = "#ffffff"
COLOR_BORDER = "#e2e8f0"
COLOR_TEXT = "#0f172a"
COLOR_MUTED = "#64748b"
COLOR_BOARD = "#f5dfb4"
COLOR_GRID = "#775a38"
COLOR_RED = "#c62828"
COLOR_BLACK = "#252525"
FONT = "Segoe UI"

PIECE_NAMES = {
    RED: {
        KING: "帥",
        ADVISOR: "仕",
        ELEPHANT: "相",
        HORSE: "傌",
        ROOK: "俥",
        CANNON: "炮",
        SOLDIER: "兵",
    },
    BLACK: {
        KING: "將",
        ADVISOR: "士",
        ELEPHANT: "象",
        HORSE: "馬",
        ROOK: "車",
        CANNON: "砲",
        SOLDIER: "卒",
    },
}

SIDE_NAMES = {RED: "Đỏ", BLACK: "Đen"}
ALGORITHMS = {"Minimax": "minimax", "MCTS": "mcts", "Ngẫu nhiên": "random"}
MODES = ("Hai người", "Người vs AI", "AI vs AI")


class XiangqiApp:
    """Responsive Xiangqi board, controls, match history, and AI integration."""

    def __init__(self, root: Optional[tk.Tk] = None):
        self.root = root if root is not None else tk.Tk()
        self.root.title("Cờ Tướng")
        self.root.geometry("1220x850")
        self.root.minsize(1000, 760)
        self.root.configure(bg=COLOR_BG)

        self.game = XiangqiGame()
        self.selected: Optional[Tuple[int, int]] = None
        self.hovered: Optional[Tuple[int, int]] = None
        self.last_move: Optional[Move] = None
        self.starting_side = RED
        self.move_log: List[Tuple[Move, int]] = []
        self.history: List[Position] = []
        self.flipped = False

        self.mode_var = tk.StringVar(value="Người vs AI")
        self.first_side_var = tk.StringVar(value="Đỏ")
        self.ai_side_var = tk.StringVar(value="Đen")
        self.ai_algorithm_var: Dict[int, tk.StringVar] = {
            RED: tk.StringVar(value="Minimax"),
            BLACK: tk.StringVar(value="MCTS"),
        }
        self.ai_settings: Dict[int, Dict[str, tk.Variable]] = {
            side: {
                "depth": tk.StringVar(value="2"),
                "nodes": tk.StringVar(value="40000"),
                "time": tk.StringVar(value="2.0"),
                "alpha_beta": tk.BooleanVar(value=True),
                "iterations": tk.StringVar(value="100"),
                "uct": tk.StringVar(value="1.4"),
                "rollout": tk.StringVar(value="heuristic"),
            }
            for side in (RED, BLACK)
        }
        self.advanced_open: Dict[int, bool] = {RED: False, BLACK: False}
        self.batch_games_var = tk.StringVar(value="10")

        self.status_var = tk.StringVar(value="")
        self.turn_var = tk.StringVar(value="")
        self.move_count_var = tk.StringVar(value="")
        self.stats_var = tk.StringVar(value="Chưa có ván AI nào.")
        self.batch_result_var = tk.StringVar(value="Chưa chạy loạt đấu.")

        self.ai_busy = False
        self.ai_token = 0
        self.ai_results: queue.Queue = queue.Queue()
        self.ai_poll_callback = None
        self.ai_poll_running = True
        self.batch_active = False
        self.batch_target = 0
        self.batch_completed = 0
        self.batch_wins = {RED: 0, BLACK: 0, EMPTY: 0}
        self.ai_move_times: Dict[int, List[float]] = {RED: [], BLACK: []}
        self._batch_callback = None

        self._configure_styles()
        self._build_layout()
        self._start_new_position(reset_stats=True)
        self.root.bind("<Destroy>", self._on_root_destroy)
        self._schedule_ai_poll()

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Clean.TCombobox",
            fieldbackground=COLOR_PANEL,
            background=COLOR_PANEL,
            foreground=COLOR_TEXT,
            bordercolor=COLOR_BORDER,
            padding=4,
            font=(FONT, 9),
        )
        style.map(
            "Clean.TCombobox",
            fieldbackground=[("readonly", COLOR_PANEL)],
            selectbackground=[("readonly", COLOR_PANEL)],
            selectforeground=[("readonly", COLOR_TEXT)],
        )
        style.configure(
            "Clean.TEntry",
            fieldbackground=COLOR_PANEL,
            foreground=COLOR_TEXT,
            bordercolor=COLOR_BORDER,
            padding=4,
            font=(FONT, 9),
        )

    def _build_layout(self) -> None:
        container = tk.Frame(self.root, bg=COLOR_BG, padx=18, pady=14)
        container.pack(fill=tk.BOTH, expand=True)

        board_panel = tk.Frame(
            container,
            bg=COLOR_PANEL,
            highlightbackground=COLOR_BORDER,
            highlightthickness=1,
            padx=10,
            pady=10,
        )
        board_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.margin = 42
        self.cell_size = 69
        self.canvas = tk.Canvas(
            board_panel,
            width=2 * self.margin + 8 * self.cell_size + 30,
            height=2 * self.margin + 9 * self.cell_size + 34,
            bg=COLOR_BOARD,
            highlightthickness=0,
            cursor="hand2",
        )
        self.canvas.pack(expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<Leave>", self._on_canvas_leave)

        sidebar_outer = tk.Frame(container, bg=COLOR_BG, width=365)
        sidebar_outer.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(14, 0))
        sidebar_outer.pack_propagate(False)
        self.sidebar_canvas = tk.Canvas(
            sidebar_outer, bg=COLOR_BG, highlightthickness=0, bd=0
        )
        scrollbar = ttk.Scrollbar(
            sidebar_outer, orient="vertical", command=self.sidebar_canvas.yview
        )
        self.sidebar_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, padx=(5, 0))
        self.sidebar_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sidebar = tk.Frame(self.sidebar_canvas, bg=COLOR_BG, padx=1)
        self.sidebar_window = self.sidebar_canvas.create_window(
            (0, 0), window=sidebar, anchor="nw"
        )
        sidebar.bind(
            "<Configure>",
            lambda _event: self.sidebar_canvas.configure(
                scrollregion=self.sidebar_canvas.bbox("all")
            ),
        )
        self.sidebar_canvas.bind(
            "<Configure>",
            lambda event: self.sidebar_canvas.itemconfigure(
                self.sidebar_window, width=event.width
            ),
        )
        self.root.bind_all("<MouseWheel>", self._on_mousewheel)

        self._build_header(sidebar)
        self._build_status_card(sidebar)
        self._build_settings_card(sidebar)
        self._build_action_card(sidebar)
        self._build_stats_card(sidebar)
        self._build_history_card(sidebar)
        self._refresh_settings()

    @staticmethod
    def _card(parent: tk.Widget, pady: Tuple[int, int] = (0, 9)) -> tk.Frame:
        frame = tk.Frame(
            parent,
            bg=COLOR_PANEL,
            highlightbackground=COLOR_BORDER,
            highlightthickness=1,
            padx=13,
            pady=10,
        )
        frame.pack(fill=tk.X, pady=pady)
        return frame

    @staticmethod
    def _label(
        parent: tk.Widget, text: str, *, muted: bool = True, bold: bool = True
    ) -> tk.Label:
        label = tk.Label(
            parent,
            text=text,
            font=(FONT, 9, "bold" if bold else "normal"),
            fg=COLOR_MUTED if muted else COLOR_TEXT,
            bg=parent.cget("bg"),
            anchor="w",
        )
        return label

    def _build_header(self, parent: tk.Widget) -> None:
        header = tk.Frame(parent, bg=COLOR_BG)
        header.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            header,
            text="CỜ TƯỚNG",
            font=(FONT, 17, "bold"),
            fg=COLOR_TEXT,
            bg=COLOR_BG,
        ).pack(side=tk.LEFT)
        tk.Label(
            header,
            text="Bàn cờ 9 × 10",
            font=(FONT, 9),
            fg=COLOR_MUTED,
            bg=COLOR_BG,
        ).pack(side=tk.RIGHT, anchor="s", pady=(0, 3))

    def _build_status_card(self, parent: tk.Widget) -> None:
        card = self._card(parent)
        row = tk.Frame(card, bg=COLOR_PANEL)
        row.pack(fill=tk.X)
        self.turn_badge = tk.Label(
            row,
            text="帥",
            font=("Microsoft YaHei", 12, "bold"),
            fg="white",
            bg=COLOR_RED,
            width=3,
            pady=4,
        )
        self.turn_badge.pack(side=tk.LEFT, padx=(0, 9))
        text_col = tk.Frame(row, bg=COLOR_PANEL)
        text_col.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Label(
            text_col,
            textvariable=self.turn_var,
            font=(FONT, 11, "bold"),
            fg=COLOR_TEXT,
            bg=COLOR_PANEL,
            anchor="w",
        ).pack(fill=tk.X)
        tk.Label(
            text_col,
            textvariable=self.status_var,
            font=(FONT, 9),
            fg=COLOR_MUTED,
            bg=COLOR_PANEL,
            anchor="w",
            justify=tk.LEFT,
            wraplength=225,
        ).pack(fill=tk.X, pady=(2, 0))
        tk.Label(
            row,
            textvariable=self.move_count_var,
            font=(FONT, 8, "bold"),
            fg=COLOR_MUTED,
            bg="#f1f5f9",
            padx=7,
            pady=4,
        ).pack(side=tk.RIGHT, anchor="n")

    def _build_settings_card(self, parent: tk.Widget) -> None:
        card = self._card(parent)
        self._label(card, "Chế độ chơi").pack(anchor="w", pady=(0, 3))
        self.mode_combo = ttk.Combobox(
            card,
            textvariable=self.mode_var,
            values=MODES,
            state="readonly",
            style="Clean.TCombobox",
        )
        self.mode_combo.pack(fill=tk.X, pady=(0, 8))
        self.mode_combo.bind("<<ComboboxSelected>>", self._on_mode_changed)
        self.dynamic_settings = tk.Frame(card, bg=COLOR_PANEL)
        self.dynamic_settings.pack(fill=tk.X)

    def _build_action_card(self, parent: tk.Widget) -> None:
        card = self._card(parent)
        self._button(
            card,
            "＋  Ván mới",
            self.new_game,
            bg="#2563eb",
            fg="white",
            bold=True,
        ).pack(fill=tk.X, pady=(0, 6))
        row = tk.Frame(card, bg=COLOR_PANEL)
        row.pack(fill=tk.X)
        self._button(row, "↶  Hoàn tác", self.undo_move).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3)
        )
        self._button(row, "⇄  Lật bàn", self.flip_board).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0)
        )

    def _build_stats_card(self, parent: tk.Widget) -> None:
        self.stats_card = self._card(parent)
        self._label(self.stats_card, "Kết quả & hiệu năng AI").pack(
            anchor="w", pady=(0, 7)
        )
        badges = tk.Frame(self.stats_card, bg=COLOR_PANEL)
        badges.pack(fill=tk.X, pady=(0, 6))
        self.red_badge = tk.Label(
            badges, text="Đỏ: 0", fg=COLOR_RED, bg="#fee2e2",
            font=(FONT, 8, "bold"), padx=7, pady=4,
        )
        self.red_badge.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        self.draw_badge = tk.Label(
            badges, text="Hòa: 0", fg=COLOR_MUTED, bg="#f1f5f9",
            font=(FONT, 8, "bold"), padx=7, pady=4,
        )
        self.draw_badge.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        self.black_badge = tk.Label(
            badges, text="Đen: 0", fg=COLOR_BLACK, bg="#e5e7eb",
            font=(FONT, 8, "bold"), padx=7, pady=4,
        )
        self.black_badge.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))
        tk.Label(
            self.stats_card,
            textvariable=self.stats_var,
            font=(FONT, 8),
            fg=COLOR_MUTED,
            bg=COLOR_PANEL,
            justify=tk.LEFT,
            wraplength=300,
            anchor="w",
        ).pack(fill=tk.X)
        tk.Label(
            self.stats_card,
            textvariable=self.batch_result_var,
            font=(FONT, 8),
            fg=COLOR_MUTED,
            bg=COLOR_PANEL,
            justify=tk.LEFT,
            wraplength=300,
            anchor="w",
        ).pack(fill=tk.X, pady=(4, 0))

    def _build_history_card(self, parent: tk.Widget) -> None:
        card = self._card(parent, pady=(0, 12))
        self._label(card, "Lịch sử nước đi").pack(anchor="w", pady=(0, 5))
        self.history_list = tk.Listbox(
            card,
            height=6,
            bg="#f8fafc",
            fg=COLOR_TEXT,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=COLOR_BORDER,
            font=(FONT, 9),
            activestyle="none",
        )
        self.history_list.pack(fill=tk.X)
        tk.Label(
            card,
            text="Chọn quân, sau đó chọn giao điểm hợp lệ được đánh dấu.",
            font=(FONT, 8),
            fg=COLOR_MUTED,
            bg=COLOR_PANEL,
            justify=tk.LEFT,
            wraplength=300,
        ).pack(anchor="w", pady=(7, 0))

    @staticmethod
    def _button(
        parent: tk.Widget,
        text: str,
        command,
        *,
        bg: str = "#f1f5f9",
        fg: str = COLOR_TEXT,
        bold: bool = False,
    ) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            font=(FONT, 9, "bold" if bold else "normal"),
            fg=fg,
            bg=bg,
            activeforeground=fg,
            activebackground=bg,
            relief=tk.FLAT,
            bd=0,
            cursor="hand2",
            pady=6,
        )

    def _refresh_settings(self) -> None:
        for widget in self.dynamic_settings.winfo_children():
            widget.destroy()
        mode = self.mode_var.get()

        if mode in MODES:
            self._label(self.dynamic_settings, "Bên đi trước").pack(
                anchor="w", pady=(0, 3)
            )
            combo = ttk.Combobox(
                self.dynamic_settings,
                textvariable=self.first_side_var,
                values=("Đỏ", "Đen"),
                state="readonly",
                style="Clean.TCombobox",
            )
            combo.pack(fill=tk.X, pady=(0, 7))
            combo.bind("<<ComboboxSelected>>", self._on_first_side_changed)

        if mode == "Người vs AI":
            self._label(self.dynamic_settings, "AI cầm quân").pack(
                anchor="w", pady=(0, 3)
            )
            combo = ttk.Combobox(
                self.dynamic_settings,
                textvariable=self.ai_side_var,
                values=("Đỏ", "Đen"),
                state="readonly",
                style="Clean.TCombobox",
            )
            combo.pack(fill=tk.X, pady=(0, 7))
            combo.bind("<<ComboboxSelected>>", self._on_ai_side_changed)
            side = self._side_from_name(self.ai_side_var.get())
            self._algorithm_selector(self.dynamic_settings, side, "Thuật toán AI")
            self._advanced_settings_button(self.dynamic_settings, side).pack(
                fill=tk.X, pady=(0, 3)
            )
            if self.advanced_open[side]:
                self._render_ai_settings(self.dynamic_settings, side)

        elif mode == "AI vs AI":
            self._algorithm_selector(self.dynamic_settings, RED, "Thuật toán quân Đỏ")
            self._algorithm_selector(self.dynamic_settings, BLACK, "Thuật toán quân Đen")
            row = tk.Frame(self.dynamic_settings, bg=COLOR_PANEL)
            row.pack(fill=tk.X, pady=(4, 2))
            self._advanced_settings_button(row, RED).pack(
                side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3)
            )
            self._advanced_settings_button(row, BLACK).pack(
                side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0)
            )
            for side in (RED, BLACK):
                if self.advanced_open[side]:
                    self._render_ai_settings(self.dynamic_settings, side)

            self._label(self.dynamic_settings, "Số ván đấu").pack(
                anchor="w", pady=(6, 3)
            )
            batch_row = tk.Frame(self.dynamic_settings, bg=COLOR_PANEL)
            batch_row.pack(fill=tk.X)
            ttk.Entry(
                batch_row, textvariable=self.batch_games_var, width=7,
                style="Clean.TEntry",
            ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
            self._button(
                batch_row, "▶ Bắt đầu", self.start_ai_matches,
                bg="#10b981", fg="white", bold=True,
            ).pack(side=tk.LEFT, padx=2)
            self._button(
                batch_row, "■ Dừng", self.stop_ai_matches,
                bg="#ef4444", fg="white",
            ).pack(side=tk.LEFT, padx=(2, 0))

        if mode == "AI vs AI":
            self.stats_card.pack(fill=tk.X, pady=(0, 9))
        else:
            self.stats_card.pack_forget()

    def _algorithm_selector(
        self, parent: tk.Widget, side: int, label: str
    ) -> None:
        self._label(parent, label).pack(anchor="w", pady=(0, 3))
        combo = ttk.Combobox(
            parent,
            textvariable=self.ai_algorithm_var[side],
            values=("Minimax", "MCTS", "Ngẫu nhiên"),
            state="readonly",
            style="Clean.TCombobox",
        )
        combo.pack(fill=tk.X, pady=(0, 6))
        combo.bind("<<ComboboxSelected>>", self._on_algorithm_changed)

    def _advanced_settings_button(self, parent: tk.Widget, side: int) -> tk.Button:
        algorithm = self.ai_algorithm_var[side].get()
        state = "disabled" if algorithm == "Ngẫu nhiên" else "normal"
        button = self._button(
            parent,
            f"⚙ {SIDE_NAMES[side]}: Cài đặt "
            f"{'▴' if self.advanced_open[side] else '▾'}",
            lambda side=side: self._toggle_advanced(side),
            bg=COLOR_PANEL,
            fg="#2563eb" if side == RED else "#0284c7",
        )
        button.configure(state=state)
        return button

    def _render_ai_settings(self, parent: tk.Widget, side: int) -> None:
        algorithm = self.ai_algorithm_var[side].get()
        settings = self.ai_settings[side]
        bg = "#fff1f2" if side == RED else "#f0f9ff"
        title = tk.Frame(
            parent, bg=bg, padx=8, pady=7,
            highlightbackground=COLOR_BORDER, highlightthickness=1,
        )
        title.pack(fill=tk.X, pady=(2, 6))
        tk.Label(
            title,
            text=f"{SIDE_NAMES[side]} · {algorithm}",
            font=(FONT, 8, "bold"),
            fg=COLOR_RED if side == RED else "#0369a1",
            bg=bg,
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 3))
        if algorithm == "MCTS":
            self._setting_entry(title, "Số lần lặp", settings["iterations"], bg)
            self._setting_entry(title, "Hệ số UCT", settings["uct"], bg)
            self._setting_combo(
                title, "Chính sách rollout", settings["rollout"],
                ("heuristic", "random"), bg,
            )
        elif algorithm == "Minimax":
            self._setting_combo(
                title, "Độ sâu tìm kiếm", settings["depth"],
                ("1", "2", "3", "4", "5"), bg,
            )
            self._setting_entry(title, "Giới hạn node", settings["nodes"], bg)
            self._setting_entry(title, "Giới hạn thời gian (giây)", settings["time"], bg)
            tk.Checkbutton(
                title,
                text="Bật cắt tỉa Alpha-Beta",
                variable=settings["alpha_beta"],
                font=(FONT, 8),
                fg=COLOR_TEXT,
                bg=bg,
                activebackground=bg,
                selectcolor=COLOR_PANEL,
                anchor="w",
            ).pack(fill=tk.X, pady=(3, 0))

    def _setting_entry(
        self, parent: tk.Widget, label: str, variable: tk.Variable, bg: str
    ) -> None:
        row = tk.Frame(parent, bg=bg)
        row.pack(fill=tk.X, pady=2)
        tk.Label(
            row, text=label, font=(FONT, 8), fg=COLOR_MUTED, bg=bg
        ).pack(side=tk.LEFT)
        ttk.Entry(
            row, textvariable=variable, width=10, style="Clean.TEntry"
        ).pack(side=tk.RIGHT)

    def _setting_combo(
        self,
        parent: tk.Widget,
        label: str,
        variable: tk.Variable,
        values: Tuple[str, ...],
        bg: str,
    ) -> None:
        row = tk.Frame(parent, bg=bg)
        row.pack(fill=tk.X, pady=2)
        tk.Label(
            row, text=label, font=(FONT, 8), fg=COLOR_MUTED, bg=bg
        ).pack(side=tk.LEFT)
        ttk.Combobox(
            row,
            textvariable=variable,
            values=values,
            state="readonly",
            width=11,
            style="Clean.TCombobox",
        ).pack(side=tk.RIGHT)

    @staticmethod
    def _side_from_name(name: str) -> int:
        return RED if name == "Đỏ" else BLACK

    def _toggle_advanced(self, side: int) -> None:
        self.advanced_open[side] = not self.advanced_open[side]
        self._refresh_settings()

    def _on_mode_changed(self, _event=None) -> None:
        self._stop_batch(invalidate=True)
        self._refresh_settings()
        self._start_new_position(reset_stats=True)
        if self._is_ai_turn():
            self._request_ai_move()
        elif self.mode_var.get() == "AI vs AI":
            self._set_status("Thiết lập AI rồi nhấn Bắt đầu để chạy loạt đấu.")

    def _on_first_side_changed(self, _event=None) -> None:
        self.new_game()

    def _on_ai_side_changed(self, _event=None) -> None:
        self._refresh_settings()
        self.new_game()

    def _on_algorithm_changed(self, _event=None) -> None:
        self._refresh_settings()

    def _new_snapshot(self) -> Position:
        return self.game.copy(), self.last_move, list(self.move_log)

    def _start_new_position(self, reset_stats: bool) -> None:
        self.game = XiangqiGame()
        if self.mode_var.get() in ("Hai người", "AI vs AI"):
            self.game.current_player = self._side_from_name(self.first_side_var.get())
        elif self.mode_var.get() == "Người vs AI":
            self.game.current_player = self._side_from_name(self.first_side_var.get())
        self.starting_side = self.game.current_player
        self.selected = None
        self.hovered = None
        self.last_move = None
        self.move_log = []
        self.history = [self._new_snapshot()]
        if reset_stats:
            self.ai_move_times = {RED: [], BLACK: []}
        self._refresh_history()
        self._refresh_status()
        self._draw_board()

    def new_game(self) -> None:
        self._stop_batch(invalidate=True)
        self.ai_busy = False
        self._start_new_position(reset_stats=True)
        if self._is_ai_turn():
            self._request_ai_move()

    def _event_cell(self, x: int, y: int) -> Optional[Tuple[int, int]]:
        col = round((x - self.margin) / self.cell_size)
        row = round((y - self.margin) / self.cell_size)
        if not (0 <= row < 10 and 0 <= col < 9):
            return None
        px = self.margin + col * self.cell_size
        py = self.margin + row * self.cell_size
        if abs(x - px) > self.cell_size * 0.42 or abs(y - py) > self.cell_size * 0.42:
            return None
        if self.flipped:
            return 9 - row, 8 - col
        return row, col

    def _display_cell(self, row: int, col: int) -> Tuple[int, int]:
        if self.flipped:
            return 9 - row, 8 - col
        return row, col

    def _point(self, row: int, col: int) -> Tuple[float, float]:
        return self.margin + col * self.cell_size, self.margin + row * self.cell_size

    def _draw_board(self) -> None:
        canvas = self.canvas
        canvas.delete("all")
        left, top = self._point(0, 0)
        right, bottom = self._point(0, 8)[0], self._point(9, 0)[1]
        canvas.create_rectangle(
            left, top, right, bottom, outline=COLOR_GRID, width=2
        )
        for col in range(1, 8):
            x = self._point(0, col)[0]
            canvas.create_line(
                x, top, x, self._point(4, col)[1],
                fill=COLOR_GRID, width=1.3,
            )
            canvas.create_line(
                x, self._point(5, col)[1], x, bottom,
                fill=COLOR_GRID, width=1.3,
            )
        for row in range(1, 9):
            y = self._point(row, 0)[1]
            canvas.create_line(left, y, right, y, fill=COLOR_GRID, width=1.3)

        for row1, row2 in ((0, 2), (7, 9)):
            canvas.create_line(
                *self._point(row1, 3), *self._point(row2, 5),
                fill=COLOR_GRID, width=1.3,
            )
            canvas.create_line(
                *self._point(row1, 5), *self._point(row2, 3),
                fill=COLOR_GRID, width=1.3,
            )
        river_y = (self._point(4, 0)[1] + self._point(5, 0)[1]) / 2
        canvas.create_rectangle(
            left + 2, river_y - 15, right - 2, river_y + 15,
            fill=COLOR_BOARD, outline=COLOR_BOARD,
        )
        canvas.create_text(
            (left + right) / 2, river_y,
            text="楚 河                         漢 界",
            fill="#795b37",
            font=("Microsoft YaHei", 14, "bold"),
        )

        if self.last_move is not None:
            for row, col in (self.last_move[:2], self.last_move[2:]):
                dr, dc = self._display_cell(row, col)
                self._draw_ring(dr, dc, "#e39b25", 27, 2)

        legal_from_selected = []
        if self.selected is not None:
            legal_from_selected = [
                move for move in self.game.get_valid_moves()
                if move[:2] == self.selected
            ]
            for move in legal_from_selected:
                dr, dc = self._display_cell(move[2], move[3])
                x, y = self._point(dr, dc)
                if self.game.board[move[2]][move[3]] == EMPTY:
                    canvas.create_oval(
                        x - 5, y - 5, x + 5, y + 5,
                        fill="#339966", outline="#339966",
                    )
                else:
                    self._draw_ring(dr, dc, "#339966", 25, 2)

        checked_king = None
        if not self.game.is_terminal() and self.game.is_in_check(self.game.current_player):
            checked_king = self.game._find_king(self.game.current_player)

        for row in range(10):
            for col in range(9):
                piece = self.game.board[row][col]
                if not piece:
                    continue
                dr, dc = self._display_cell(row, col)
                x, y = self._point(dr, dc)
                side = RED if piece > 0 else BLACK
                color = COLOR_RED if side == RED else COLOR_BLACK
                if self.hovered == (row, col) and not self.ai_busy:
                    self._draw_ring(dr, dc, "#4f86c6", 31, 2)
                elif self.selected == (row, col):
                    self._draw_ring(dr, dc, "#2878bd", 32, 3)
                if checked_king == (row, col):
                    self._draw_ring(dr, dc, "#e5484d", 35, 3)
                canvas.create_oval(
                    x - 25, y - 25, x + 25, y + 25,
                    fill="#f3d9a8",
                    outline=color,
                    width=2.5,
                )
                canvas.create_text(
                    x, y,
                    text=PIECE_NAMES[side][abs(piece)],
                    fill=color,
                    font=("Microsoft YaHei", 19, "bold"),
                )

        if self.hovered is not None and self.game.board[self.hovered[0]][self.hovered[1]] == EMPTY:
            dr, dc = self._display_cell(*self.hovered)
            x, y = self._point(dr, dc)
            color = "#d99599" if self.game.current_player == RED else "#777777"
            canvas.create_oval(
                x - 22, y - 22, x + 22, y + 22,
                outline=color, width=2, dash=(3, 2),
            )

        for col in range(9):
            x = self._point(9, col)[0]
            label = chr(ord("A") + (8 - col if self.flipped else col))
            canvas.create_text(
                x, bottom + 20, text=label, fill=COLOR_MUTED, font=(FONT, 8)
            )
        for row in range(10):
            y = self._point(row, 0)[1]
            label = str(10 - row if self.flipped else row + 1)
            canvas.create_text(
                left - 19, y, text=label, fill=COLOR_MUTED, font=(FONT, 8)
            )

    def _draw_ring(
        self, row: int, col: int, color: str, radius: int, width: int
    ) -> None:
        x, y = self._point(row, col)
        self.canvas.create_oval(
            x - radius, y - radius, x + radius, y + radius,
            outline=color, width=width,
        )

    def _on_canvas_click(self, event) -> None:
        if self.ai_busy or self.game.is_terminal():
            return
        if self.mode_var.get() == "AI vs AI":
            self._set_status("Nhấn Bắt đầu để chạy trận AI đấu AI.")
            return
        if self._is_ai_turn():
            return
        cell = self._event_cell(event.x, event.y)
        if cell is None:
            return
        row, col = cell
        if self.selected is not None:
            move = next(
                (
                    candidate for candidate in self.game.get_valid_moves()
                    if candidate[:2] == self.selected
                    and candidate[2:] == (row, col)
                ),
                None,
            )
            if move is not None:
                self._play_move(move)
                return

        piece = self.game.board[row][col]
        if piece and (RED if piece > 0 else BLACK) == self.game.current_player:
            self.selected = (row, col)
            self._set_status("Chọn giao điểm có dấu để đi quân.")
        else:
            self.selected = None
            self._set_status("Nước đi không hợp lệ.")
        self._draw_board()

    def _on_canvas_motion(self, event) -> None:
        if self.ai_busy or self.game.is_terminal() or self._is_ai_turn():
            if self.hovered is not None:
                self.hovered = None
                self._draw_board()
            return
        cell = self._event_cell(event.x, event.y)
        if cell == self.hovered:
            return
        self.hovered = cell
        self._draw_board()

    def _on_canvas_leave(self, _event=None) -> None:
        if self.hovered is not None:
            self.hovered = None
            self._draw_board()

    def _play_move(self, move: Move, elapsed: Optional[float] = None) -> None:
        mover = self.game.current_player
        _, _, tr, tc = move
        captured = self.game.board[tr][tc]
        if not self.game.make_move(move):
            self._set_status("Luật cờ từ chối nước đi.")
            return
        self.last_move = move
        self.move_log.append((move, captured))
        self.history.append(self._new_snapshot())
        self.selected = None
        self.hovered = None
        if elapsed is not None:
            self.ai_move_times[mover].append(elapsed)
        self._refresh_history()
        self._refresh_status()
        self._update_stats()
        self._draw_board()

        if self.game.is_terminal():
            if self.batch_active:
                self._record_batch_game()
            return
        if self._is_ai_turn() or (
            self.mode_var.get() == "AI vs AI" and self.batch_active
        ):
            self._request_ai_move()

    def _refresh_history(self) -> None:
        self.history_list.delete(0, tk.END)
        for index, (move, captured) in enumerate(self.move_log, start=1):
            fr, fc, tr, tc = move
            side = self.starting_side if index % 2 else -self.starting_side
            capture_text = ""
            if captured:
                capture_text = f" ×{PIECE_NAMES[BLACK if captured < 0 else RED][abs(captured)]}"
            notation = (
                f"{SIDE_NAMES[side]} {chr(ord('A') + fc)}{10-fr}"
                f" → {chr(ord('A') + tc)}{10-tr}{capture_text}"
            )
            self.history_list.insert(tk.END, f"{index:>2}. {notation}")
        if self.move_log:
            self.history_list.see(tk.END)

    def undo_move(self) -> None:
        if self.batch_active:
            self._stop_batch(invalidate=True)
        elif self.ai_busy:
            self.ai_token += 1
            self.ai_busy = False
        if len(self.history) <= 1:
            self._set_status("Chưa có nước đi để hoàn tác.")
            return
        count = 2 if self.mode_var.get() == "Người vs AI" else 1
        for _ in range(min(count, len(self.history) - 1)):
            self.history.pop()
        game, self.last_move, moves = self.history[-1]
        self.game = game.copy()
        self.move_log = list(moves)
        self.selected = None
        self._refresh_history()
        self._refresh_status()
        self._draw_board()

    def flip_board(self) -> None:
        self.flipped = not self.flipped
        self._draw_board()

    def _is_ai_turn(self) -> bool:
        if self.game.is_terminal():
            return False
        if self.mode_var.get() == "Người vs AI":
            return self.game.current_player == self._side_from_name(self.ai_side_var.get())
        return self.mode_var.get() == "AI vs AI" and self.batch_active

    def _controller_for_side(self, side: int) -> AIController:
        algorithm_name = self.ai_algorithm_var[side].get()
        settings = self.ai_settings[side]
        algorithm = ALGORITHMS.get(algorithm_name)
        if algorithm is None:
            raise ValueError(f"Thuật toán AI không hợp lệ: {algorithm_name}")

        if algorithm == "random":
            return AIController(algorithm=algorithm)
        if algorithm == "mcts":
            try:
                iterations = int(settings["iterations"].get())
                uct_c = float(settings["uct"].get())
            except (TypeError, ValueError) as exc:
                raise ValueError("Iterations và UCT phải là số hợp lệ.") from exc
            if iterations < 1 or uct_c < 0:
                raise ValueError("Iterations phải dương và UCT không âm.")
            return AIController(
                algorithm="mcts",
                iterations=iterations,
                uct_c=uct_c,
                rollout_policy=str(settings["rollout"].get()),
            )

        try:
            depth = int(settings["depth"].get())
            nodes = int(settings["nodes"].get())
            time_limit = float(settings["time"].get())
        except (TypeError, ValueError) as exc:
            raise ValueError("Độ sâu, số node và thời gian phải là số hợp lệ.") from exc
        if depth < 1 or nodes < 1 or time_limit <= 0:
            raise ValueError("Độ sâu, số node và thời gian phải lớn hơn 0.")
        return AIController(
            algorithm="minimax",
            depth=depth,
            max_nodes=nodes,
            time_limit=time_limit,
            alpha_beta=bool(settings["alpha_beta"].get()),
        )

    def _request_ai_move(self) -> None:
        if self.ai_busy or self.game.is_terminal() or not self._is_ai_turn():
            return
        side = self.game.current_player
        try:
            controller = self._controller_for_side(side)
        except ValueError as exc:
            self._set_status(str(exc))
            if self.batch_active:
                self._stop_batch(invalidate=True)
            else:
                messagebox.showerror("Cài đặt AI", str(exc), parent=self.root)
            return

        self.ai_busy = True
        self.ai_token += 1
        token = self.ai_token
        position = self.game.copy()
        self._set_status(f"AI {SIDE_NAMES[side]} đang tính nước đi...")
        self._draw_board()

        def think() -> None:
            started = time.perf_counter()
            try:
                move = controller.get_move(position)
                error = None
            except Exception as exc:
                move = None
                error = f"{type(exc).__name__}: {exc}"
            self.ai_results.put(
                (token, position, controller, move, time.perf_counter() - started, error)
            )

        threading.Thread(
            target=think, name="XiangqiAI", daemon=True
        ).start()

    def _schedule_ai_poll(self) -> None:
        if self.ai_poll_running:
            self.ai_poll_callback = self.root.after(25, self._poll_ai_results)

    def _poll_ai_results(self) -> None:
        if not self.ai_poll_running:
            return
        try:
            while True:
                result = self.ai_results.get_nowait()
                self._complete_ai_turn(*result)
        except queue.Empty:
            pass
        self._schedule_ai_poll()

    def _complete_ai_turn(
        self,
        token: int,
        position: XiangqiGame,
        controller: AIController,
        move: Optional[Move],
        elapsed: float,
        error: Optional[str],
    ) -> None:
        if token != self.ai_token:
            return
        self.ai_busy = False
        if (
            position.current_player != self.game.current_player
            or position.moves_count != self.game.moves_count
            or position.board != self.game.board
            or not self._is_ai_turn()
        ):
            self._refresh_status()
            return
        if error is not None:
            self._set_status(f"Lỗi AI: {error}")
            if self.batch_active:
                self._stop_batch(invalidate=True)
            return
        if move is None:
            self._set_status(controller.last_status)
            if self.batch_active:
                self._stop_batch(invalidate=True)
            return
        if move not in self.game.get_valid_moves():
            self._set_status("AI trả về nước đi không hợp lệ.")
            if self.batch_active:
                self._stop_batch(invalidate=True)
            return
        self._play_move(move, elapsed=elapsed)

    def _refresh_status(self) -> None:
        self.move_count_var.set(f"Nước đi: {self.game.moves_count}")
        result = self.game.get_result()
        if result == RED:
            self.turn_var.set("Đỏ chiến thắng")
            self.status_var.set("Đối phương đã hết nước đi.")
            self.turn_badge.configure(text="🏆", bg=COLOR_RED)
            return
        if result == BLACK:
            self.turn_var.set("Đen chiến thắng")
            self.status_var.set("Đối phương đã hết nước đi.")
            self.turn_badge.configure(text="🏆", bg=COLOR_BLACK)
            return
        if result == EMPTY:
            self.turn_var.set("Ván đấu hòa")
            self.status_var.set("Đạt giới hạn 120 nửa nước.")
            self.turn_badge.configure(text="＝", bg=COLOR_MUTED)
            return

        side = self.game.current_player
        self.turn_var.set(f"Lượt đi: {SIDE_NAMES[side]}")
        self.turn_badge.configure(
            text="帥" if side == RED else "將",
            bg=COLOR_RED if side == RED else COLOR_BLACK,
        )
        details = []
        if self.game.is_in_check(side):
            details.append("Đang bị chiếu")
        if self.ai_busy:
            details.append("AI đang suy nghĩ...")
        elif self.mode_var.get() == "AI vs AI" and not self.batch_active:
            details.append("Nhấn Bắt đầu để chạy loạt đấu AI.")
        elif self.mode_var.get() == "Người vs AI" and self._is_ai_turn():
            details.append("Đang đến lượt AI.")
        else:
            details.append("Chọn một quân cờ để xem nước đi hợp lệ.")
        self.status_var.set(" · ".join(details))

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)

    def _on_mousewheel(self, event) -> None:
        if not self.sidebar_canvas.winfo_exists():
            return
        x, _ = self.root.winfo_pointerxy()
        if (
            self.sidebar_canvas.winfo_rootx()
            <= x
            <= self.sidebar_canvas.winfo_rootx() + self.sidebar_canvas.winfo_width()
        ):
            self.sidebar_canvas.yview_scroll(-int(event.delta / 120), "units")

    def _start_new_batch_position(self) -> None:
        self.game = XiangqiGame()
        first = self._side_from_name(self.first_side_var.get())
        if self.batch_completed % 2:
            first = -first
        self.game.current_player = first
        self.starting_side = first
        self.selected = None
        self.hovered = None
        self.last_move = None
        self.move_log = []
        self.history = [self._new_snapshot()]
        self._refresh_history()
        self._refresh_status()
        self._draw_board()

    def start_ai_matches(self) -> None:
        if self.mode_var.get() != "AI vs AI":
            self._set_status("Chọn chế độ AI vs AI để bắt đầu loạt đấu.")
            return
        try:
            target = int(self.batch_games_var.get())
        except (TypeError, ValueError):
            messagebox.showerror("Loạt đấu", "Số ván phải là số nguyên dương.", parent=self.root)
            return
        if not 1 <= target <= 10000:
            messagebox.showerror("Loạt đấu", "Số ván phải từ 1 đến 10000.", parent=self.root)
            return
        self._stop_batch(invalidate=True)
        self.batch_active = True
        self.batch_target = target
        self.batch_completed = 0
        self.batch_wins = {RED: 0, BLACK: 0, EMPTY: 0}
        self.ai_move_times = {RED: [], BLACK: []}
        self._start_new_batch_position()
        self._update_stats()
        self._request_ai_move()

    def _record_batch_game(self) -> None:
        result = self.game.get_result()
        if result not in (RED, BLACK, EMPTY):
            return
        self.batch_wins[result] += 1
        self.batch_completed += 1
        self._update_stats()
        if self.batch_completed >= self.batch_target:
            self.batch_active = False
            self._refresh_status()
            self._set_status(f"Đã hoàn thành {self.batch_completed}/{self.batch_target} ván.")
            return
        self._batch_callback = self.root.after(220, self._next_batch_game)

    def _next_batch_game(self) -> None:
        self._batch_callback = None
        if not self.batch_active:
            return
        self._start_new_batch_position()
        self._request_ai_move()

    def stop_ai_matches(self) -> None:
        if not self.batch_active:
            self._set_status("Không có loạt đấu nào đang chạy.")
            return
        self._stop_batch(invalidate=True)
        self._set_status(f"Đã dừng sau {self.batch_completed}/{self.batch_target} ván.")

    def _stop_batch(self, invalidate: bool) -> None:
        was_active = self.batch_active
        self.batch_active = False
        if invalidate:
            self.ai_token += 1
            self.ai_busy = False
        if self._batch_callback is not None:
            try:
                self.root.after_cancel(self._batch_callback)
            except tk.TclError:
                pass
            self._batch_callback = None
        if was_active:
            self._update_stats()

    @staticmethod
    def _format_time(seconds: float) -> str:
        if seconds <= 0:
            return "--"
        return f"{seconds * 1000:.0f} ms" if seconds < 1 else f"{seconds:.2f} s"

    def _update_stats(self) -> None:
        red_times = self.ai_move_times[RED]
        black_times = self.ai_move_times[BLACK]
        red_avg = sum(red_times) / len(red_times) if red_times else 0
        black_avg = sum(black_times) / len(black_times) if black_times else 0
        self.red_badge.configure(text=f"Đỏ: {self.batch_wins[RED]}")
        self.black_badge.configure(text=f"Đen: {self.batch_wins[BLACK]}")
        self.draw_badge.configure(text=f"Hòa: {self.batch_wins[EMPTY]}")
        self.stats_var.set(
            f"Thời gian AI trung bình / nước: Đỏ {self._format_time(red_avg)}"
            f" · Đen {self._format_time(black_avg)}"
        )
        if self.batch_target:
            self.batch_result_var.set(
                f"Loạt đấu: {self.batch_completed}/{self.batch_target} ván"
            )

    def _on_root_destroy(self, event) -> None:
        if event.widget is self.root:
            self.ai_poll_running = False
            self.ai_token += 1
            if self.ai_poll_callback is not None:
                try:
                    self.root.after_cancel(self.ai_poll_callback)
                except tk.TclError:
                    pass
                self.ai_poll_callback = None


def main() -> None:
    root = tk.Tk()
    XiangqiApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
