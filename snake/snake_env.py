"""Shared Snake environment used by the Q-learning exercises."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

SEED = 42
MAPS_DIR = Path(__file__).resolve().parent / "maps"

STRAIGHT, RIGHT, LEFT = 0, 1, 2
ACTIONS = (STRAIGHT, RIGHT, LEFT)
DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))

REWARD_FOOD = 10.0
REWARD_DEATH = -10.0
REWARD_STEP = -0.01

Cell = tuple[int, int]


@dataclass(frozen=True)
class View:
    height: int
    width: int
    walls: frozenset[Cell]
    snake: tuple[Cell, ...]
    food: Cell | None
    direction: int


def map_names() -> list[str]:
    return sorted(path.stem for path in MAPS_DIR.glob("*.txt"))


def load_map(name: str) -> tuple[int, int, frozenset[Cell], tuple[Cell, ...]]:
    path = MAPS_DIR / f"{name}.txt"
    rows = path.read_text(encoding="utf-8").splitlines()
    if not rows or any(not row for row in rows) or len({len(row) for row in rows}) != 1:
        raise ValueError(f"{path.name}: all rows must have the same non-zero width")
    if any(mark not in "#.S" for row in rows for mark in row):
        raise ValueError(f"{path.name}: only '#', '.' and 'S' are allowed")
    starts = [(r, c) for r, row in enumerate(rows) for c, mark in enumerate(row) if mark == "S"]
    if len(starts) != 1:
        raise ValueError(f"{path.name}: exactly one S is required")
    walls = frozenset((r, c) for r, row in enumerate(rows) for c, mark in enumerate(row) if mark == "#")
    r, c = starts[0]
    body = ((r, c), (r, c - 1), (r, c - 2))
    if any(c < 0 or r < 0 or r >= len(rows) or c >= len(rows[0]) or (r, c) in walls for r, c in body):
        raise ValueError(f"{path.name}: two free cells are required to the left of S")
    return len(rows), len(rows[0]), walls, body


def next_cell(view: View, action: int) -> Cell:
    turn = {STRAIGHT: 0, RIGHT: 1, LEFT: -1}[action]
    dr, dc = DIRECTIONS[(view.direction + turn) % 4]
    return view.snake[0][0] + dr, view.snake[0][1] + dc


def is_deadly(view: View, cell: Cell) -> bool:
    r, c = cell
    return (
        not (0 <= r < view.height and 0 <= c < view.width)
        or cell in view.walls
        or cell in view.snake[:-1]
    )


def basic_features(view: View) -> tuple[int, ...]:
    """Return 11 booleans: danger in 3 actions, heading, and food direction."""
    (hr, hc) = view.snake[0]
    fr, fc = view.food or view.snake[0]
    danger = [is_deadly(view, next_cell(view, action)) for action in ACTIONS]
    heading = [view.direction == i for i in range(4)]
    food = [fr < hr, fc > hc, fr > hr, fc < hc]
    return tuple(int(value) for value in danger + heading + food)


class SnakeEnv:
    def __init__(self, map_name: str = "karte_1", seed: int = SEED):
        self.height, self.width, self.walls, self.start = load_map(map_name)
        self.rng = random.Random(seed)
        self.free = [
            (r, c)
            for r in range(self.height)
            for c in range(self.width)
            if (r, c) not in self.walls
        ]
        self.reset()

    def reset(self) -> View:
        self.snake = list(self.start)
        self.direction = 1
        self.score = 0
        self.hunger = 0
        self.done = False
        self._place_food()
        return self.view()

    def view(self) -> View:
        return View(self.height, self.width, self.walls, tuple(self.snake), self.food, self.direction)

    def _place_food(self) -> None:
        body = set(self.snake)
        empty = [cell for cell in self.free if cell not in body]
        self.food = self.rng.choice(empty) if empty else None

    def step(self, action: int) -> tuple[View, float, bool]:
        if self.done:
            raise RuntimeError("The game has ended; call reset()")
        if action not in ACTIONS:
            raise ValueError(f"Invalid action: {action!r}")
        old_view = self.view()
        head = next_cell(old_view, action)
        self.direction = DIRECTIONS.index((head[0] - self.snake[0][0], head[1] - self.snake[0][1]))
        if is_deadly(old_view, head):
            self.done = True
            return self.view(), REWARD_DEATH, True

        self.snake.insert(0, head)
        if head == self.food:
            self.score += 1
            self.hunger = 0
            self._place_food()
            self.done = self.food is None
            return self.view(), REWARD_FOOD, self.done

        self.snake.pop()
        self.hunger += 1
        if self.hunger > len(self.free):
            self.done = True
            return self.view(), REWARD_DEATH, True
        return self.view(), REWARD_STEP, False
