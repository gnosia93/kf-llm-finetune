"""GridWorld: 1~4장에서 쓰는 격자 세계 환경.

Gymnasium과 같은 인터페이스(reset, step)를 따르므로, 여기서 익힌 코드 패턴을
5장 이후의 Gymnasium 환경(CartPole)에서도 그대로 쓸 수 있다.

맵 기호
    S  시작 위치
    .  빈 칸
    #  벽. 들어갈 수 없고, 부딪히면 제자리에 머문다.
    G  목표. 도착하면 goal_reward를 받고 에피소드가 끝난다.
    T  함정. 빠지면 trap_reward를 받고 에피소드가 끝난다.
    C  절벽. cliff_reward를 받고 시작 위치로 돌아간다. 에피소드는 계속된다.

상태는 칸 번호(state = row * n_cols + col)로, 행동은 0~3의 정수로 나타낸다.
"""

from __future__ import annotations

import numpy as np

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
MOVES = {UP: (-1, 0), RIGHT: (0, 1), DOWN: (1, 0), LEFT: (0, -1)}
ARROWS = {UP: "^", RIGHT: ">", DOWN: "v", LEFT: "<"}

DEFAULT_MAP = [
    "S....",
    ".###.",
    ".....",
    ".TTT.",
    "....G",
]

# Sutton & Barto 예제 6.6의 절벽 걷기(Cliff Walking) 맵 (4장에서 사용)
CLIFF_MAP = [
    "............",
    "............",
    "............",
    "SCCCCCCCCCCG",
]


class GridWorld:
    def __init__(
        self,
        grid_map: list[str] | None = None,
        slip_prob: float = 0.0,
        step_reward: float = 0.0,
        goal_reward: float = 1.0,
        trap_reward: float = -1.0,
        cliff_reward: float = -100.0,
        max_steps: int = 100,
        seed: int | None = None,
    ):
        self.grid = [list(row) for row in (grid_map or DEFAULT_MAP)]
        self.n_rows, self.n_cols = len(self.grid), len(self.grid[0])
        self.n_states = self.n_rows * self.n_cols
        self.n_actions = 4
        self.slip_prob = slip_prob
        self.step_reward = step_reward
        self.goal_reward = goal_reward
        self.trap_reward = trap_reward
        self.cliff_reward = cliff_reward
        self.max_steps = max_steps
        self.start = next(
            self.to_state(r, c)
            for r, row in enumerate(self.grid)
            for c, cell in enumerate(row)
            if cell == "S"
        )
        self.rng = np.random.default_rng(seed)
        self.state = self.start
        self.steps = 0

    # ------------------------------------------------------------------
    # 좌표 변환과 칸 정보
    # ------------------------------------------------------------------
    def to_state(self, row: int, col: int) -> int:
        return row * self.n_cols + col

    def to_pos(self, state: int) -> tuple[int, int]:
        return divmod(state, self.n_cols)

    def cell(self, state: int) -> str:
        row, col = self.to_pos(state)
        return self.grid[row][col]

    def is_terminal(self, state: int) -> bool:
        return self.cell(state) in "GT"

    def is_wall(self, state: int) -> bool:
        return self.cell(state) == "#"

    # ------------------------------------------------------------------
    # 환경의 모델: 전이 확률과 보상
    # ------------------------------------------------------------------
    def _move(self, state: int, action: int) -> int:
        """action 방향으로 한 칸 움직인 위치. 격자 밖이나 벽이면 제자리."""
        row, col = self.to_pos(state)
        d_row, d_col = MOVES[action]
        new_row, new_col = row + d_row, col + d_col
        if not (0 <= new_row < self.n_rows and 0 <= new_col < self.n_cols):
            return state
        if self.grid[new_row][new_col] == "#":
            return state
        return self.to_state(new_row, new_col)

    def _arrive(self, state: int) -> tuple[int, float, bool]:
        """state 칸에 들어섰을 때의 (실제 다음 상태, 보상, 종료 여부)."""
        cell = self.cell(state)
        if cell == "G":
            return state, self.goal_reward, True
        if cell == "T":
            return state, self.trap_reward, True
        if cell == "C":
            return self.start, self.cliff_reward, False
        return state, self.step_reward, False

    def transitions(self, state: int, action: int) -> list[tuple[float, int, float, bool]]:
        """p(s', r | s, a)를 (확률, 다음 상태, 보상, 종료 여부) 목록으로 돌려준다.

        의도한 방향으로는 1 - slip_prob 확률로 움직이고, 남은 확률은
        의도한 방향의 양옆(수직 방향)으로 절반씩 미끄러진다.
        3장의 동적 계획법처럼 '모델을 아는' 알고리즘만 이 함수를 직접 쓴다.
        """
        if self.is_terminal(state):
            return [(1.0, state, 0.0, True)]
        candidates = [(1.0 - self.slip_prob, action)]
        if self.slip_prob > 0:
            sideways = [(action + 1) % 4, (action + 3) % 4]
            candidates += [(self.slip_prob / 2, a) for a in sideways]
        outcomes = []
        for prob, actual_action in candidates:
            next_state, reward, terminated = self._arrive(self._move(state, actual_action))
            outcomes.append((prob, next_state, reward, terminated))
        return outcomes

    # ------------------------------------------------------------------
    # Gymnasium 스타일 인터페이스
    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> tuple[int, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = self.start
        self.steps = 0
        return self.state, {}

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        outcomes = self.transitions(self.state, action)
        if len(outcomes) == 1:
            index = 0
        else:
            index = self.rng.choice(len(outcomes), p=[o[0] for o in outcomes])
        _, next_state, reward, terminated = outcomes[index]
        self.state = next_state
        self.steps += 1
        # 시간 제한에 걸려 멈춘 경우는 terminated가 아니라 truncated로 구분한다 (4장 참고).
        truncated = not terminated and self.steps >= self.max_steps
        return next_state, reward, terminated, truncated, {}

    # ------------------------------------------------------------------
    # 출력용 도우미
    # ------------------------------------------------------------------
    def _draw(self, draw_cell) -> str:
        """모든 칸에 draw_cell(상태 번호, 맵 기호)을 적용해 격자 문자열을 만든다."""
        return "\n".join(
            " ".join(draw_cell(self.to_state(r, c), self.grid[r][c]) for c in range(self.n_cols))
            for r in range(self.n_rows)
        )

    def render(self, state: int | None = None) -> str:
        """맵을 그린다. 에이전트 위치는 A로 표시한다."""
        state = self.state if state is None else state
        return self._draw(lambda s, cell: "A" if s == state else cell)

    def format_values(self, V) -> str:
        """상태 가치 V를 격자 모양으로 그린다."""
        return self._draw(lambda s, cell: f"{cell:>6}" if cell in "#GTC" else f"{V[s]:6.2f}")

    def format_policy(self, policy) -> str:
        """결정적 정책(상태마다 행동 하나)을 화살표로 그린다."""
        return self._draw(lambda s, cell: cell if cell in "#GTC" else ARROWS[int(policy[s])])

    def format_path(self, policy) -> str:
        """시작 위치에서 정책을 따라갈 때 지나는 칸만 화살표로 그린다 (미끄러짐은 무시)."""
        marks = {}
        state = self.start
        while not self.is_terminal(state) and state not in marks:
            action = int(policy[state])
            marks[state] = ARROWS[action]
            state, _, _ = self._arrive(self._move(state, action))
        return self._draw(lambda s, cell: marks.get(s, "." if cell == "S" else cell))
