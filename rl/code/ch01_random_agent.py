"""1장 실습: GridWorld에서 무작위 정책과 직접 만든 정책을 비교한다.

실행: python code/ch01_random_agent.py
"""

import numpy as np

from gridworld import ARROWS, DOWN, RIGHT, GridWorld

GAMMA = 0.9  # 할인율


def discounted_return(rewards: list[float], gamma: float) -> float:
    """G_0 = r_1 + γ·r_2 + γ²·r_3 + ... 를 계산한다.

    뒤에서부터 G_t = r_{t+1} + γ·G_{t+1} 을 적용하면 한 번 훑어서 끝난다.
    """
    g = 0.0
    for r in reversed(rewards):
        g = r + gamma * g
    return g


def run_episode(env, policy, verbose: bool = False):
    """정책을 따라 에피소드 하나를 실행하고 (보상 목록, 마지막 칸의 기호)를 돌려준다."""
    state, _ = env.reset()
    rewards = []
    while True:
        action = policy(state)                                       # 1. 정책이 행동을 고른다
        next_state, reward, terminated, truncated, _ = env.step(action)  # 2. 환경이 반응한다
        if verbose:
            print(
                f"  t={len(rewards):2d}  s={env.to_pos(state)}  a={ARROWS[action]}"
                f"  r={reward:+.0f}  s'={env.to_pos(next_state)}"
            )
        rewards.append(reward)
        state = next_state
        if terminated or truncated:                                  # 3. 끝났는지 확인한다
            return rewards, env.cell(state)


def evaluate(env, policy, name: str, n_episodes: int = 1000):
    """정책을 여러 번 실행해서 결과를 요약한다."""
    returns, lengths, endings = [], [], []
    for _ in range(n_episodes):
        rewards, last_cell = run_episode(env, policy)
        returns.append(discounted_return(rewards, GAMMA))
        lengths.append(len(rewards))
        endings.append(last_cell)
    endings = np.array(endings)
    print(f"[{name}]")
    print(f"  목표 도달 {np.mean(endings == 'G'):6.1%} | 함정 {np.mean(endings == 'T'):6.1%}"
          f" | 시간 초과 {np.mean(~np.isin(endings, ['G', 'T'])):6.1%}")
    print(f"  평균 에피소드 길이 {np.mean(lengths):5.1f} | 평균 리턴 {np.mean(returns):+.3f}")


def main():
    env = GridWorld(seed=0)
    rng = np.random.default_rng(0)

    def random_policy(state):
        """상태와 상관없이 네 방향 중 하나를 무작위로 고른다."""
        return int(rng.integers(env.n_actions))

    def right_then_down(state):
        """맨 윗줄에서는 오른쪽, 그 밖에서는 아래로 간다 (사람이 직접 짠 규칙)."""
        row, col = env.to_pos(state)
        return RIGHT if row == 0 and col < env.n_cols - 1 else DOWN

    print("맵 (A: 에이전트, G: 목표 +1, T: 함정 -1, #: 벽)")
    print(env.render())

    print("\n[1] 무작위 정책으로 에피소드 하나 실행")
    rewards, last_cell = run_episode(env, random_policy, verbose=True)
    print(f"  -> {len(rewards)}걸음 만에 '{last_cell}' 칸에서 끝남."
          f" 리턴 G_0 = {discounted_return(rewards, GAMMA):+.3f}")

    print("\n[2] 리턴 계산 연습: 보상이 [-1, -1, -1, +10]이고 γ = 0.9일 때")
    print(f"  G_0 = -1 + 0.9·(-1) + 0.81·(-1) + 0.729·10 = {discounted_return([-1, -1, -1, 10], 0.9):.3f}")

    print("\n[3] 정책 비교 (각 1000 에피소드)")
    evaluate(env, random_policy, "무작위 정책")
    evaluate(env, right_then_down, "오른쪽으로 간 뒤 아래로")


if __name__ == "__main__":
    main()
