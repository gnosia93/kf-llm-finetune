"""2장 실습: 10개의 팔을 가진 밴딧 문제에서 탐험 전략을 비교한다.

Sutton & Barto 2.3절의 '10-armed testbed'를 재현한다.
  - 문제마다 각 팔의 진짜 가치 q*(a)를 N(0, 1)에서 새로 뽑는다.
  - 팔 a를 당기면 보상 R ~ N(q*(a), 1)을 받는다.
  - 여러 문제(run)에서 평균을 내서 전략의 평균 성능을 본다.

실행: python code/ch02_bandits.py   (10~20초 정도 걸린다)
"""

import numpy as np

from plotting import save_plot

K = 10          # 팔의 개수
N_RUNS = 500    # 서로 다른 밴딧 문제의 개수
N_STEPS = 1000  # 문제 하나에서 팔을 당기는 횟수


def argmax_random_tie(values: np.ndarray, rng: np.random.Generator) -> int:
    """가장 큰 값의 위치. 최댓값이 여러 개면 그중 하나를 무작위로 고른다.

    np.argmax는 동점일 때 항상 첫 번째를 고르기 때문에, 초기값이 모두 같으면
    특정 행동만 계속 고르는 편향이 생긴다.
    """
    best = np.flatnonzero(values == values.max())
    return int(best[0]) if len(best) == 1 else int(rng.choice(best))


class BanditAgent:
    """행동 가치 Q(a)를 추정하면서 팔을 고르는 에이전트.

    epsilon    : 무작위로 탐험할 확률 (ε-greedy)
    ucb_c      : None이 아니면 UCB 방식으로 행동을 고른다
    init_value : Q의 초깃값. 크게 주면 '낙관적 초깃값'이 된다
    step_size  : None이면 표본 평균(1/n), 숫자면 고정 학습률 α
    """

    def __init__(self, rng, epsilon=0.0, ucb_c=None, init_value=0.0, step_size=None):
        self.rng = rng
        self.epsilon = epsilon
        self.ucb_c = ucb_c
        self.step_size = step_size
        self.Q = np.full(K, init_value, dtype=float)  # 행동 가치 추정값
        self.N = np.zeros(K)                          # 각 팔을 당긴 횟수
        self.t = 0

    def select_action(self) -> int:
        self.t += 1
        if self.ucb_c is not None:
            untried = np.flatnonzero(self.N == 0)
            if len(untried) > 0:  # 한 번도 안 당겨 본 팔부터 당긴다
                return int(untried[0])
            # 덜 당겨 본 팔일수록 불확실성 보너스가 크다
            bonus = self.ucb_c * np.sqrt(np.log(self.t) / self.N)
            return argmax_random_tie(self.Q + bonus, self.rng)
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(K))          # 탐험: 아무 팔이나
        return argmax_random_tie(self.Q, self.rng)    # 활용: 지금 가장 좋아 보이는 팔

    def update(self, action: int, reward: float):
        self.N[action] += 1
        alpha = 1.0 / self.N[action] if self.step_size is None else self.step_size
        # 새 추정값 = 이전 추정값 + 학습률 × (타깃 − 이전 추정값)
        self.Q[action] += alpha * (reward - self.Q[action])


def run_experiment(make_agent, seed: int = 0):
    """N_RUNS개의 문제에서 에이전트를 돌려 스텝별 평균 보상과 최적 행동 비율을 구한다."""
    problem_rng = np.random.default_rng(seed)   # 모든 전략이 같은 문제 세트를 풀도록 분리
    rng = np.random.default_rng(seed + 1)
    rewards = np.zeros((N_RUNS, N_STEPS))
    optimal = np.zeros((N_RUNS, N_STEPS))
    for run in range(N_RUNS):
        q_true = problem_rng.normal(0.0, 1.0, size=K)
        best_action = int(np.argmax(q_true))
        agent = make_agent(rng)
        for t in range(N_STEPS):
            action = agent.select_action()
            reward = rng.normal(q_true[action], 1.0)
            agent.update(action, reward)
            rewards[run, t] = reward
            optimal[run, t] = action == best_action
    return rewards.mean(axis=0), optimal.mean(axis=0)


def main():
    strategies = {
        "greedy": lambda rng: BanditAgent(rng, epsilon=0.0),
        "eps-greedy 0.01": lambda rng: BanditAgent(rng, epsilon=0.01),
        "eps-greedy 0.1": lambda rng: BanditAgent(rng, epsilon=0.1),
        "optimistic Q0=5": lambda rng: BanditAgent(rng, init_value=5.0, step_size=0.1),
        "UCB c=2": lambda rng: BanditAgent(rng, ucb_c=2.0),
    }
    reward_curves, optimal_curves = {}, {}
    print(f"{N_RUNS}개 문제 x {N_STEPS} 스텝 평균")
    for name, make_agent in strategies.items():
        avg_reward, optimal_rate = run_experiment(make_agent)
        reward_curves[name], optimal_curves[name] = avg_reward, optimal_rate * 100
        print(f"  {name:<16} 평균 보상 {avg_reward.mean():.3f}"
              f" | 마지막 100스텝: 평균 보상 {avg_reward[-100:].mean():.3f},"
              f" 최적 행동 비율 {optimal_rate[-100:].mean():6.1%}")

    save_plot(reward_curves, "10-armed bandit", "step", "average reward", "ch02_reward.png", window=10)
    save_plot(optimal_curves, "10-armed bandit", "step", "% optimal action", "ch02_optimal.png", window=10)


if __name__ == "__main__":
    main()
