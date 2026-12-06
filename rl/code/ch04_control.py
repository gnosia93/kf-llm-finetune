"""4장 실습 2: SARSA와 Q-learning으로 최적 정책을 배운다.

[1] 미끄러운 GridWorld에서 Q-learning을 돌려 3장 가치 반복의 결과와 비교한다.
[2] 절벽 걷기(Cliff Walking)에서 SARSA와 Q-learning이 배우는 경로를 비교한다
    (Sutton & Barto 예제 6.6).

실행: python code/ch04_control.py
"""

import numpy as np

from ch02_bandits import argmax_random_tie
from ch03_dynamic_programming import policy_evaluation, value_iteration
from gridworld import CLIFF_MAP, GridWorld
from plotting import save_plot


def epsilon_greedy(Q, state, epsilon, rng) -> int:
    """확률 ε로 무작위 행동, 나머지는 Q(s, ·)가 가장 큰 행동."""
    if rng.random() < epsilon:
        return int(rng.integers(Q.shape[1]))
    return argmax_random_tie(Q[state], rng)


def q_learning(env, n_episodes, alpha, gamma, epsilon, rng):
    Q = np.zeros((env.n_states, env.n_actions))
    episode_rewards = []
    for _ in range(n_episodes):
        state, _ = env.reset()
        total = 0.0
        while True:
            action = epsilon_greedy(Q, state, epsilon, rng)
            next_state, reward, terminated, truncated, _ = env.step(action)
            # 타깃: 다음 상태에서 '가장 좋은 행동'의 가치 (실제로 할 행동과 무관 → 오프폴리시)
            target = reward if terminated else reward + gamma * Q[next_state].max()
            Q[state, action] += alpha * (target - Q[state, action])
            total += reward
            state = next_state
            if terminated or truncated:
                break
        episode_rewards.append(total)
    return Q, episode_rewards


def sarsa(env, n_episodes, alpha, gamma, epsilon, rng):
    Q = np.zeros((env.n_states, env.n_actions))
    episode_rewards = []
    for _ in range(n_episodes):
        state, _ = env.reset()
        action = epsilon_greedy(Q, state, epsilon, rng)
        total = 0.0
        while True:
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_action = epsilon_greedy(Q, next_state, epsilon, rng)
            # 타깃: 다음 상태에서 '실제로 고른 행동'의 가치 (탐험까지 반영 → 온폴리시)
            target = reward if terminated else reward + gamma * Q[next_state, next_action]
            Q[state, action] += alpha * (target - Q[state, action])
            total += reward
            state, action = next_state, next_action
            if terminated or truncated:
                break
        episode_rewards.append(total)
    return Q, episode_rewards


def gridworld_experiment():
    print("[1] 미끄러운 GridWorld에서 Q-learning (5000 에피소드, α=0.1, ε=0.1, γ=0.9)")
    env = GridWorld(slip_prob=0.2, seed=0)
    Q, _ = q_learning(env, n_episodes=5000, alpha=0.1, gamma=0.9, epsilon=0.1,
                      rng=np.random.default_rng(0))
    learned_policy = Q.argmax(axis=1)
    learned_V = Q.max(axis=1)  # V(s) = max_a Q(s, a)

    optimal_policy, optimal_V, _ = value_iteration(env)  # 3장: 모델을 써서 구한 정답
    print("  (정답) 가치 반복으로 구한 V*와 최적 정책")
    print(env.format_values(optimal_V))
    print(env.format_policy(optimal_policy))
    print("  Q-learning이 경험만으로 배운 V = max_a Q(s, a)와 정책")
    print(env.format_values(learned_V))
    print(env.format_policy(learned_policy))
    # 배운 정책이 실제로 얼마나 좋은지는 3장의 정책 평가로 정확히 잴 수 있다.
    learned_value = policy_evaluation(env, np.eye(env.n_actions)[learned_policy])[env.start]
    print(f"  시작 상태의 가치: 배운 정책 V^π = {learned_value:.3f},"
          f" 최적 정책 V* = {optimal_V[env.start]:.3f}")


def cliff_experiment(n_runs=20, n_episodes=500):
    print(f"\n[2] 절벽 걷기: SARSA vs Q-learning ({n_runs}번 반복 평균, α=0.5, ε=0.1, γ=1)")
    # 한 걸음마다 -1, 절벽(C)에 빠지면 -100을 받고 출발점으로 돌아간다.
    env = GridWorld(CLIFF_MAP, step_reward=-1, goal_reward=-1, cliff_reward=-100, max_steps=1000)
    curves = {}
    for name, algorithm in [("SARSA", sarsa), ("Q-learning", q_learning)]:
        all_rewards = []
        for run in range(n_runs):
            env.reset(seed=run)
            Q, rewards = algorithm(env, n_episodes, alpha=0.5, gamma=1.0, epsilon=0.1,
                                   rng=np.random.default_rng(run))
            all_rewards.append(rewards)
        curves[name] = np.mean(all_rewards, axis=0)
        print(f"  [{name}] 마지막 100 에피소드의 평균 보상 합 {curves[name][-100:].mean():.1f}")
        print(f"  [{name}] 배운 Q를 탐험 없이 따를 때의 경로 (마지막 반복)")
        print(env.format_path(Q.argmax(axis=1)))

    save_plot(curves, "Cliff Walking (epsilon=0.1)", "episode", "sum of rewards per episode",
              "ch04_cliff.png", window=10, ylim=(-100, 0))


if __name__ == "__main__":
    gridworld_experiment()
    cliff_experiment()
