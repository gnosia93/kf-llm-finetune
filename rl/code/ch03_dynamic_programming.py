"""3장 실습: 동적 계획법(정책 평가, 정책 반복, 가치 반복)으로 GridWorld를 푼다.

동적 계획법은 환경의 모델 p(s', r | s, a)를 안다고 가정한다 (env.transitions 사용).

실행: python code/ch03_dynamic_programming.py
"""

import itertools

import numpy as np

from ch01_random_agent import discounted_return, run_episode
from gridworld import GridWorld

GAMMA = 0.9
THETA = 1e-10  # 한 번 훑는 동안 가치 변화가 이보다 작으면 수렴했다고 본다


def states_to_update(env) -> list[int]:
    """가치를 계산할 상태: 벽과 종료 상태를 뺀 나머지 칸."""
    return [s for s in range(env.n_states) if not env.is_wall(s) and not env.is_terminal(s)]


def q_values(env, V, state, gamma=GAMMA) -> np.ndarray:
    """모든 행동에 대해 Q(s, a) = Σ p(s', r | s, a) · [r + γ·V(s')] 를 계산한다."""
    q = np.zeros(env.n_actions)
    for action in range(env.n_actions):
        for prob, next_state, reward, terminated in env.transitions(state, action):
            # 에피소드가 끝나면 더 받을 보상이 없으므로 V(s')를 더하지 않는다.
            future = 0.0 if terminated else gamma * V[next_state]
            q[action] += prob * (reward + future)
    return q


def policy_evaluation(env, policy, gamma=GAMMA, theta=THETA) -> np.ndarray:
    """반복 정책 평가: 벨만 기대 방정식을 수렴할 때까지 반복 적용해 V^π를 구한다.

    policy[s, a] = π(a|s)  (상태 수 x 행동 수 크기의 확률 행렬)
    """
    V = np.zeros(env.n_states)
    while True:
        delta = 0.0
        for s in states_to_update(env):
            v_new = policy[s] @ q_values(env, V, s, gamma)  # V(s) = Σ_a π(a|s)·Q(s, a)
            delta = max(delta, abs(v_new - V[s]))
            V[s] = v_new
        if delta < theta:
            return V


def greedy_policy(env, V, gamma=GAMMA) -> np.ndarray:
    """V를 기준으로 각 상태에서 Q(s, a)가 가장 큰 행동을 고르는 결정적 정책."""
    policy = np.zeros(env.n_states, dtype=int)
    for s in states_to_update(env):
        policy[s] = int(np.argmax(q_values(env, V, s, gamma)))
    return policy


def policy_iteration(env, gamma=GAMMA):
    """정책 평가와 정책 개선을 정책이 더 바뀌지 않을 때까지 번갈아 한다."""
    policy = np.zeros(env.n_states, dtype=int)  # 시작 정책: 모든 상태에서 '위로'
    for iteration in itertools.count(1):
        # 1) 정책 평가: 현재 정책의 가치 V^π
        V = policy_evaluation(env, np.eye(env.n_actions)[policy], gamma)
        # 2) 정책 개선: V^π에 대해 탐욕적으로 행동을 바꾼다
        stable = True
        for s in states_to_update(env):
            q = q_values(env, V, s, gamma)
            best = int(np.argmax(q))
            # 확실히 더 좋을 때만 바꾼다. 동점인 행동 사이를 끝없이 오가는 것을 막는다.
            if q[best] > q[policy[s]] + 1e-9:
                policy[s] = best
                stable = False
        if stable:
            return policy, V, iteration


def value_iteration(env, gamma=GAMMA, theta=THETA):
    """벨만 최적 방정식 V(s) = max_a Q(s, a)를 수렴할 때까지 반복 적용한다."""
    V = np.zeros(env.n_states)
    for sweep in itertools.count(1):
        delta = 0.0
        for s in states_to_update(env):
            v_new = q_values(env, V, s, gamma).max()
            delta = max(delta, abs(v_new - V[s]))
            V[s] = v_new
        if delta < theta:
            return greedy_policy(env, V, gamma), V, sweep


def simulate(env, policy, n_episodes=5000) -> float:
    """정책을 실제로 실행해 평균 리턴을 잰다. V(시작 상태)와 같아야 한다."""
    returns = [discounted_return(run_episode(env, lambda s: policy[s])[0], GAMMA)
               for _ in range(n_episodes)]
    return float(np.mean(returns))


def main():
    env = GridWorld(seed=0)

    print("[1] 무작위 정책의 가치 V^π (정책 평가)")
    uniform = np.full((env.n_states, env.n_actions), 1.0 / env.n_actions)
    V_random = policy_evaluation(env, uniform)
    print(env.format_values(V_random))

    print("\n[2] 정책 반복")
    pi_policy, pi_V, n_iterations = policy_iteration(env)
    print(f"  정책 반복 {n_iterations}번 만에 수렴")
    print(env.format_values(pi_V))
    print(env.format_policy(pi_policy))

    print("\n[3] 가치 반복")
    vi_policy, vi_V, n_sweeps = value_iteration(env)
    print(f"  상태 공간을 {n_sweeps}번 훑어서 수렴")
    print(f"  정책 반복과의 V 차이(최댓값): {np.abs(vi_V - pi_V).max():.1e}")

    print("\n[4] 미끄러운 GridWorld (20% 확률로 옆으로 미끄러짐)")
    slippery = GridWorld(slip_prob=0.2, seed=0)
    slip_policy, slip_V, _ = value_iteration(slippery)
    print(slippery.format_values(slip_V))
    print(slippery.format_policy(slip_policy))

    print("\n[5] V*(시작 상태)는 '최적 정책을 따를 때 기대 리턴'이다. 시뮬레이션으로 확인:")
    for name, world, policy, V in [("미끄러짐 없음", env, vi_policy, vi_V),
                                   ("미끄러짐 20%", slippery, slip_policy, slip_V)]:
        print(f"  {name}: V*(시작) = {V[world.start]:.3f}, 5000 에피소드 평균 리턴 = {simulate(world, policy):.3f}")


if __name__ == "__main__":
    main()
