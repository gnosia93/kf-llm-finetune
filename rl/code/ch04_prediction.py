"""4장 실습 1: 몬테카를로(MC)와 TD(0)로 무작위 정책의 가치 V^π를 추정한다.

모델(env.transitions)은 쓰지 않고, 환경과 상호작용한 경험만으로 배운다.
3장의 정책 평가로 구한 정답 V^π와 비교해 오차가 줄어드는 모습을 본다.

실행: python code/ch04_prediction.py
"""

import numpy as np

from ch03_dynamic_programming import policy_evaluation, states_to_update
from gridworld import GridWorld
from plotting import save_plot

GAMMA = 0.9
N_EPISODES = 1000
N_RUNS = 20           # 무작위성 때문에 여러 번 반복해서 평균을 낸다
ALPHAS = [0.05, 0.1]  # 학습률
CHECKPOINTS = [10, 100, 300, 1000]


def mc_update(V, episode, alpha, gamma=GAMMA):
    """MC: 에피소드가 끝난 뒤, 각 상태의 가치를 실제로 받은 리턴 G_t 쪽으로 옮긴다.

    episode = [(s_0, r_1), (s_1, r_2), ...]
    """
    g = 0.0
    for state, reward in reversed(episode):
        g = reward + gamma * g                    # G_t = r_{t+1} + γ·G_{t+1}
        V[state] += alpha * (g - V[state])


def td_update(V, state, reward, next_state, terminated, alpha, gamma=GAMMA):
    """TD(0): 한 스텝마다, 가치를 'r + γ·V(s')' 쪽으로 옮긴다 (부트스트래핑)."""
    target = reward if terminated else reward + gamma * V[next_state]
    V[state] += alpha * (target - V[state])       # (target - V[state])가 TD 오차 δ


def learn(env, method, alpha, rng, true_V, eval_states):
    """무작위 정책으로 N_EPISODES개 에피소드를 겪으며 V를 학습하고, 에피소드마다 오차를 기록한다."""
    V = np.zeros(env.n_states)
    errors = []
    for _ in range(N_EPISODES):
        state, _ = env.reset()
        episode = []
        while True:
            action = int(rng.integers(env.n_actions))
            next_state, reward, terminated, truncated, _ = env.step(action)
            if method == "TD":
                td_update(V, state, reward, next_state, terminated, alpha)
            episode.append((state, reward))
            state = next_state
            if terminated or truncated:
                break
        if method == "MC":
            mc_update(V, episode, alpha)
        rmse = np.sqrt(np.mean((V[eval_states] - true_V[eval_states]) ** 2))
        errors.append(rmse)
    return V, np.array(errors)


def main():
    env = GridWorld()
    eval_states = states_to_update(env)
    uniform = np.full((env.n_states, env.n_actions), 1.0 / env.n_actions)
    true_V = policy_evaluation(env, uniform)  # 3장의 동적 계획법으로 구한 정답

    curves = {}
    print(f"무작위 정책의 V 추정 오차(RMSE), {N_RUNS}번 반복 평균 (열: 학습한 에피소드 수)")
    print(" " * 19 + "  ".join(f"{n:>5}" for n in CHECKPOINTS))
    for alpha in ALPHAS:
        for method in ["MC", "TD"]:
            all_errors = []
            for run in range(N_RUNS):
                env.reset(seed=run)
                _, errors = learn(env, method, alpha, np.random.default_rng(run), true_V, eval_states)
                all_errors.append(errors)
            mean_errors = np.mean(all_errors, axis=0)
            label = f"{method} alpha={alpha}"
            curves[label] = mean_errors
            picks = "  ".join(f"{mean_errors[n - 1]:.3f}" for n in CHECKPOINTS)
            print(f"  {label:<15}  {picks}")

    save_plot(curves, "MC vs TD(0): random policy evaluation", "episode", "RMS error",
              "ch04_prediction.png")


if __name__ == "__main__":
    main()
