"""6장 실습: REINFORCE(몬테카를로 정책 경사)로 CartPole을 푼다.

정책 π_θ(a|s)를 신경망으로 직접 표현하고, 에피소드 하나가 끝날 때마다
    θ ← θ + α · Σ_t ∇_θ log π_θ(a_t|s_t) · (G_t − b)
방향으로 갱신한다. 좋은 결과로 이어진 행동의 확률을 높이고, 나쁜 결과로 이어진 행동의 확률을 낮춘다.

실행: python code/ch06_reinforce.py   (CPU에서 1분 안팎)
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from plotting import save_plot

# ---------------- 하이퍼파라미터 ----------------
ENV_ID = "CartPole-v1"
SEED = 0
MAX_EPISODES = 1500
GAMMA = 0.99
LEARNING_RATE = 5e-3
SOLVED_RETURN = 475  # 최근 100 에피소드 평균이 이 값을 넘으면 '해결'로 본다 (CartPole-v1 기준)


class PolicyNetwork(nn.Module):
    """상태 → 행동 확률분포 π(·|s). 신경망은 로짓을 내놓고, Categorical이 softmax를 적용한다."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_actions))

    def forward(self, obs: torch.Tensor) -> Categorical:
        return Categorical(logits=self.net(obs))


def returns_to_go(rewards: list[float], gamma: float) -> np.ndarray:
    """각 시점의 리턴 G_t = r_{t+1} + γ·G_{t+1}. 행동 이후에 받은 보상만 그 행동의 책임으로 본다."""
    returns = np.zeros(len(rewards), dtype=np.float32)
    g = 0.0
    for t in reversed(range(len(rewards))):
        g = rewards[t] + gamma * g
        returns[t] = g
    return returns


def run_episode(env, policy: PolicyNetwork, seed=None):
    """정책에서 행동을 샘플링하며 에피소드 하나를 실행한다. (log π(a_t|s_t) 목록, 보상 목록)"""
    obs, _ = env.reset(seed=seed)
    log_probs, rewards = [], []
    done = False
    while not done:
        dist = policy(torch.as_tensor(obs, dtype=torch.float32))
        action = dist.sample()                    # 확률적 정책: 행동을 '뽑는다'
        log_probs.append(dist.log_prob(action))   # 나중에 기울기를 구하려고 그래프째 저장
        obs, reward, terminated, truncated, _ = env.step(action.item())
        rewards.append(reward)
        done = terminated or truncated
    return torch.stack(log_probs), rewards


def main():
    torch.manual_seed(SEED)
    env = gym.make(ENV_ID)
    policy = PolicyNetwork(env.observation_space.shape[0], env.action_space.n)
    optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)

    episode_returns = []
    for episode in range(1, MAX_EPISODES + 1):
        log_probs, rewards = run_episode(env, policy, seed=SEED if episode == 1 else None)

        returns = torch.as_tensor(returns_to_go(rewards, GAMMA))
        # 베이스라인: 평균을 빼면 '평균보다 나았던 행동'만 확률이 올라간다.
        # 표준편차로 나누면 에피소드 길이에 따라 기울기 크기가 크게 변하지 않는다.
        advantages = (returns - returns.mean()) / (returns.std() + 1e-8)

        # 경사 '상승'을 하고 싶으므로 목적함수에 마이너스를 붙여 손실로 만든다.
        loss = -(log_probs * advantages).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        episode_returns.append(sum(rewards))
        recent = np.mean(episode_returns[-100:])
        if episode % 50 == 0:
            print(f"에피소드 {episode:4d} | 이번 리턴 {episode_returns[-1]:5.0f} | 최근 100개 평균 {recent:6.1f}")
        if len(episode_returns) >= 100 and recent >= SOLVED_RETURN:
            print(f"에피소드 {episode}에서 해결! 최근 100 에피소드 평균 리턴 {recent:.1f}")
            break

    env.close()
    save_plot({"REINFORCE": episode_returns}, "REINFORCE on CartPole-v1", "episode",
              "episode return", "ch06_reinforce.png", window=20)


if __name__ == "__main__":
    main()
