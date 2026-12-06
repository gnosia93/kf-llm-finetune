"""7장 실습: PPO(Proximal Policy Optimization)로 CartPole을 푼다.

한 번의 '업데이트'는 다음 세 단계로 이뤄진다.
  1. 롤아웃: 현재 정책으로 ROLLOUT_STEPS 스텝의 경험을 모은다.
  2. GAE   : 크리틱 V(s)를 이용해 각 스텝의 어드밴티지 A_t를 계산한다.
  3. 학습  : 클리핑된 목적함수로, 모은 데이터를 여러 에폭에 걸쳐 미니배치로 학습한다.

실행: python code/ch07_ppo.py   (CPU에서 1분 안팎)
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from plotting import save_plot

# ---------------- 하이퍼파라미터 ----------------
ENV_ID = "CartPole-v1"
SEED = 0
TOTAL_STEPS = 100_000
ROLLOUT_STEPS = 2048     # 업데이트 한 번에 쓸 경험의 양
GAMMA = 0.99
GAE_LAMBDA = 0.95        # GAE의 λ: 0이면 1-스텝 TD, 1이면 몬테카를로에 가깝다
UPDATE_EPOCHS = 10       # 같은 롤아웃 데이터를 몇 번 재사용할지
MINIBATCH_SIZE = 64
CLIP_EPS = 0.2           # 정책 비율 r_t를 [1-ε, 1+ε] 안으로 제한
VALUE_COEF = 0.5         # 손실에서 가치 함수 항의 가중치
ENTROPY_COEF = 0.01      # 엔트로피 보너스: 정책이 너무 빨리 결정적으로 굳지 않게 한다
LEARNING_RATE = 3e-4
MAX_GRAD_NORM = 0.5


class ActorCritic(nn.Module):
    """액터: 상태 → 행동 분포 π(·|s),  크리틱: 상태 → 가치 V(s). 두 신경망은 따로 둔다."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def dist(self, obs: torch.Tensor) -> Categorical:
        return Categorical(logits=self.actor(obs))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


def compute_gae(rewards, values, dones, last_value, gamma=GAMMA, lam=GAE_LAMBDA):
    """GAE(λ) 어드밴티지와 크리틱 학습용 타깃(리턴)을 계산한다.

    dones[t] = 1 이면 t 스텝에서 에피소드가 끝났으므로 그 뒤의 가치를 이어 붙이지 않는다.
    """
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(n)):
        next_value = last_value if t == n - 1 else values[t + 1]
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * not_done - values[t]  # TD 오차 δ_t
        gae = delta + gamma * lam * not_done * gae                      # A_t = δ_t + γλ·A_{t+1}
        advantages[t] = gae
    return advantages, advantages + values  # 리턴 타깃 = A_t + V(s_t)


def ppo_update(agent, optimizer, obs, actions, old_log_probs, advantages, returns):
    """모은 롤아웃으로 UPDATE_EPOCHS 에폭 동안 미니배치 학습을 한다."""
    stats = []
    for _ in range(UPDATE_EPOCHS):
        for idx in torch.randperm(len(obs)).split(MINIBATCH_SIZE):
            dist = agent.dist(obs[idx])
            log_ratio = dist.log_prob(actions[idx]) - old_log_probs[idx]
            ratio = log_ratio.exp()                     # r_t(θ) = π_θ(a|s) / π_θ_old(a|s)

            adv = advantages[idx]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # 미니배치 안에서 정규화

            # 클리핑된 대리 목적함수: 두 값 중 작은(비관적인) 쪽을 택한다.
            surrogate1 = ratio * adv
            surrogate2 = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * adv
            policy_loss = -torch.min(surrogate1, surrogate2).mean()
            value_loss = F.mse_loss(agent.value(obs[idx]), returns[idx])
            entropy = dist.entropy().mean()
            loss = policy_loss + VALUE_COEF * value_loss - ENTROPY_COEF * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), MAX_GRAD_NORM)
            optimizer.step()

            with torch.no_grad():  # 학습 상태를 살펴보기 위한 값
                approx_kl = ((ratio - 1) - log_ratio).mean().item()
                clip_frac = ((ratio - 1).abs() > CLIP_EPS).float().mean().item()
            stats.append((approx_kl, clip_frac))
    return np.mean(stats, axis=0)


def evaluate(agent, n_episodes: int = 20, seed: int = 10_000) -> float:
    """가장 확률이 높은 행동만 고르는(탐욕적) 정책의 평균 리턴."""
    env = gym.make(ENV_ID)
    returns = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        total, done = 0.0, False
        while not done:
            with torch.no_grad():
                action = agent.dist(torch.as_tensor(obs, dtype=torch.float32)).probs.argmax().item()
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
        returns.append(total)
    env.close()
    return float(np.mean(returns))


def main():
    torch.manual_seed(SEED)
    env = gym.make(ENV_ID)
    obs_dim, n_actions = env.observation_space.shape[0], env.action_space.n
    agent = ActorCritic(obs_dim, n_actions)
    optimizer = torch.optim.Adam(agent.parameters(), lr=LEARNING_RATE, eps=1e-5)

    # 롤아웃 저장 공간
    obs_buf = np.zeros((ROLLOUT_STEPS, obs_dim), dtype=np.float32)
    action_buf = np.zeros(ROLLOUT_STEPS, dtype=np.int64)
    log_prob_buf = np.zeros(ROLLOUT_STEPS, dtype=np.float32)
    reward_buf = np.zeros(ROLLOUT_STEPS, dtype=np.float32)
    done_buf = np.zeros(ROLLOUT_STEPS, dtype=np.float32)
    value_buf = np.zeros(ROLLOUT_STEPS, dtype=np.float32)

    obs, _ = env.reset(seed=SEED)
    episode_return, episode_returns = 0.0, []
    n_updates = TOTAL_STEPS // ROLLOUT_STEPS
    for update in range(1, n_updates + 1):
        # ---- 1) 롤아웃: 현재 정책으로 경험 모으기 ----
        for t in range(ROLLOUT_STEPS):
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                dist = agent.dist(obs_tensor)
                action = dist.sample()
                value = agent.value(obs_tensor)
            next_obs, reward, terminated, truncated, _ = env.step(action.item())
            episode_return += reward
            if truncated and not terminated:
                # 시간 제한으로 잘린 경우: 이어졌다면 받았을 미래 보상을 V(마지막 상태)로 채운다.
                with torch.no_grad():
                    reward += GAMMA * agent.value(torch.as_tensor(next_obs, dtype=torch.float32)).item()
            obs_buf[t], action_buf[t], log_prob_buf[t] = obs, action.item(), dist.log_prob(action).item()
            reward_buf[t], value_buf[t], done_buf[t] = reward, value.item(), float(terminated or truncated)
            obs = next_obs
            if terminated or truncated:
                episode_returns.append(episode_return)
                episode_return = 0.0
                obs, _ = env.reset()

        # ---- 2) GAE로 어드밴티지 계산 ----
        with torch.no_grad():
            last_value = agent.value(torch.as_tensor(obs, dtype=torch.float32)).item()
        advantages, returns = compute_gae(reward_buf, value_buf, done_buf, last_value)

        # ---- 3) PPO 학습 ----
        approx_kl, clip_frac = ppo_update(
            agent, optimizer,
            torch.as_tensor(obs_buf), torch.as_tensor(action_buf), torch.as_tensor(log_prob_buf),
            torch.as_tensor(advantages), torch.as_tensor(returns),
        )
        if update % 4 == 0 or update == n_updates:
            print(f"step {update * ROLLOUT_STEPS:6d} | 에피소드 {len(episode_returns):4d}"
                  f" | 최근 20개 리턴 {np.mean(episode_returns[-20:]):6.1f}"
                  f" | approx_kl {approx_kl:.4f} | clip_frac {clip_frac:.2f}")

    env.close()
    print(f"\n최종 평가 (탐욕적 행동, 100 에피소드): 평균 리턴 {evaluate(agent, 100):.1f}")
    save_plot({"PPO": episode_returns}, "PPO on CartPole-v1", "episode", "episode return",
              "ch07_ppo.png", window=10)


if __name__ == "__main__":
    main()
