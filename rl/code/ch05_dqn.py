"""5장 실습: DQN으로 CartPole을 푼다.

DQN의 세 가지 핵심 요소
  1. Q 네트워크  : 상태를 넣으면 행동별 Q값을 내놓는 신경망 (Q 테이블 대신)
  2. 경험 리플레이: 경험을 버퍼에 쌓아 두고 무작위로 뽑아서 학습 (연속된 샘플의 상관관계 제거)
  3. 타깃 네트워크: 타깃 계산용 복사본을 따로 두고 천천히 갱신 (계속 움직이는 타깃 문제 완화)

실행: python code/ch05_dqn.py   (CPU에서 1분 안팎)
"""

import copy

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from plotting import save_plot

# ---------------- 하이퍼파라미터 ----------------
ENV_ID = "CartPole-v1"
SEED = 0
TOTAL_STEPS = 50_000        # 환경과 상호작용하는 총 스텝 수
BUFFER_SIZE = 50_000        # 리플레이 버퍼에 담을 최대 경험 수
BATCH_SIZE = 128
GAMMA = 0.99
LEARNING_RATE = 5e-4
LEARNING_STARTS = 1_000     # 버퍼에 경험이 이만큼 쌓인 뒤부터 학습
TAU = 0.005                 # 타깃 네트워크가 매 스텝 온라인 네트워크 쪽으로 따라가는 비율
EPS_START, EPS_END = 1.0, 0.05
EPS_DECAY_STEPS = 10_000    # 이 스텝 동안 ε을 선형으로 줄인다
DOUBLE_DQN = True           # 타깃의 과대평가를 줄이는 Double DQN 사용 여부
EVAL_EVERY = 5_000


class QNetwork(nn.Module):
    """상태 → 행동별 Q값. CartPole에서는 입력 4개, 출력 2개."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class ReplayBuffer:
    """고정 크기 원형 버퍼. 가득 차면 가장 오래된 경험부터 덮어쓴다."""

    def __init__(self, capacity: int, obs_dim: int):
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.capacity, self.index, self.size = capacity, 0, 0

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.index
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.terminated[i] = next_obs, terminated
        self.index = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator):
        idx = rng.integers(0, self.size, size=batch_size)
        return (torch.as_tensor(self.obs[idx]), torch.as_tensor(self.actions[idx]),
                torch.as_tensor(self.rewards[idx]), torch.as_tensor(self.next_obs[idx]),
                torch.as_tensor(self.terminated[idx]))


def epsilon_at(step: int) -> float:
    """ε을 EPS_START에서 EPS_END까지 선형으로 줄인다. 처음엔 많이 탐험하고 점점 활용한다."""
    fraction = min(step / EPS_DECAY_STEPS, 1.0)
    return EPS_START + fraction * (EPS_END - EPS_START)


def greedy_action(q_net: QNetwork, obs) -> int:
    with torch.no_grad():
        q = q_net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
    return int(q.argmax(dim=1).item())


def train_step(q_net, target_net, optimizer, batch) -> float:
    obs, actions, rewards, next_obs, terminated = batch
    # 현재 추정값 Q(s, a): 네트워크 출력 중 실제로 한 행동의 값만 뽑는다.
    q_sa = q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        if DOUBLE_DQN:
            # Double DQN: 다음 행동은 온라인 네트워크로 고르고, 그 가치는 타깃 네트워크로 잰다.
            next_actions = q_net(next_obs).argmax(dim=1, keepdim=True)
            next_q = target_net(next_obs).gather(1, next_actions).squeeze(1)
        else:
            next_q = target_net(next_obs).max(dim=1).values
        # terminated일 때만 미래 가치를 0으로 본다. 시간 제한(truncated)은 진짜 끝이 아니다.
        target = rewards + GAMMA * (1.0 - terminated) * next_q
    loss = F.smooth_l1_loss(q_sa, target)  # Huber 손실: 큰 오차에 덜 민감해서 학습이 안정적
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(q_net.parameters(), max_norm=10.0)
    optimizer.step()
    return loss.item()


def evaluate(q_net: QNetwork, n_episodes: int = 10, seed: int = 10_000) -> float:
    """탐험 없이(ε=0) 정책을 실행한 평균 리턴."""
    env = gym.make(ENV_ID)
    returns = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        total, done = 0.0, False
        while not done:
            obs, reward, terminated, truncated, _ = env.step(greedy_action(q_net, obs))
            total += reward
            done = terminated or truncated
        returns.append(total)
    env.close()
    return float(np.mean(returns))


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    env = gym.make(ENV_ID)
    obs_dim, n_actions = env.observation_space.shape[0], env.action_space.n

    q_net = QNetwork(obs_dim, n_actions)
    target_net = QNetwork(obs_dim, n_actions)
    target_net.load_state_dict(q_net.state_dict())  # 처음엔 똑같이 시작
    optimizer = torch.optim.Adam(q_net.parameters(), lr=LEARNING_RATE)
    buffer = ReplayBuffer(BUFFER_SIZE, obs_dim)

    obs, _ = env.reset(seed=SEED)
    episode_return, episode_returns = 0.0, []
    best_score, best_state = -np.inf, None
    for step in range(1, TOTAL_STEPS + 1):
        # 1) ε-greedy로 행동을 골라 환경에서 한 스텝 진행하고 경험을 저장한다.
        epsilon = epsilon_at(step)
        if rng.random() < epsilon:
            action = int(rng.integers(n_actions))
        else:
            action = greedy_action(q_net, obs)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        buffer.add(obs, action, reward, next_obs, terminated)
        obs = next_obs
        episode_return += reward
        if terminated or truncated:
            episode_returns.append(episode_return)
            episode_return = 0.0
            obs, _ = env.reset()

        # 2) 버퍼에서 무작위 미니배치를 뽑아 Q 네트워크를 학습한다.
        if step >= LEARNING_STARTS:
            train_step(q_net, target_net, optimizer, buffer.sample(BATCH_SIZE, rng))

            # 3) 타깃 네트워크를 온라인 네트워크 쪽으로 조금씩 옮긴다 (soft update).
            #    θ⁻ ← (1 − τ)·θ⁻ + τ·θ.  원래 DQN 논문은 C 스텝마다 통째로 복사했다 (hard update).
            with torch.no_grad():
                for target_param, param in zip(target_net.parameters(), q_net.parameters(), strict=True):
                    target_param.lerp_(param, TAU)

        if step % EVAL_EVERY == 0:
            score = evaluate(q_net)
            if score >= best_score:  # DQN은 성능이 출렁이므로 가장 좋았던 가중치를 기억해 둔다
                best_score, best_state = score, copy.deepcopy(q_net.state_dict())
            print(f"step {step:6d} | ε {epsilon:.2f} | 에피소드 {len(episode_returns):4d}"
                  f" | 최근 10개 학습 리턴 {np.mean(episode_returns[-10:]):6.1f}"
                  f" | 평가 리턴(ε=0) {score:6.1f}")

    env.close()
    # 가중치를 고를 때 쓴 평가 에피소드(seed 10000~)와 겹치지 않는 에피소드 100개로 최종 성능을 잰다.
    final_score = evaluate(q_net, n_episodes=100, seed=20_000)
    q_net.load_state_dict(best_state)
    best_model_score = evaluate(q_net, n_episodes=100, seed=20_000)
    print("\n최종 평가 (100 에피소드, ε=0)")
    print(f"  마지막 가중치: {final_score:.1f} | 학습 중 평가 점수가 가장 높았던 가중치: {best_model_score:.1f}")
    save_plot({"DQN": episode_returns}, "DQN on CartPole-v1", "episode", "episode return",
              "ch05_dqn.png", window=10)


if __name__ == "__main__":
    main()
