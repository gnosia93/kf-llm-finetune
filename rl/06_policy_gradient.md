# 6장. 정책 경사: REINFORCE

> 코드: [`code/ch06_reinforce.py`](../code/ch06_reinforce.py)

## 6.1 가치 기반 방법의 한계

4~5장의 방법은 $Q$를 배운 뒤 $\arg\max_a Q(s, a)$로 행동을 고른다. 이 방식에는 몇 가지 약점이 있다.

- **연속 행동**: 행동이 실수 값이면 매 스텝 $\max_a$를 구하는 것 자체가 최적화 문제다.
- **확률적 정책이 최적인 경우**: 가위바위보에서는 셋을 무작위로 섞는 것이 최선이다. argmax로 만든 정책은 항상 결정적이다.
- **급격한 정책 변화**: $Q$값이 조금만 바뀌어도 argmax가 다른 행동으로 바뀌어 정책이 갑자기 달라질 수 있다.

**정책 기반 방법**은 정책 $\pi_\theta(a \mid s)$를 신경망으로 직접 나타내고, 기대 리턴이 커지는 방향으로 $\theta$를 바꾼다.

## 6.2 목적 함수

$$J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[ G_0 \right]$$

$\tau = (s_0, a_0, r_1, s_1, a_1, \dots)$는 정책 $\pi_\theta$로 만든 궤적이다. $J$를 키우고 싶으므로 경사 상승을 한다.

$$\theta \leftarrow \theta + \alpha \nabla_\theta J(\theta)$$

그런데 $J$는 환경을 거쳐서 계산된다. 환경은 미분할 수 없는 블랙박스인데, 어떻게 $\nabla_\theta J$를 구할까?

## 6.3 정책 경사 정리

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[ \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \, G_t \right]$$

환경의 모델이 식에 전혀 나오지 않는다. 정책으로 궤적을 샘플링하고, 각 스텝의 $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$에 그 뒤의 리턴 $G_t$를 곱해 더하면 된다.

### 유도

궤적 $\tau$가 나올 확률을 $P(\tau; \theta)$, 궤적 전체의 보상 합을 $R(\tau)$라 하자.

**1단계: 로그 미분 트릭.** $\nabla_\theta P = P \, \nabla_\theta \log P$ 이므로

$$\nabla_\theta J = \nabla_\theta \sum_\tau P(\tau; \theta) R(\tau) = \sum_\tau P(\tau; \theta) \, \nabla_\theta \log P(\tau; \theta) \, R(\tau) = \mathbb{E}_\tau\left[ \nabla_\theta \log P(\tau; \theta) \, R(\tau) \right]$$

**2단계: 환경 항이 사라진다.** 궤적의 확률은 시작 상태, 정책, 환경 전이의 곱이다.

$$P(\tau; \theta) = p(s_0) \prod_{t} \pi_\theta(a_t \mid s_t) \, p(s_{t+1} \mid s_t, a_t)$$

로그를 취하면 곱이 합이 되고, $p(s_0)$와 $p(s_{t+1} \mid s_t, a_t)$는 $\theta$와 무관하므로 미분하면 0이다.

$$\nabla_\theta \log P(\tau; \theta) = \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

**3단계: 인과성.** 시점 $t$의 행동은 그 이전에 받은 보상에 영향을 줄 수 없다. 그래서 궤적 전체의 보상 $R(\tau)$ 대신 $t$ 이후의 보상 합 $G_t$(reward-to-go)를 써도 기댓값은 같고 분산은 작아진다.

> 엄밀하게 할인된 목적 함수의 기울기에는 $\gamma^t$가 곱해져야 한다. 하지만 실제 구현 대부분은 이 항을 빼고 쓰며, 이 튜토리얼의 코드도 그렇다.

### 직관

$\nabla_\theta \log \pi_\theta(a_t \mid s_t)$는 "상태 $s_t$에서 행동 $a_t$의 확률을 높이는 방향"이다. 여기에 $G_t$를 곱한다. 행동 뒤에 받은 리턴이 크면 그 행동의 확률을 많이 높이고, 작으면 조금만 높이거나(리턴이 음수면) 낮춘다.

지도학습의 분류와 비교하면 이해하기 쉽다. 분류에서는 정답 레이블 $y$에 대해 $\log p_\theta(y \mid x)$를 최대화한다. 정책 경사에서는 "내가 실제로 한 행동"을 레이블 자리에 두고, 그 결과가 얼마나 좋았는지($G_t$)를 가중치로 곱한다.

## 6.4 REINFORCE

정책 경사 정리를 그대로 구현한 알고리즘이 REINFORCE(Williams, 1992)다. 리턴을 실제로 끝까지 받아 보고 쓰므로 몬테카를로 방식이다.

1. 정책 $\pi_\theta$로 에피소드 하나를 실행하며 $(s_t, a_t, r_{t+1})$을 기록한다.
2. 각 시점의 리턴 $G_t$를 계산한다.
3. $\theta \leftarrow \theta + \alpha \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) \, G_t$
4. 1로 돌아간다.

## 6.5 베이스라인으로 분산 줄이기

$G_t$는 분산이 크다. 특히 CartPole은 보상이 모두 +1이라 $G_t$가 항상 양수다. 그러면 모든 행동의 확률을 (정도만 다르게) 높이는 쪽으로 갱신되고, 좋은 행동과 나쁜 행동의 차이가 잡음에 묻힌다.

상태에만 의존하는 값 $b(s_t)$를 빼도 기울기의 기댓값은 변하지 않는다.

$$\nabla_\theta J(\theta) = \mathbb{E}\left[ \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) \left( G_t - b(s_t) \right) \right]$$

빼는 항의 기댓값이 0이기 때문이다.

$$\mathbb{E}_{a \sim \pi_\theta}\left[ \nabla_\theta \log \pi_\theta(a \mid s) \, b(s) \right] = b(s) \sum_a \pi_\theta(a \mid s) \frac{\nabla_\theta \pi_\theta(a \mid s)}{\pi_\theta(a \mid s)} = b(s) \, \nabla_\theta \sum_a \pi_\theta(a \mid s) = b(s) \, \nabla_\theta 1 = 0$$

베이스라인을 빼면 "평균보다 나았던 행동"은 확률이 오르고 "평균보다 못했던 행동"은 확률이 내려간다. 가장 좋은 베이스라인 후보는 상태 가치 $V(s)$이고, 이것이 7장 액터-크리틱의 출발점이다.

이 코드는 더 간단한 방법을 쓴다. 한 에피소드 안의 리턴에서 평균을 빼고 표준편차로 나눈다(리턴 정규화). PyTorch 공식 REINFORCE 예제도 쓰는 방법이다. 같은 에피소드의 리턴으로 계산하므로 엄밀한 의미의 베이스라인은 아니지만, 실제로는 잘 동작한다. 표준편차로 나누면 에피소드 길이에 따라 기울기 크기가 크게 달라지는 것도 막는다.

## 6.6 PyTorch 구현

### 정책 네트워크

```python
class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_actions))

    def forward(self, obs: torch.Tensor) -> Categorical:
        return Categorical(logits=self.net(obs))
```

신경망은 행동별 점수(로짓)를 내고, `Categorical`이 softmax로 확률분포를 만든다. `dist.sample()`로 행동을 뽑고, `dist.log_prob(action)`으로 $\log \pi_\theta(a \mid s)$를 얻는다. DQN과 달리 학습 중에도 따로 탐험 장치(ε)가 필요 없다. 정책 자체가 확률적이어서 저절로 여러 행동을 시도한다.

### 에피소드 실행과 갱신

```python
def run_episode(env, policy, seed=None):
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
```

```python
returns = torch.as_tensor(returns_to_go(rewards, GAMMA))
advantages = (returns - returns.mean()) / (returns.std() + 1e-8)
loss = -(log_probs * advantages).sum()
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

| 수식 | 코드 |
|---|---|
| $\log \pi_\theta(a_t \mid s_t)$ | `dist.log_prob(action)` |
| $G_t$ | `returns_to_go(rewards, GAMMA)` |
| $G_t - b$ (정규화 포함) | `(returns - returns.mean()) / (returns.std() + 1e-8)` |
| $\sum_t \log \pi_\theta(a_t \mid s_t)(G_t - b)$ | `(log_probs * advantages).sum()` |
| 경사 상승 | 위 값에 마이너스를 붙여 `loss`로 두고 경사 하강 |

PyTorch 옵티마이저는 손실을 **최소화**한다. 우리는 $J$를 **최대화**하고 싶으므로 마이너스를 붙인 값을 손실로 쓴다. 이 "손실"의 값 자체에는 지도학습의 손실 같은 의미가 없다. 기울기의 방향만 의미가 있으므로, 학습이 잘 되는지는 손실이 아니라 리턴으로 판단해야 한다.

## 6.7 실행 결과

```bash
python code/ch06_reinforce.py
```

```
에피소드   50 | 이번 리턴    22 | 최근 100개 평균   35.4
에피소드  100 | 이번 리턴   109 | 최근 100개 평균   62.3
에피소드  150 | 이번 리턴   150 | 최근 100개 평균   96.2
에피소드  200 | 이번 리턴    17 | 최근 100개 평균  132.9
에피소드  250 | 이번 리턴   223 | 최근 100개 평균  184.1
에피소드  300 | 이번 리턴   186 | 최근 100개 평균  241.0
에피소드  350 | 이번 리턴    16 | 최근 100개 평균  273.0
에피소드  400 | 이번 리턴    13 | 최근 100개 평균  190.4
에피소드  450 | 이번 리턴   184 | 최근 100개 평균  140.9
에피소드  500 | 이번 리턴   155 | 최근 100개 평균  187.8
에피소드  550 | 이번 리턴   218 | 최근 100개 평균  185.5
에피소드  600 | 이번 리턴   271 | 최근 100개 평균  207.7
에피소드  650 | 이번 리턴   266 | 최근 100개 평균  271.1
에피소드  700 | 이번 리턴   500 | 최근 100개 평균  378.3
에피소드 748에서 해결! 최근 100 에피소드 평균 리턴 477.0
```

![REINFORCE 학습 곡선 (20 에피소드 이동 평균)](../outputs/ch06_reinforce.png)

### 결과 읽기

- 748번째 에피소드에서 최근 100 에피소드 평균이 475를 넘어 해결됐다.
- 그래프(20 에피소드 이동 평균)를 보면 300~340 에피소드에 리턴이 400 넘게 올랐다가, 370~390 에피소드에는 100 근처까지 떨어진다. 에피소드 하나로 계산한 기울기는 잡음이 크고, 한 번의 큰 갱신이 잘 배운 정책을 망가뜨릴 수 있다. 정책이 나빠지면 나쁜 데이터만 모이므로 회복하는 데도 오래 걸린다. 7장의 PPO가 해결하려는 문제다.
- 해결할 때까지 환경과 164,031 스텝을 상호작용했다. 5장의 DQN이 40,000 스텝에서 평가 리턴 500에 처음 도달한 것과 비교하면 몇 배 많다. 에피소드를 한 번 학습에 쓰고 버리기 때문이다.
- 학습률은 결과에 큰 영향을 준다. 시드 0~3에서 `LEARNING_RATE = 5e-3`은 모두 408~787 에피소드 사이에 해결했지만, `1e-2`로 올리면 4개 중 2개가 1500 에피소드 안에 해결하지 못했다.

## 6.8 REINFORCE의 한계

- 리턴 $G_t$의 분산이 커서 학습이 들쭉날쭉하다.
- 에피소드가 끝나야 갱신할 수 있다.
- 지금 정책으로 모은 데이터를 한 번만 쓴다(온폴리시).
- 한 번의 갱신이 너무 크면 성능이 무너질 수 있고, 그래서 학습률에 민감하다.

## 연습 문제

1. 베이스라인을 빼 보라. `advantages = returns`로 바꾸면 학습 속도와 안정성이 어떻게 달라지는가?
2. 에피소드 여러 개(예: 5개)를 모아 손실을 합친 뒤 한 번에 갱신하도록 바꿔 보라. 기울기의 잡음이 줄어든다.
3. `GAMMA`를 1.0으로 바꿔 보라.
4. `ENV_ID = "Acrobot-v1"`로 바꿔 보라. 이때 `SOLVED_RETURN`도 −100으로 바꿔야 한다.

다음 장: [7장. 액터-크리틱과 PPO](07_actor_critic_ppo.md)
