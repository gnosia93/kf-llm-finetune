# 5장. DQN: 신경망으로 Q 함수 근사하기

> 코드: [`code/ch05_dqn.py`](../code/ch05_dqn.py)

## 5.1 왜 함수 근사가 필요한가

4장의 $Q$ 테이블은 (상태, 행동) 쌍마다 칸 하나를 둔다. CartPole의 상태는 실수 네 개라서 이런 표를 만들 수 없다. 각 값을 구간으로 잘라 칸을 만들 수는 있지만, 상태의 차원이 늘면 칸 수가 기하급수적으로 늘어난다. 또 표의 칸끼리는 정보를 나누지 못해서, 아주 비슷한 두 상태라도 각각 따로 경험해야 한다.

해결책은 $Q$를 파라미터 $\theta$를 가진 함수 $Q(s, a; \theta)$로 근사하는 것이다. 신경망이 상태를 입력받아 행동마다 $Q$값을 하나씩 출력한다. 비슷한 상태에는 비슷한 값을 내도록 **일반화(generalization)** 되므로, 겪어 보지 않은 상태에서도 그럴듯한 값을 낸다.

```
상태 s (4개)  →  [Linear 128] → ReLU → [Linear 128] → ReLU → [Linear 2]  →  Q(s, 왼쪽), Q(s, 오른쪽)
```

## 5.2 CartPole 환경

카트 위에 세운 막대가 쓰러지지 않도록 카트를 좌우로 미는 문제다.

| 항목 | 내용 |
|---|---|
| 상태 | 카트 위치, 카트 속도, 막대 각도, 막대 각속도 (실수 4개) |
| 행동 | 0: 왼쪽으로 밀기, 1: 오른쪽으로 밀기 |
| 보상 | 매 스텝 +1 (쓰러지는 스텝 포함) |
| 종료 (`terminated`) | 막대가 12°보다 많이 기울거나, 카트가 중심에서 2.4보다 멀어짐 |
| 잘림 (`truncated`) | 500 스텝 |
| 해결 기준 | 100 에피소드 평균 리턴 475 이상 (`env.spec.reward_threshold`) |

```python
import gymnasium as gym
env = gym.make("CartPole-v1")
obs, info = env.reset(seed=0)   # obs: [0.0137, -0.0230, -0.0459, -0.0483]
```

## 5.3 Q-learning을 그대로 신경망으로 바꾸면

Q-learning의 갱신식을 손실 함수로 바꾸면 이렇게 된다.

$$L(\theta) = \Big( \underbrace{r + \gamma \max_{a'} Q(s', a'; \theta)}_{\text{타깃}} - Q(s, a; \theta) \Big)^2$$

매 스텝 방금 겪은 경험 하나로 이 손실에 경사 하강을 하면, 학습이 불안정하고 자주 발산한다. 이유는 다음과 같다.

1. **연속된 샘플의 상관관계**: 연속된 스텝의 상태는 거의 같다. 경사 하강법은 데이터가 서로 독립이라고 가정하는데, 비슷한 데이터로 연달아 학습하면 최근 상황에 과적합되고 이전에 배운 것을 잊는다.
2. **움직이는 타깃**: 타깃에도 $\theta$가 들어 있다. $Q(s, a)$를 타깃 쪽으로 옮기려고 $\theta$를 바꾸면 타깃도 같이 움직인다. 비슷한 상태를 공유하는 신경망에서는 이 효과가 크다.
3. **치명적 삼총사(deadly triad)**: 함수 근사, 부트스트래핑, 오프폴리시 학습이 함께 있으면 가치 추정이 발산할 수 있다(Sutton & Barto 11.3절). Q-learning에 신경망을 쓰면 셋이 모두 들어간다.

## 5.4 DQN의 해결책

DeepMind의 DQN(Mnih et al., 2015)은 화면 픽셀만 보고 아타리 게임 49개를 학습했다. 핵심은 위 문제를 줄이는 두 가지 장치다.

### 경험 리플레이 (experience replay)

경험 $(s, a, r, s', \text{terminated})$를 버퍼에 저장해 두고, 학습할 때는 버퍼에서 무작위로 미니배치를 뽑는다.

- 서로 다른 시점의 경험이 섞이므로 상관관계가 깨진다.
- 경험 하나를 여러 번 학습에 쓸 수 있다.
- Q-learning이 오프폴리시라서 가능한 방법이다. 버퍼의 경험은 과거의 (지금보다 못한) 정책이 만든 것이지만, Q-learning의 타깃은 어떤 정책이 데이터를 만들었는지와 상관없다.

```python
class ReplayBuffer:
    """고정 크기 원형 버퍼. 가득 차면 가장 오래된 경험부터 덮어쓴다."""

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.index
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.terminated[i] = next_obs, terminated
        self.index = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        idx = rng.integers(0, self.size, size=batch_size)
        ...
```

### 타깃 네트워크 (target network)

타깃을 계산할 때는 $Q$ 네트워크의 복사본 $\theta^-$를 쓴다.

$$y = r + \gamma \max_{a'} Q(s', a'; \theta^-)$$

$\theta^-$는 천천히만 바뀌므로, 학습하는 동안 타깃이 거의 고정된 것처럼 동작한다. 원 논문은 $C$ 스텝마다 $\theta$를 $\theta^-$에 통째로 복사했다(hard update). 이 코드는 매 스텝 조금씩 따라가게 하는 soft update를 쓴다. PyTorch 공식 DQN 튜토리얼과 같은 방식이다.

$$\theta^- \leftarrow (1 - \tau)\,\theta^- + \tau\,\theta, \qquad \tau = 0.005$$

```python
with torch.no_grad():
    for target_param, param in zip(target_net.parameters(), q_net.parameters(), strict=True):
        target_param.lerp_(param, TAU)   # target + TAU * (param - target)
```

### 그 밖의 안정화 장치

- **Huber 손실**(`F.smooth_l1_loss`): 오차가 작을 때는 제곱 손실, 클 때는 절댓값 손실처럼 동작한다. 가끔 나오는 큰 오차 때문에 기울기가 폭발하지 않는다.
- **기울기 클리핑**(`clip_grad_norm_`): 기울기 크기의 상한을 둔다.
- **ε 선형 감소**: 처음 10,000 스텝 동안 ε을 1.0에서 0.05로 줄인다. 처음에는 $Q$가 엉터리이므로 거의 무작위로 움직이고, 점점 배운 것을 활용한다.
- **Double DQN**(van Hasselt et al., 2016): $\max$는 잡음이 섞인 추정값 중 가장 큰 것을 고르므로 $Q$를 체계적으로 과대평가한다. 행동 선택은 온라인 네트워크 $\theta$로, 그 행동의 가치는 타깃 네트워크 $\theta^-$로 나눠서 잰다.

$$y = r + \gamma \, Q\big(s', \arg\max_{a'} Q(s', a'; \theta);\ \theta^-\big)$$

## 5.5 코드 살펴보기

### 학습 단계

```python
def train_step(q_net, target_net, optimizer, batch) -> float:
    obs, actions, rewards, next_obs, terminated = batch
    # 현재 추정값 Q(s, a): 네트워크 출력 중 실제로 한 행동의 값만 뽑는다.
    q_sa = q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        if DOUBLE_DQN:
            next_actions = q_net(next_obs).argmax(dim=1, keepdim=True)
            next_q = target_net(next_obs).gather(1, next_actions).squeeze(1)
        else:
            next_q = target_net(next_obs).max(dim=1).values
        target = rewards + GAMMA * (1.0 - terminated) * next_q
    loss = F.smooth_l1_loss(q_sa, target)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(q_net.parameters(), max_norm=10.0)
    optimizer.step()
    return loss.item()
```

| 수식 | 코드 |
|---|---|
| $Q(s, a; \theta)$ | `q_net(obs).gather(1, actions.unsqueeze(1))`: 출력 2개 중 실제로 한 행동의 값 |
| $\arg\max_{a'} Q(s', a'; \theta)$ | `q_net(next_obs).argmax(dim=1)` |
| $Q(s', \cdot\,; \theta^-)$ | `target_net(next_obs)` |
| 종료면 미래 가치 0 | `(1.0 - terminated)` |
| 타깃은 상수로 취급 | `torch.no_grad()`: 타깃 쪽으로는 기울기가 흐르지 않는다 |

`terminated`만 저장하고 `truncated`는 저장하지 않는다는 점에 주목하자. CartPole에서 500 스텝을 버텨서 잘린 경우에 `terminated`로 저장하면, 네트워크는 "잘 서 있는 상태인데 미래 가치가 0"이라는 잘못된 타깃을 배운다.

### 전체 루프

```python
for step in range(1, TOTAL_STEPS + 1):
    # 1) ε-greedy로 행동을 골라 환경에서 한 스텝 진행하고 경험을 저장한다.
    epsilon = epsilon_at(step)
    if rng.random() < epsilon:
        action = int(rng.integers(n_actions))
    else:
        action = greedy_action(q_net, obs)
    next_obs, reward, terminated, truncated, _ = env.step(action)
    buffer.add(obs, action, reward, next_obs, terminated)
    ...
    # 2) 버퍼에서 무작위 미니배치를 뽑아 Q 네트워크를 학습한다.
    if step >= LEARNING_STARTS:
        train_step(q_net, target_net, optimizer, buffer.sample(BATCH_SIZE, rng))
        # 3) 타깃 네트워크를 온라인 네트워크 쪽으로 조금씩 옮긴다 (soft update).
        ...
```

4장의 Q-learning 루프와 같은 모양이다. 한 줄짜리 테이블 갱신이 "버퍼에 저장 → 미니배치 샘플 → 손실 계산 → 경사 하강"으로 바뀌었을 뿐이다.

## 5.6 실행 결과

```bash
python code/ch05_dqn.py
```

```
step   5000 | ε 0.53 | 에피소드  137 | 최근 10개 학습 리턴   58.0 | 평가 리턴(ε=0)  238.9
step  10000 | ε 0.05 | 에피소드  196 | 최근 10개 학습 리턴  135.1 | 평가 리턴(ε=0)  147.2
step  15000 | ε 0.05 | 에피소드  244 | 최근 10개 학습 리턴   92.4 | 평가 리턴(ε=0)  156.9
step  20000 | ε 0.05 | 에피소드  304 | 최근 10개 학습 리턴   80.4 | 평가 리턴(ε=0)   85.5
step  25000 | ε 0.05 | 에피소드  380 | 최근 10개 학습 리턴   68.5 | 평가 리턴(ε=0)   69.1
step  30000 | ε 0.05 | 에피소드  452 | 최근 10개 학습 리턴   70.0 | 평가 리턴(ε=0)   93.3
step  35000 | ε 0.05 | 에피소드  491 | 최근 10개 학습 리턴  220.9 | 평가 리턴(ε=0)  309.3
step  40000 | ε 0.05 | 에피소드  511 | 최근 10개 학습 리턴  249.5 | 평가 리턴(ε=0)  500.0
step  45000 | ε 0.05 | 에피소드  525 | 최근 10개 학습 리턴  396.8 | 평가 리턴(ε=0)  146.4
step  50000 | ε 0.05 | 에피소드  545 | 최근 10개 학습 리턴  276.7 | 평가 리턴(ε=0)  332.1

최종 평가 (100 에피소드, ε=0)
  마지막 가중치: 309.5 | 학습 중 평가 점수가 가장 높았던 가중치: 500.0
```

"학습 리턴"은 탐험(ε)을 섞어 학습하는 동안 받은 리턴이고, "평가 리턴"은 탐험 없이 $Q$가 가장 큰 행동만 고른 10 에피소드의 평균이다.

![DQN 학습 곡선](../outputs/ch05_dqn.png)

### 결과 읽기

- 20,000~30,000 스텝 구간에는 평가 리턴이 70~90대로 오히려 낮아졌다가, 35,000 스텝 이후 빠르게 오른다. 40,000 스텝에서 평가 리턴 500(만점)에 처음 도달했다.
- 45,000 스텝에서는 다시 146으로 떨어졌다. **DQN의 성능이 이렇게 출렁이는 것은 흔한 일이다.** 정책이 좋아지면 버퍼에는 막대가 잘 서 있는 경험만 쌓이고, 네트워크는 막대가 쓰러지기 직전 상황의 $Q$값을 잊어버린다. 그러면 다시 실패하고, 실패한 경험이 쌓이면 다시 배운다.
- 그래서 학습 중 평가 점수가 가장 높았던 가중치를 따로 저장해 두었다. 실무에서도 흔히 쓰는 방법이다. 이 가중치는 새로운 100 에피소드에서 평균 500.0을 받았지만, 마지막 가중치는 309.5였다. 최종 평가에는 가중치를 고를 때 쓴 평가 에피소드와 겹치지 않는 시드를 써서, 운 좋게 고른 가중치가 과대평가되지 않게 했다.
- 시드 0~5로 여섯 번 돌려 보면, 가장 좋았던 가중치는 모두 485점 이상이었고 마지막 가중치는 309.5~500점 사이였다.

## 5.7 하이퍼파라미터

| 이름 | 값 | 역할 |
|---|---|---|
| `TOTAL_STEPS` | 50,000 | 환경과 상호작용하는 총 스텝 수 |
| `BUFFER_SIZE` | 50,000 | 리플레이 버퍼 크기. 여기서는 모든 경험을 버리지 않고 보관한다 |
| `BATCH_SIZE` | 128 | 한 번에 학습할 경험 수 |
| `GAMMA` | 0.99 | 할인율. 약 $1/(1-\gamma) = 100$ 스텝 앞까지 본다 |
| `LEARNING_RATE` | 5e-4 | Adam 학습률 |
| `LEARNING_STARTS` | 1,000 | 버퍼에 경험이 이만큼 쌓인 뒤 학습을 시작한다 |
| `TAU` | 0.005 | 타깃 네트워크 soft update 비율 |
| `EPS_DECAY_STEPS` | 10,000 | ε을 1.0에서 0.05로 줄이는 기간 |

DQN은 하이퍼파라미터와 시드에 민감하다. 이 값을 정하기 전에 몇 가지 설정을 시드 3개씩으로 비교했다. 타깃 네트워크를 500 스텝마다 통째로 복사하는 설정에서는 시드 0이 마지막에 476점을 받았지만 시드 1과 2는 174점과 77점이었다. 알고리즘을 비교할 때는 시드 하나의 결과만 보고 판단하면 안 된다.

## 5.8 DQN 이후의 발전

- **Double DQN**: 이 코드에 들어 있다(`DOUBLE_DQN = True`).
- **Dueling DQN**: 네트워크 출력을 상태 가치 $V(s)$와 행동별 이점 $A(s, a)$로 나눠서 $Q = V + A$로 합친다.
- **Prioritized Experience Replay**: TD 오차가 큰 경험, 즉 배울 것이 많은 경험을 더 자주 뽑는다.
- **Rainbow**: 위의 개선들과 몇 가지를 더 합친 것.
- **연속 행동**: DQN은 모든 행동에 대해 $\max_a$를 계산해야 하므로 연속 행동에 바로 쓸 수 없다. DDPG, TD3, SAC가 이 문제를 다룬다.

## 연습 문제

1. `DOUBLE_DQN = False`로 바꿔 결과를 비교하라.
2. 타깃 네트워크를 없애 보라. `train_step(q_net, target_net, ...)` 대신 `train_step(q_net, q_net, ...)`을 호출하면 타깃도 온라인 네트워크로 계산된다.
3. `BUFFER_SIZE`를 1,000으로 줄이면 어떻게 되는가? 버퍼가 작으면 무엇을 빨리 잊게 될까?
4. `SEED`를 바꿔 여러 번 실행하고, 시드마다 결과가 얼마나 다른지 보라.
5. `ENV_ID = "Acrobot-v1"`로 바꿔 보라. 코드는 그대로 동작한다. Acrobot은 매 스텝 보상이 −1이고 500 스텝에서 잘리며, 해결 기준은 평균 −100이다.

다음 장: [6장. 정책 경사](06_policy_gradient.md)
