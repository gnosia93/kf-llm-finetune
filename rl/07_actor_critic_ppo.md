# 7장. 액터-크리틱과 PPO

> 코드: [`code/ch07_ppo.py`](../code/ch07_ppo.py)

6장의 REINFORCE는 원리가 단순하지만 분산이 크고 불안정했다. 이번 장에서는 두 가지 아이디어로 이 문제를 고친다. 학습한 가치 함수로 분산을 줄이는 **액터-크리틱**, 그리고 한 번에 정책을 너무 많이 바꾸지 않게 막는 **PPO**다. PPO는 현재 가장 널리 쓰이는 강화학습 알고리즘 중 하나다.

## 7.1 액터-크리틱

REINFORCE의 $G_t$ 대신, 학습한 가치 함수로 "이 행동이 얼마나 좋았는지"를 추정한다.

- **액터(actor)**: 정책 $\pi_\theta(a \mid s)$. 행동을 고른다.
- **크리틱(critic)**: 가치 함수 $V_\phi(s)$. 액터가 고른 행동이 기대보다 좋았는지 나빴는지 평가한다.

### 어드밴티지

$$A(s, a) = Q(s, a) - V(s)$$

**어드밴티지(advantage)** 는 행동 $a$가 그 상태에서의 평균적인 행동보다 얼마나 나은지를 나타낸다. 6장에서 본 베이스라인 $b(s) = V(s)$를 뺀 값이다. 4장의 TD 오차는 어드밴티지의 추정값이 된다.

$$\delta_t = r_{t+1} + \gamma V(s_{t+1}) - V(s_t), \qquad \mathbb{E}\left[\delta_t \mid s_t, a_t\right] = Q(s_t, a_t) - V(s_t)$$

이제 정책 경사는 다음과 같다.

$$\nabla_\theta J(\theta) \approx \mathbb{E}\left[ \nabla_\theta \log \pi_\theta(a_t \mid s_t) \, \hat{A}_t \right]$$

크리틱은 리턴의 추정값을 타깃으로 하는 회귀(MSE)로 학습한다. 에피소드가 끝날 때까지 기다릴 필요가 없고, 리턴 대신 학습된 추정값을 쓰므로 분산이 줄어든다. 대신 크리틱이 틀리면 편향이 생긴다. 4장의 MC와 TD 사이의 트레이드오프와 같은 이야기다.

여러 환경을 병렬로 돌려 모은 데이터로 이 방식의 갱신을 하는 알고리즘이 **A2C**(Advantage Actor-Critic)다.

## 7.2 GAE: 어드밴티지 추정의 편향과 분산 조절

어드밴티지를 몇 스텝 앞까지 실제 보상으로 계산하느냐에 따라 성질이 달라진다.

- 1스텝: $\hat{A}_t = \delta_t$. 크리틱에 많이 기대므로 편향이 크고 분산이 작다.
- 끝까지: $\hat{A}_t = G_t - V(s_t)$. 편향이 없고 분산이 크다.

**GAE(Generalized Advantage Estimation, Schulman et al., 2016)** 는 TD 오차들을 $\gamma\lambda$로 할인하며 더한다.

$$\hat{A}_t = \sum_{l=0}^{\infty} (\gamma \lambda)^l \, \delta_{t+l} \qquad\Longleftrightarrow\qquad \hat{A}_t = \delta_t + \gamma \lambda \, \hat{A}_{t+1}$$

$\lambda = 0$이면 1스텝 TD 오차이고, $\lambda = 1$이면 몬테카를로 어드밴티지 $G_t - V(s_t)$와 같다. 그 사이의 값으로 편향과 분산을 조절하며, 보통 0.95 근처를 쓴다.

```python
def compute_gae(rewards, values, dones, last_value, gamma=GAMMA, lam=GAE_LAMBDA):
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
```

롤아웃 하나에 에피소드가 여러 개 들어 있으므로, 에피소드가 끝난 지점(`dones[t] = 1`)에서는 `not_done = 0`으로 다음 에피소드의 값이 섞여 들어오지 않게 끊는다. 크리틱의 학습 타깃은 $\hat{A}_t + V(s_t)$, 즉 $\lambda$-리턴이다.

## 7.3 PPO

### 정책을 얼마나 크게 바꿀 것인가

정책 경사는 데이터를 모은 정책 근처에서만 정확하다. 한 번에 정책을 너무 많이 바꾸면 6장에서 본 것처럼 성능이 무너지고, 나빠진 정책이 나쁜 데이터를 모으므로 회복도 어렵다. 반대로 조금씩만 바꾸면서 데이터를 한 번 쓰고 버리면 학습이 느리다.

TRPO(Schulman et al., 2015)는 이전 정책과 새 정책의 KL 발산에 제약을 걸어 이 문제를 풀었지만 구현이 복잡하다. **PPO(Proximal Policy Optimization, Schulman et al., 2017)** 는 평범한 경사 하강(Adam)만으로 비슷한 효과를 낸다.

### 확률 비율

$$r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_\text{old}}(a_t \mid s_t)}$$

$\theta_\text{old}$는 데이터를 모을 때의 정책이다. $r_t = 1$이면 두 정책이 그 행동에 같은 확률을 준다. 목적 함수 $\mathbb{E}[r_t(\theta) \hat{A}_t]$의 기울기는 $\theta = \theta_\text{old}$에서 7.1절의 정책 경사와 같다. $\nabla_\theta r_t = r_t \nabla_\theta \log \pi_\theta$이고, 이때 $r_t = 1$이기 때문이다.

### 클리핑된 목적 함수

$$L^{\text{CLIP}}(\theta) = \mathbb{E}_t\left[ \min\left( r_t(\theta) \hat{A}_t,\ \text{clip}\big(r_t(\theta), 1-\epsilon, 1+\epsilon\big) \hat{A}_t \right) \right]$$

$\epsilon = 0.2$일 때 경우를 나눠 보면 이렇다.

- **$\hat{A}_t > 0$ (좋았던 행동)**: 이 행동의 확률을 높이고 싶다. 그런데 $r_t$가 1.2를 넘으면 클리핑된 항이 더 작아져 $\min$이 그쪽을 고르고, 기울기가 0이 된다. 확률을 1.2배 넘게 올려도 더 얻는 것이 없다.
- **$\hat{A}_t < 0$ (나빴던 행동)**: 이 행동의 확률을 낮추고 싶다. $r_t$가 0.8 아래로 내려가면 기울기가 0이 된다.
- **반대 방향으로 바뀐 경우**(좋았던 행동의 확률이 오히려 줄어든 경우 등)에는 $\min$이 클리핑되지 않은 항을 골라 손해를 그대로 반영한다. 그래서 정책이 나빠지는 쪽의 변화는 제대로 바로잡는다.

결과적으로 같은 데이터로 여러 에폭을 학습해도 정책이 $\theta_\text{old}$에서 크게 벗어나지 않는다. 데이터를 재사용할 수 있어서 REINFORCE보다 샘플 효율이 좋다.

### 전체 손실

$$L = -L^{\text{CLIP}} + c_1 \left( V_\phi(s_t) - \hat{R}_t \right)^2 - c_2 \, H\left[\pi_\theta(\cdot \mid s_t)\right]$$

- 가운데 항: 크리틱의 가치 손실($c_1 = 0.5$)
- 마지막 항: 정책의 엔트로피 보너스($c_2 = 0.01$). 정책이 너무 빨리 한 행동으로 굳어 탐험을 멈추는 것을 막는다.

### 알고리즘

```
반복:
  1. 현재 정책으로 T 스텝의 경험 (s, a, log π_old(a|s), r, done, V(s))를 모은다
  2. GAE로 어드밴티지 Â_t와 크리틱 타깃 R̂_t = Â_t + V(s_t)를 계산한다
  3. K 에폭 동안: 데이터를 섞어 미니배치로 나누고 L을 최소화한다
```

## 7.4 코드 살펴보기

### 네트워크

액터와 크리틱을 별도의 작은 신경망(64-64, tanh)으로 둔다. 큰 문제(예: 화면 입력)에서는 앞부분을 공유하기도 한다.

```python
class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )
        self.critic = nn.Sequential(...)   # 같은 구조, 출력 1개

    def dist(self, obs):
        return Categorical(logits=self.actor(obs))

    def value(self, obs):
        return self.critic(obs).squeeze(-1)
```

### 롤아웃과 시간 제한 처리

```python
next_obs, reward, terminated, truncated, _ = env.step(action.item())
episode_return += reward
if truncated and not terminated:
    # 시간 제한으로 잘린 경우: 이어졌다면 받았을 미래 보상을 V(마지막 상태)로 채운다.
    with torch.no_grad():
        reward += GAMMA * agent.value(torch.as_tensor(next_obs, dtype=torch.float32)).item()
...
done_buf[t] = float(terminated or truncated)
```

5장에서 본 `terminated`와 `truncated`의 구분이 여기서도 필요하다. 500 스텝에서 잘린 에피소드는 GAE에서 `done = 1`로 끊지만, 끊기 전에 마지막 보상에 $\gamma V(s_\text{마지막})$을 더해 "계속됐다면 받았을 미래"를 채운다. 이 처리를 빼면 크리틱은 500번째 스텝 근처의 상태를 실제보다 나쁘게 배운다.

### PPO 갱신

```python
for _ in range(UPDATE_EPOCHS):
    for idx in torch.randperm(len(obs)).split(MINIBATCH_SIZE):
        dist = agent.dist(obs[idx])
        log_ratio = dist.log_prob(actions[idx]) - old_log_probs[idx]
        ratio = log_ratio.exp()                     # r_t(θ) = π_θ(a|s) / π_θ_old(a|s)

        adv = advantages[idx]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # 미니배치 안에서 정규화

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
```

| 수식 | 코드 |
|---|---|
| $r_t(\theta)$ | `ratio = (new_log_prob - old_log_prob).exp()`. 나눗셈 대신 로그의 차로 계산해 수치적으로 안정하다 |
| $\text{clip}(r_t, 1-\epsilon, 1+\epsilon)$ | `torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS)` |
| $\min(\cdot, \cdot)$ | `torch.min(surrogate1, surrogate2)` |
| $-L^\text{CLIP}$ | `policy_loss` (최소화하려고 마이너스) |
| $c_1 (V_\phi - \hat{R})^2$ | `VALUE_COEF * value_loss` |
| $-c_2 H$ | `- ENTROPY_COEF * entropy` |

### 학습 상태를 보는 지표

- **`approx_kl`**: 데이터를 모은 정책과 지금 정책의 차이(KL 발산 근사값)다. 갑자기 커지면 정책이 한 번에 너무 많이 바뀌고 있다는 신호다. OpenAI Spinning Up의 PPO 구현은 이 값이 `target_kl`(기본값 0.01)의 1.5배를 넘으면 그 회차의 남은 학습을 멈춘다.
- **`clip_frac`**: 비율이 클리핑 범위를 벗어난 샘플의 비율이다. 0이면 클리핑이 아무 일도 하지 않은 것이고, 너무 크면 학습률이나 에폭 수가 큰 것이다.

## 7.5 실행 결과

```bash
python code/ch07_ppo.py
```

```
step   8192 | 에피소드  255 | 최근 20개 리턴   67.8 | approx_kl 0.0065 | clip_frac 0.07
step  16384 | 에피소드  313 | 최근 20개 리턴  204.7 | approx_kl 0.0068 | clip_frac 0.07
step  24576 | 에피소드  342 | 최근 20개 리턴  306.6 | approx_kl 0.0061 | clip_frac 0.07
step  32768 | 에피소드  359 | 최근 20개 리턴  475.5 | approx_kl 0.0040 | clip_frac 0.05
step  40960 | 에피소드  375 | 최근 20개 리턴  500.0 | approx_kl 0.0040 | clip_frac 0.04
step  49152 | 에피소드  391 | 최근 20개 리턴  500.0 | approx_kl 0.0052 | clip_frac 0.06
step  57344 | 에피소드  408 | 최근 20개 리턴  489.1 | approx_kl 0.0027 | clip_frac 0.03
step  65536 | 에피소드  425 | 최근 20개 리턴  489.1 | approx_kl 0.0042 | clip_frac 0.04
step  73728 | 에피소드  441 | 최근 20개 리턴  500.0 | approx_kl 0.0031 | clip_frac 0.03
step  81920 | 에피소드  457 | 최근 20개 리턴  500.0 | approx_kl 0.0017 | clip_frac 0.02
step  90112 | 에피소드  474 | 최근 20개 리턴  500.0 | approx_kl 0.0037 | clip_frac 0.05
step  98304 | 에피소드  490 | 최근 20개 리턴  500.0 | approx_kl 0.0038 | clip_frac 0.05

최종 평가 (탐욕적 행동, 100 에피소드): 평균 리턴 500.0
```

![PPO 학습 곡선](../outputs/ch07_ppo.png)

### 결과 읽기

- 32,768 스텝에서 최근 20 에피소드 평균이 475를 넘었고, 40,960 스텝부터는 거의 매번 500 스텝을 버틴다. 이후 학습이 끝날 때까지 489~500을 유지한다.
- 5장 DQN과 6장 REINFORCE의 그래프와 비교하면 한번 오른 성능이 무너지지 않는다. 시드 0~5로 여섯 번 돌려 보면 여섯 번 모두 최종 평가가 500.0이었다.
- `approx_kl`은 0.002~0.007, `clip_frac`은 0.02~0.07로 작다. 한 번의 갱신에서 정책이 조금씩만 바뀌고 있다는 뜻이다.

## 7.6 세 알고리즘 비교 (CartPole, 이 튜토리얼 기준)

| | DQN (5장) | REINFORCE (6장) | PPO (7장) |
|---|---|---|---|
| 종류 | 가치 기반, 오프폴리시 | 정책 기반, 온폴리시 | 액터-크리틱, 온폴리시 |
| 시드 0에서 처음 475점을 넘은 시점 | 40,000 스텝 (평가 10 에피소드 평균 500) | 164,031 스텝 (최근 100 에피소드 평균 477) | 32,768 스텝 (최근 20 에피소드 평균 475.5) |
| 시드 0~5의 최종 성능 | 마지막 가중치 309.5~500 | (시드 0~3) 모두 해결 | 모두 500.0 |
| 데이터 재사용 | 리플레이 버퍼에서 여러 번 | 한 번 쓰고 버림 | 롤아웃마다 10 에폭 |
| 연속 행동 | 바로는 불가 | 가능 | 가능 |

성능을 재는 방식이 알고리즘마다 조금씩 달라서 대략적인 비교로만 봐야 한다. 또 CartPole 하나의 결과이므로, 다른 문제에서는 순서가 바뀔 수 있다. 예를 들어 환경과 상호작용하는 비용이 비싼 문제에서는 데이터를 오래 재사용하는 오프폴리시 방법이 유리한 경우가 많다.

## 7.7 실전에서 쓰는 추가 기법

이 코드는 PPO의 핵심만 담았다. 실제 구현에는 다음과 같은 기법이 더 들어간다.

- **여러 환경 병렬 실행**: `gym.make_vec("CartPole-v1", num_envs=8)`처럼 환경 여러 개에서 동시에 데이터를 모은다.
- **관측과 보상 정규화**: 값의 크기가 제각각인 관측을 평균 0, 표준편차 1 근처로 맞춘다.
- **학습률을 점점 줄이기**
- **가중치 직교 초기화**(orthogonal initialization)

어떤 세부 사항이 성능에 얼마나 영향을 주는지는 [The 37 Implementation Details of Proximal Policy Optimization](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) (Huang et al., ICLR Blog Track 2022)에 정리되어 있다.

## 7.8 PPO가 쓰이는 곳

- **게임**: OpenAI Five는 대규모 PPO로 Dota 2를 학습해 2019년에 당시 세계 챔피언 팀(OG)을 이겼다.
- **로봇 제어**: 시뮬레이터에서 수천 개의 환경을 병렬로 돌려 PPO로 보행 정책을 학습한 뒤 실제 로봇에 옮기는 방식이 널리 쓰인다.
- **언어 모델**: InstructGPT(Ouyang et al., 2022)는 사람의 선호를 학습한 보상 모델을 보상으로 삼아, PPO로 언어 모델을 미세 조정했다(RLHF). 언어 모델이 에이전트, 다음 토큰이 행동, 답변 전체에 대한 보상 모델의 점수가 보상이다.

## 연습 문제

1. `CLIP_EPS`를 0.05와 0.5로 바꿔 보라. `clip_frac`과 학습 안정성이 어떻게 달라지는가?
2. `UPDATE_EPOCHS`를 1과 30으로 바꿔 보라. 1이면 A2C와 비슷해지고, 너무 크면 정책이 $\theta_\text{old}$에서 멀어진다. `approx_kl`을 함께 보라.
3. `GAE_LAMBDA`를 0과 1로 바꿔 보라. 4장의 TD와 MC 실험 결과와 연결해서 설명해 보라.
4. 시간 제한 처리(`if truncated and not terminated:` 블록)를 지우고 실행해 보라.
5. `ENV_ID = "Acrobot-v1"`로 바꿔 보라. 코드는 그대로 동작한다.
6. **연속 행동으로 확장**: `Pendulum-v1`(행동은 −2~2 사이 실수 하나)을 풀도록 바꿔 보라. 액터가 평균 $\mu(s)$를 출력하고, 학습 가능한 파라미터 `log_std`를 따로 두어 `torch.distributions.Normal(mu, log_std.exp())`로 행동을 뽑는다. `log_prob(action).sum(-1)`로 행동 차원에 걸쳐 로그 확률을 더한다.

다음 장: [8장. 다음 단계](08_next_steps.md)
