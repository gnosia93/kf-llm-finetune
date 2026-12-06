# 4장. 모델 없이 배우기: 몬테카를로, TD, SARSA, Q-learning

> 코드: [`code/ch04_prediction.py`](../code/ch04_prediction.py), [`code/ch04_control.py`](../code/ch04_control.py)

3장의 동적 계획법은 `env.transitions()`로 모든 결과와 그 확률을 알 수 있었다. 이번 장부터는 이 함수를 쓰지 않는다. 에이전트는 `reset()`과 `step()`으로 직접 움직여 보고, 그렇게 얻은 경험 $(s, a, r, s')$만으로 배운다. 이런 방법을 **모델 프리(model-free)** 라 한다.

문제를 둘로 나눠서 본다.

- **예측(prediction)**: 정해진 정책 $\pi$의 가치 $V^\pi$를 추정한다 (4.1~4.3절).
- **제어(control)**: 최적 정책을 찾는다 (4.4~4.8절).

## 4.1 몬테카를로 (MC) 예측

$V^\pi(s)$는 $s$에서 시작한 리턴의 기댓값이다. 그렇다면 실제로 여러 번 겪어 본 리턴의 평균으로 추정할 수 있다.

$$V(s_t) \leftarrow V(s_t) + \alpha \left[ G_t - V(s_t) \right]$$

2장의 증분 업데이트에서 타깃이 실제로 받은 리턴 $G_t$로 바뀐 것이다. $G_t$는 에피소드가 끝나야 알 수 있으므로, 에피소드가 끝난 뒤 지나온 상태들을 한꺼번에 갱신한다.

```python
def mc_update(V, episode, alpha, gamma=GAMMA):
    """episode = [(s_0, r_1), (s_1, r_2), ...]"""
    g = 0.0
    for state, reward in reversed(episode):
        g = reward + gamma * g                    # G_t = r_{t+1} + γ·G_{t+1}
        V[state] += alpha * (g - V[state])
```

## 4.2 TD(0) 예측

$G_t = r_{t+1} + \gamma G_{t+1}$에서 아직 모르는 $G_{t+1}$ 자리에 현재 추정값 $V(s_{t+1})$을 넣는다.

$$V(s_t) \leftarrow V(s_t) + \alpha \big[ \underbrace{r_{t+1} + \gamma V(s_{t+1})}_{\text{TD 타깃}} - V(s_t) \big]$$

괄호 안의 값 $\delta_t = r_{t+1} + \gamma V(s_{t+1}) - V(s_t)$를 **TD 오차(temporal difference error)** 라 한다. 추정값을 이용해 추정값을 갱신하는 것을 **부트스트래핑(bootstrapping)** 이라 한다. 에피소드가 끝날 때까지 기다리지 않고 매 스텝 바로 갱신할 수 있다.

```python
def td_update(V, state, reward, next_state, terminated, alpha, gamma=GAMMA):
    target = reward if terminated else reward + gamma * V[next_state]
    V[state] += alpha * (target - V[state])       # (target - V[state])가 TD 오차 δ
```

### terminated와 truncated의 차이

`terminated`일 때는 다음 상태의 가치를 0으로 둔다. 에피소드가 정말로 끝나서 더 받을 보상이 없기 때문이다. `truncated`(시간 제한)일 때는 다음 상태의 가치를 그대로 쓴다. 환경은 계속될 수 있었고, 시간 제한은 우리가 학습을 편하게 하려고 둔 것일 뿐이기 때문이다. 위 코드가 `terminated`만 검사하는 이유다. 두 경우를 똑같이 처리하면 "100걸음째가 되면 갑자기 미래가 사라진다"는 잘못된 사실을 배우게 된다.

## 4.3 MC와 TD 비교

| | MC | TD(0) |
|---|---|---|
| 타깃 | 실제 리턴 $G_t$ | $r_{t+1} + \gamma V(s_{t+1})$ |
| 갱신 시점 | 에피소드가 끝난 뒤 | 매 스텝 |
| 편향 | 없다. $G_t$의 기댓값이 곧 $V^\pi(s_t)$다 | 있다. $V(s_{t+1})$이 틀리면 타깃도 틀린다 |
| 분산 | 크다. 에피소드 전체의 무작위성이 $G_t$에 쌓인다 | 작다. 한 스텝의 무작위성만 들어간다 |
| 끝나지 않는 과제 | 쓸 수 없다 | 쓸 수 있다 |

### 실험: 무작위 정책의 가치 추정

`ch04_prediction.py`는 GridWorld에서 무작위 정책을 따르며 MC와 TD(0)로 $V^\pi$를 배운다. 3장의 정책 평가로 구한 정답과의 오차(RMSE)를 에피소드마다 재고, 20번 반복해 평균을 낸다.

```bash
python code/ch04_prediction.py
```

```
무작위 정책의 V 추정 오차(RMSE), 20번 반복 평균 (열: 학습한 에피소드 수)
                      10    100    300   1000
  MC alpha=0.05    0.309  0.136  0.104  0.109
  TD alpha=0.05    0.369  0.215  0.113  0.065
  MC alpha=0.1     0.272  0.140  0.140  0.155
  TD alpha=0.1     0.346  0.155  0.091  0.084
```

![MC와 TD의 가치 추정 오차](../outputs/ch04_prediction.png)

결과에 편향과 분산의 트레이드오프가 그대로 드러난다.

- **초반(약 200 에피소드까지)에는 MC가 빠르다.** $V = 0$에서 시작한 TD는 목표나 함정에서 받은 보상 정보가 갱신 한 번에 한 칸씩만 뒤로 퍼진다. 타깃이 아직 틀린 추정값에 기대고 있는 것, 즉 편향 때문이다. MC는 에피소드가 끝나면 받은 보상을 지나온 모든 칸에 곧바로 반영한다.
- **나중에는 TD의 오차가 더 작다.** 1000 에피소드 시점에 α = 0.05에서 TD는 0.065, MC는 0.109다. 리턴 $G_t$는 분산이 커서, 학습률이 상수이면 MC의 추정값은 계속 흔들리며 더 내려가지 않는다. 학습률이 클수록 이 바닥이 높다(MC α = 0.1은 0.14~0.16 근처에서 흔들린다).

어느 쪽이 항상 낫다고 할 수는 없다. 이 트레이드오프는 7장 GAE의 $\lambda$에서 다시 나온다.

## 4.4 제어: 왜 Q를 배우는가

이제 정책 자체를 개선하고 싶다. $V$만 알면 최적 행동을 고를 때 $\arg\max_a \sum_{s', r} p(s', r \mid s, a)[r + \gamma V(s')]$를 계산해야 하므로 모델이 필요하다. $Q(s, a)$를 배우면 $\arg\max_a Q(s, a)$만으로 행동을 고를 수 있다. 그래서 모델 프리 제어는 $Q$를 배운다.

탐험도 필요하다. 탐욕 정책만 따르면 한 번도 해 보지 않은 행동의 $Q$는 영영 갱신되지 않는다. 2장의 ε-greedy를 그대로 쓴다.

```python
def epsilon_greedy(Q, state, epsilon, rng) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(Q.shape[1]))
    return argmax_random_tie(Q[state], rng)
```

## 4.5 SARSA: 온폴리시 TD 제어

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma Q(s', a') - Q(s, a) \right]$$

$a'$은 다음 상태 $s'$에서 현재 정책(ε-greedy)이 **실제로 고른** 행동이다. 한 번의 갱신에 $(s, a, r, s', a')$ 다섯 값을 쓴다고 해서 SARSA라는 이름이 붙었다.

```python
next_state, reward, terminated, truncated, _ = env.step(action)
next_action = epsilon_greedy(Q, next_state, epsilon, rng)
target = reward if terminated else reward + gamma * Q[next_state, next_action]
Q[state, action] += alpha * (target - Q[state, action])
state, action = next_state, next_action
```

SARSA는 탐험까지 포함한 현재 정책의 가치를 배운다. 행동하는 정책과 배우는 정책이 같아서 **온폴리시(on-policy)** 라 한다.

## 4.6 Q-learning: 오프폴리시 TD 제어

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$

행동은 ε-greedy로 하지만, 타깃은 다음 상태에서 **가장 좋은 행동**의 가치로 만든다(Watkins, 1989). 3장 벨만 최적 방정식의 기댓값을 샘플 하나로 바꾼 식이다.

```python
action = epsilon_greedy(Q, state, epsilon, rng)
next_state, reward, terminated, truncated, _ = env.step(action)
target = reward if terminated else reward + gamma * Q[next_state].max()
Q[state, action] += alpha * (target - Q[state, action])
state = next_state
```

행동하는 정책(ε-greedy)과 배우는 정책(탐욕 정책)이 달라서 **오프폴리시(off-policy)** 라 한다. 모든 (상태, 행동)을 충분히 자주 방문하고 학습률을 적절히 줄이면 $Q^*$로 수렴한다는 것이 증명되어 있다(Watkins & Dayan, 1992).

| | SARSA | Q-learning |
|---|---|---|
| 타깃 | $r + \gamma Q(s', a')$, $a'$은 실제로 고른 행동 | $r + \gamma \max_{a'} Q(s', a')$ |
| 배우는 것 | 탐험을 포함한 현재 정책의 가치 | 최적 정책의 가치 $Q^*$ |
| 종류 | 온폴리시 | 오프폴리시 |

코드에서 두 알고리즘의 차이는 타깃을 만드는 한 줄뿐이다.

## 4.7 실험 1: 미끄러운 GridWorld에서 Q-learning

3장의 미끄러운 GridWorld(`slip_prob=0.2`)에서 모델 없이 Q-learning을 5000 에피소드 돌린 뒤, 배운 $Q$에서 뽑은 $V(s) = \max_a Q(s, a)$와 정책을 3장의 정답과 비교한다.

```bash
python code/ch04_control.py
```

```
[1] 미끄러운 GridWorld에서 Q-learning (5000 에피소드, α=0.1, ε=0.1, γ=0.9)
  (정답) 가치 반복으로 구한 V*와 최적 정책
  0.29   0.33   0.38   0.43   0.49
  0.25      #      #      #   0.57
  0.21   0.14   0.21   0.40   0.65
  0.15      T      T      T   0.77
  0.24   0.28   0.50   0.77      G
> > > > v
^ # # # v
^ ^ > > v
< T T T v
> > > > G
  Q-learning이 경험만으로 배운 V = max_a Q(s, a)와 정책
  0.27   0.30   0.33   0.36   0.40
  0.22      #      #      #   0.45
  0.21   0.11   0.10   0.18   0.51
  0.03      T      T      T   0.69
  0.00   0.00   0.00   0.00      G
> > > > v
^ # # # v
^ ^ ^ ^ v
< T T T v
^ > > > G
  시작 상태의 가치: 배운 정책 V^π = 0.282, 최적 정책 V* = 0.289
```

- **자주 가는 곳은 정답과 같다.** 시작 칸에서 윗줄로 가서 오른쪽 열로 내려가는 안전한 경로를 모델 없이 찾아냈다. (1, 0), (2, 0)에서 위로, (3, 0)에서 왼쪽으로 가는 행동도 같다.
- **아랫줄의 가치는 0.00이다.** 배운 정책은 아랫줄로 가지 않으므로 그 칸들을 거의 겪어 보지 못했다. 겪어 보지 않은 곳은 배울 수 없다. 탐험이 필요한 이유이고, 표 방식의 한계이기도 하다.
- **(2, 2), (2, 3)에서는 정답과 다르다.** 미끄러졌을 때만 가끔 들르는 칸이라 추정이 덜 정확하다.
- 그래도 배운 정책의 시작 상태 가치는 0.282로, 최적값 0.289와 거의 같다. 이 값은 배운 정책을 3장의 정책 평가로 정확히 계산한 것이다.

학습 중에 쓰는 값은 경험 $(s, a, r, s')$과 $Q$ 테이블뿐이고, 정답 비교와 정책 평가에만 모델을 썼다.

## 4.8 실험 2: 절벽 걷기 (Cliff Walking)

Sutton & Barto 예제 6.6이다. 4×12 격자의 왼쪽 아래(S)에서 오른쪽 아래(G)로 가야 하고, 그 사이 아랫줄은 절벽(C)이다.

```
. . . . . . . . . . . .
. . . . . . . . . . . .
. . . . . . . . . . . .
S C C C C C C C C C C G
```

걸음마다 −1을 받고, 절벽에 빠지면 −100을 받고 출발점으로 돌아간다. ε = 0.1, α = 0.5, γ = 1로 500 에피소드를 학습하며, 20번 반복해 평균을 낸다.

```
[2] 절벽 걷기: SARSA vs Q-learning (20번 반복 평균, α=0.5, ε=0.1, γ=1)
  [SARSA] 마지막 100 에피소드의 평균 보상 합 -26.6
  [SARSA] 배운 Q를 탐험 없이 따를 때의 경로 (마지막 반복)
> > > > > > > > > > > v
^ . . . . . . . . . . v
^ . . . . . . . . . . v
^ C C C C C C C C C C G
  [Q-learning] 마지막 100 에피소드의 평균 보상 합 -49.0
  [Q-learning] 배운 Q를 탐험 없이 따를 때의 경로 (마지막 반복)
. . . . . . . . . . . .
. . . . . . . . . . . .
> > > > > > > > > > > v
^ C C C C C C C C C C G
```

![절벽 걷기 학습 곡선](../outputs/ch04_cliff.png)

- **Q-learning은 절벽 바로 위를 지나는 최단 경로(13걸음, 보상 합 −13)를 배운다.** 탐험하지 않는다면 이것이 최적이다.
- **SARSA는 맨 윗줄로 돌아가는 경로(17걸음, −17)를 배운다.**
- **그런데 학습 중 받은 보상은 SARSA가 더 많다(−26.6 대 −49.0).** ε = 0.1이므로 열 번에 한 번은 무작위로 움직인다. 절벽 바로 옆을 걷는 Q-learning은 그때 절벽으로 떨어진다. SARSA의 타깃에는 실제로 고를 행동, 즉 가끔 하는 무작위 행동까지 들어 있으므로 "나는 가끔 실수한다"는 사실이 가치에 반영된다. 그래서 절벽에서 떨어진 길을 고른다.
- ε을 0으로 줄여 가면 SARSA도 최적 경로로 수렴한다.

어느 쪽이 맞는가는 상황에 달렸다. 학습하는 동안의 실수가 실제 손해로 이어지는 경우(실제 로봇이 넘어지는 경우 등)에는 SARSA처럼 탐험을 감안하는 쪽이 안전하다. 학습이 끝난 뒤의 최종 성능만 중요하다면 Q-learning의 답이 더 좋다.

## 4.9 표 방식의 한계

지금까지는 상태와 행동마다 칸 하나를 갖는 표($Q$ 테이블)를 썼다. 상태가 너무 많거나 연속적인 값이면 이 방법을 쓸 수 없다. CartPole의 상태는 실수 네 개다. 5장에서는 표 대신 신경망으로 $Q$를 나타낸다.

## 연습 문제

1. `cliff_experiment`에서 `epsilon`을 0.01로 바꿔 보라. 두 알고리즘의 학습 중 보상 차이는 어떻게 되는가? SARSA의 경로는?
2. ε을 에피소드마다 줄이도록 바꿔 보라. 예: `epsilon = max(0.01, 0.1 * 0.99 ** episode)`.
3. **Expected SARSA**: 타깃을 $r + \gamma \sum_{a'} \pi(a' \mid s') Q(s', a')$로 바꿔 구현하라. ε-greedy에서 $\pi(a' \mid s')$는 탐욕 행동이 $1 - \varepsilon + \varepsilon/4$, 나머지가 $\varepsilon/4$다.
4. Gymnasium에도 같은 종류의 표 형식 환경(`FrozenLake-v1`, `CliffWalking-v1`, `Taxi-v4`)이 있다. `q_learning` 함수는 `env.n_states`와 `env.n_actions`만 있으면 그대로 동작한다. `code/` 폴더에서 실행한다.

```python
import gymnasium as gym
import numpy as np
from ch04_control import q_learning

env = gym.make("FrozenLake-v1", is_slippery=False)
env.n_states, env.n_actions = env.observation_space.n, env.action_space.n
env.reset(seed=0)
Q, rewards = q_learning(env, n_episodes=500, alpha=0.5, gamma=0.9, epsilon=0.1,
                        rng=np.random.default_rng(0))
print(np.mean(rewards[-100:]))
```

필자가 실행했을 때 마지막 100 에피소드의 평균 보상은 FrozenLake에서 0.9, 환경을 `CliffWalking-v1`로 바꾸고 `gamma=1.0`으로 했을 때 −30.06이었다.

다음 장: [5장. DQN](05_dqn.md)
