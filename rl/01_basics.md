# 1장. 강화학습의 기본 개념

> 코드: [`code/gridworld.py`](../code/gridworld.py), [`code/ch01_random_agent.py`](../code/ch01_random_agent.py)

## 1.1 강화학습이란

강화학습에서는 **에이전트(agent)** 가 **환경(environment)** 안에서 행동하고, 그 결과로 **보상(reward)** 을 받는다. 에이전트의 목표는 보상의 합이 커지는 행동 방식을 찾는 것이다. 누구도 "이 상황의 정답은 이 행동"이라고 알려 주지 않는다. 에이전트는 여러 번 시도해 보면서 어떤 행동이 결국 더 많은 보상으로 이어졌는지를 경험에서 알아내야 한다.

| 문제 | 에이전트 | 행동 | 보상 |
|---|---|---|---|
| 바둑 (AlphaGo) | 바둑 프로그램 | 돌을 놓을 위치 | 이기면 +1, 지면 −1 |
| 아타리 게임 (DQN) | 게임 플레이어 | 조이스틱 입력 | 게임 점수 |
| 로봇 보행 | 로봇 제어기 | 관절 모터에 줄 힘 | 앞으로 간 거리, 넘어지면 벌점 |
| 언어 모델 미세 조정 (RLHF) | 언어 모델 | 다음에 생성할 토큰 | 사람의 선호를 학습한 보상 모델의 점수 |

### 지도학습과 무엇이 다른가

| | 지도학습 | 강화학습 |
|---|---|---|
| 피드백 | 정답 레이블 ("이 사진은 고양이") | 보상 숫자 하나 (+1점). 무엇이 정답이었는지는 알려 주지 않는다 |
| 피드백 시점 | 입력마다 바로 | 늦게 올 수 있다 (바둑은 대국이 끝나야 승패를 안다) |
| 데이터 | 미리 모아 둔 고정 데이터셋 | 에이전트가 어떻게 행동하느냐에 따라 보게 되는 데이터가 달라진다 |
| 목표 | 예측 오차 최소화 | 장기적인 보상 합 최대화 |

이 차이에서 강화학습 특유의 두 가지 어려움이 나온다.

- **신용 할당(credit assignment)**: 보상이 늦게 오면, 지난 행동 중 어느 것이 그 보상에 기여했는지 가려내야 한다. 바둑에서 이겼다면 200수 중 어느 수가 좋은 수였을까?
- **탐험(exploration)**: 지금까지 좋았던 행동만 반복하면 더 좋은 행동이 있는지 영영 알 수 없다. 반대로 새로운 행동만 시도하면 이미 아는 좋은 행동을 활용하지 못한다. 2장에서 자세히 다룬다.

## 1.2 에이전트와 환경의 상호작용

```
        +---------+        action a_t        +-------------+
        |  Agent  | -----------------------> | Environment |
        +---------+                          +-------------+
             ^                                      |
             |    next state s_{t+1}, reward r_{t+1} |
             +--------------------------------------+
```

매 시점 $t$마다 다음이 반복된다.

1. 에이전트가 현재 상태 $s_t$를 관측한다.
2. 에이전트가 행동 $a_t$를 고른다.
3. 환경이 행동의 결과로 보상 $r_{t+1}$과 다음 상태 $s_{t+1}$을 돌려준다.

이렇게 쌓이는 기록 $s_0, a_0, r_1, s_1, a_1, r_2, s_2, \dots$ 를 **궤적(trajectory)** 이라 한다. 이 튜토리얼은 Sutton & Barto 교재의 표기를 따라, 행동 $a_t$ 다음에 받는 보상을 $r_{t+1}$로 쓴다.

## 1.3 핵심 용어

### 상태 (state)

환경의 현재 상황을 나타내는 정보다. GridWorld에서는 "에이전트가 몇 번 칸에 있는가"이고, 5장의 CartPole에서는 카트 위치, 카트 속도, 막대 각도, 막대 각속도라는 실수 네 개다. 에이전트가 환경의 일부만 볼 수 있을 때는 **관측(observation)** 이라고 구분해 부른다. 포커에서 상대의 패가 보이지 않는 경우가 그렇다. 이 튜토리얼의 환경은 모두 상태 전체를 볼 수 있다.

### 행동 (action)

**이산(discrete) 행동**은 위/아래/왼쪽/오른쪽처럼 정해진 몇 개 중 하나다. **연속(continuous) 행동**은 로봇 관절에 줄 힘처럼 실수 값이다. 이 튜토리얼은 이산 행동만 다룬다.

### 보상 (reward)

환경이 매 스텝 주는 숫자 하나다. 강화학습은 **보상 가설(reward hypothesis)** 을 바탕에 둔다. 우리가 원하는 목표는 모두 "누적 보상의 기댓값을 최대화하는 것"으로 표현할 수 있다는 가정이다.

보상은 **무엇을** 이루고 싶은지를 표현해야 하고, **어떻게** 이루는지를 알려 주려 하면 안 된다. 체스에서 상대 말을 잡을 때마다 보상을 주면, 에이전트는 게임에 지더라도 말을 많이 잡는 쪽을 배울 수 있다.

### 에피소드 (episode)

시작부터 끝까지의 한 판이다. GridWorld에서는 목표나 함정에 도착하면 끝난다. 이렇게 끝이 있는 문제를 에피소드형 과제(episodic task), 끝없이 계속되는 문제를 연속 과제(continuing task)라 한다.

### 리턴 (return)과 할인율 (discount factor)

에이전트가 최대화하려는 것은 당장 받는 보상 하나가 아니라 앞으로 받을 보상 전체의 합, 즉 **리턴**이다.

$$G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \cdots = \sum_{k=0}^{\infty} \gamma^k r_{t+k+1}$$

$\gamma$ $(0 \le \gamma \le 1)$ 는 **할인율**로, 미래의 보상을 지금 보상에 비해 얼마나 덜 쳐줄지 정한다.

- $\gamma = 0$이면 바로 다음 보상만 본다.
- $\gamma$가 1에 가까울수록 먼 미래의 보상까지 중요하게 본다.
- $\gamma < 1$이면 끝없이 계속되는 과제에서도 보상이 유한한 한 리턴이 유한한 값이 된다.
- 같은 보상이라면 일찍 받는 쪽의 리턴이 크다. 그래서 GridWorld에서 걸음마다 벌점을 주지 않아도 에이전트는 짧은 길을 고르게 된다.

리턴은 재귀적으로 쓸 수 있다. 이 식은 3장의 벨만 방정식의 출발점이다.

$$G_t = r_{t+1} + \gamma G_{t+1}$$

**계산 예**: 보상이 차례로 $-1, -1, -1, +10$이고 $\gamma = 0.9$이면

$$G_0 = -1 + 0.9 \cdot (-1) + 0.81 \cdot (-1) + 0.729 \cdot 10 = 4.58$$

코드에서는 재귀식을 뒤에서부터 적용해 한 번에 계산한다.

```python
def discounted_return(rewards: list[float], gamma: float) -> float:
    g = 0.0
    for r in reversed(rewards):
        g = r + gamma * g      # G_t = r_{t+1} + γ·G_{t+1}
    return g
```

### 정책 (policy)

상태를 보고 행동을 고르는 규칙이다.

- **결정적 정책**: 상태마다 행동이 하나로 정해져 있다. $a = \pi(s)$
- **확률적 정책**: 상태마다 행동의 확률분포가 있다. $\pi(a \mid s)$ 는 상태 $s$에서 행동 $a$를 고를 확률이다.

강화학습의 목표는 기대 리턴이 가장 큰 정책, 즉 **최적 정책** $\pi^*$를 찾는 것이다.

### 가치 함수 (value function)

"이 상태가 얼마나 좋은가"를 숫자로 나타낸 것이다. 여기서 좋다는 것은 앞으로 받을 리턴이 크다는 뜻이다.

- **상태 가치 함수**: 상태 $s$에서 시작해 정책 $\pi$를 따를 때의 기대 리턴.

$$V^\pi(s) = \mathbb{E}_\pi\left[ G_t \mid s_t = s \right]$$

- **행동 가치 함수**: 상태 $s$에서 일단 행동 $a$를 하고, 그다음부터 $\pi$를 따를 때의 기대 리턴.

$$Q^\pi(s, a) = \mathbb{E}_\pi\left[ G_t \mid s_t = s, a_t = a \right]$$

둘 사이에는 $V^\pi(s) = \sum_a \pi(a \mid s) \, Q^\pi(s, a)$ 라는 관계가 있다. 최적 정책을 따를 때의 행동 가치 $Q^*$를 알면 최적 정책은 바로 나온다. 각 상태에서 $Q^*$가 가장 큰 행동을 고르면 된다.

$$\pi^*(s) = \arg\max_a Q^*(s, a)$$

4장의 Q-learning과 5장의 DQN은 이 $Q^*$를 배우는 방법이다.

### 모델 (model)

환경이 어떻게 움직이는지에 대한 지식이다. 상태 $s$에서 행동 $a$를 하면 어떤 확률로 어느 상태로 가고 어떤 보상을 받는지, 즉 $p(s', r \mid s, a)$를 말한다. 모델을 알면 실제로 움직여 보지 않고도 계산으로 최적 정책을 구할 수 있다(3장). 모델을 모르면 경험에서 배워야 한다(4장 이후).

## 1.4 알고리즘의 분류

| 기준 | 종류 | 설명 | 이 튜토리얼의 예 |
|---|---|---|---|
| 모델을 쓰는가 | 모델 기반 (model-based) | 환경 모델로 계획을 세운다 | 3장 동적 계획법 |
| | 모델 프리 (model-free) | 경험만으로 배운다 | 4~7장 |
| 무엇을 배우는가 | 가치 기반 (value-based) | $Q$를 배우고 argmax로 행동한다 | Q-learning, DQN |
| | 정책 기반 (policy-based) | 정책을 직접 배운다 | REINFORCE |
| | 액터-크리틱 (actor-critic) | 정책과 가치 함수를 함께 배운다 | PPO |
| 어떤 데이터로 배우는가 | 온폴리시 (on-policy) | 지금 정책이 만든 데이터로만 배운다 | SARSA, REINFORCE, PPO |
| | 오프폴리시 (off-policy) | 다른 정책(예: 과거의 자기 자신)이 만든 데이터로도 배운다 | Q-learning, DQN |

## 1.5 실습: GridWorld 환경

1~4장에서는 직접 만든 5×5 격자 세계를 쓴다.

```
S . . . .        S  시작 위치
. # # # .        .  빈 칸 (보상 0)
. . . . .        #  벽. 부딪히면 제자리에 머문다
. T T T .        T  함정. 보상 -1을 받고 에피소드 끝
. . . . G        G  목표. 보상 +1을 받고 에피소드 끝
```

행동은 위(0), 오른쪽(1), 아래(2), 왼쪽(3) 네 가지다. 100걸음 안에 끝나지 않으면 에피소드를 중단한다. 상태는 칸 번호(`행 × 5 + 열`) 하나로 나타낸다.

### Gymnasium 인터페이스

[Gymnasium](https://gymnasium.farama.org)은 강화학습 환경의 사실상 표준 라이브러리다. 우리 GridWorld도 같은 인터페이스를 따른다.

```python
state, info = env.reset()                                           # 새 에피소드 시작
next_state, reward, terminated, truncated, info = env.step(action)  # 한 스텝 진행
```

`step()`이 돌려주는 두 가지 "끝" 신호는 구분해서 다뤄야 한다.

- **`terminated`**: 환경의 규칙에 따라 에피소드가 끝났다(목표 도착, 함정, 막대가 쓰러짐). 이 뒤로 받을 보상은 정말로 없다.
- **`truncated`**: 시간 제한 같은 바깥 사정으로 중간에 끊었다. 계속했다면 보상을 더 받을 수 있었다.

이 구분은 4장과 5장에서 학습 목표를 계산할 때 중요해진다.

### 환경 코드의 핵심

`transitions()`는 환경의 모델 $p(s', r \mid s, a)$를 (확률, 다음 상태, 보상, 종료 여부) 목록으로 돌려준다. `slip_prob`가 0보다 크면 의도한 방향의 양옆으로 미끄러질 수 있다(3장에서 사용).

```python
def transitions(self, state, action):
    if self.is_terminal(state):
        return [(1.0, state, 0.0, True)]
    candidates = [(1.0 - self.slip_prob, action)]
    if self.slip_prob > 0:
        sideways = [(action + 1) % 4, (action + 3) % 4]
        candidates += [(self.slip_prob / 2, a) for a in sideways]
    outcomes = []
    for prob, actual_action in candidates:
        next_state, reward, terminated = self._arrive(self._move(state, actual_action))
        outcomes.append((prob, next_state, reward, terminated))
    return outcomes
```

`step()`은 이 목록의 확률대로 결과 하나를 뽑는다. 에이전트가 직접 겪는 세계와 3장에서 계산에 쓰는 모델이 같은 함수에서 나오므로 둘이 어긋날 일이 없다.

```python
def step(self, action):
    outcomes = self.transitions(self.state, action)
    if len(outcomes) == 1:
        index = 0
    else:
        index = self.rng.choice(len(outcomes), p=[o[0] for o in outcomes])
    _, next_state, reward, terminated = outcomes[index]
    self.state = next_state
    self.steps += 1
    truncated = not terminated and self.steps >= self.max_steps
    return next_state, reward, terminated, truncated, {}
```

## 1.6 실습: 에이전트와 환경의 루프

모든 강화학습 코드의 뼈대는 아래 루프다. 4장부터 나오는 알고리즘은 이 루프 안에 "배우는 코드" 몇 줄을 더한 것이다.

```python
def run_episode(env, policy, verbose=False):
    state, _ = env.reset()
    rewards = []
    while True:
        action = policy(state)                                           # 1. 정책이 행동을 고른다
        next_state, reward, terminated, truncated, _ = env.step(action)  # 2. 환경이 반응한다
        # (verbose=True일 때 한 스텝씩 출력하는 부분은 생략)
        rewards.append(reward)
        state = next_state
        if terminated or truncated:                                      # 3. 끝났는지 확인한다
            return rewards, env.cell(state)
```

`ch01_random_agent.py`는 두 정책을 비교한다.

```python
def random_policy(state):
    """상태와 상관없이 네 방향 중 하나를 무작위로 고른다."""
    return int(rng.integers(env.n_actions))

def right_then_down(state):
    """맨 윗줄에서는 오른쪽, 그 밖에서는 아래로 간다 (사람이 직접 짠 규칙)."""
    row, col = env.to_pos(state)
    return RIGHT if row == 0 and col < env.n_cols - 1 else DOWN
```

### 실행 결과

```bash
python code/ch01_random_agent.py
```

```
맵 (A: 에이전트, G: 목표 +1, T: 함정 -1, #: 벽)
A . . . .
. # # # .
. . . . .
. T T T .
. . . . G

[1] 무작위 정책으로 에피소드 하나 실행
  t= 0  s=(0, 0)  a=<  r=+0  s'=(0, 0)
  t= 1  s=(0, 0)  a=v  r=+0  s'=(1, 0)
  t= 2  s=(1, 0)  a=v  r=+0  s'=(2, 0)
  t= 3  s=(2, 0)  a=>  r=+0  s'=(2, 1)
  t= 4  s=(2, 1)  a=>  r=+0  s'=(2, 2)
  t= 5  s=(2, 2)  a=^  r=+0  s'=(2, 2)
  t= 6  s=(2, 2)  a=^  r=+0  s'=(2, 2)
  t= 7  s=(2, 2)  a=^  r=+0  s'=(2, 2)
  t= 8  s=(2, 2)  a=^  r=+0  s'=(2, 2)
  t= 9  s=(2, 2)  a=<  r=+0  s'=(2, 1)
  t=10  s=(2, 1)  a=v  r=-1  s'=(3, 1)
  -> 11걸음 만에 'T' 칸에서 끝남. 리턴 G_0 = -0.349

[2] 리턴 계산 연습: 보상이 [-1, -1, -1, +10]이고 γ = 0.9일 때
  G_0 = -1 + 0.9·(-1) + 0.81·(-1) + 0.729·10 = 4.580

[3] 정책 비교 (각 1000 에피소드)
[무작위 정책]
  목표 도달   8.3% | 함정  82.8% | 시간 초과   8.9%
  평균 에피소드 길이  40.2 | 평균 리턴 -0.123
[오른쪽으로 간 뒤 아래로]
  목표 도달 100.0% | 함정   0.0% | 시간 초과   0.0%
  평균 에피소드 길이   8.0 | 평균 리턴 +0.478
```

### 결과 읽기

- 무작위로 움직인 에피소드는 위쪽 벽(`#`)에 네 번 부딪힌 뒤 11번째 걸음에 함정에 빠졌다. 보상은 마지막 걸음의 −1뿐이라 리턴은 $0.9^{10} \times (-1) = -0.349$ 다.
- 무작위 정책은 1000번 중 83%가 함정에 빠지고 8%만 목표에 도착했다.
- "오른쪽으로 간 뒤 아래로" 정책은 매번 8걸음 만에 도착한다. 8번째 걸음에 +1을 받으므로 리턴은 $\gamma^7 = 0.9^7 = 0.478$ 이다.
- 같은 환경에서 정책만 바꿨는데 결과가 크게 다르다. 강화학습은 이런 좋은 정책을 사람이 짜 주지 않아도 경험에서 찾아내는 방법이다. 3장과 4장에서 에이전트가 이 정책을 스스로 찾아낸다.

## 연습 문제

1. `GAMMA`를 0.5와 0.99로 바꿔 두 정책의 평균 리턴이 어떻게 변하는지 보라. "오른쪽으로 간 뒤 아래로" 정책의 리턴을 손으로 계산해서 출력과 맞춰 보라.
2. `GridWorld(slip_prob=0.2, seed=0)`로 바꾸면 "오른쪽으로 간 뒤 아래로" 정책의 성공률은 얼마인가? 어느 칸에서 실패하는지 생각해 보라.
3. `GridWorld(step_reward=-0.04, seed=0)`처럼 걸음마다 작은 벌점을 주면 무작위 정책의 평균 리턴은 어떻게 변하는가?
4. `DEFAULT_MAP`을 바꿔 자신만의 맵을 만들어 보라.

<details>
<summary>2번과 3번의 결과</summary>

- 2번: 성공률이 약 75%로 떨어진다. 이 정책은 맨 윗줄을 벗어나면 무조건 아래로 가라고 하므로, 미끄러져서 경로를 벗어나면 함정 쪽으로 걸어 들어간다. 예를 들어 (2, 4)에서 왼쪽으로 미끄러져 (2, 3)에 가면 정책은 아래로 가라고 하는데 바로 밑이 함정이다. (3, 4)에서 아래로 가다 왼쪽으로 미끄러지면 곧바로 함정에 빠진다.
- 3번: 평균 리턴이 −0.123에서 약 −0.47로 내려간다. 오래 헤맬수록 벌점이 쌓이기 때문이다.

</details>

다음 장: [2장. 멀티암드 밴딧](02_bandits.md)
