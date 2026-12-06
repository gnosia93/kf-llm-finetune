# 8장. 다음 단계

## 8.1 지금까지 배운 것

| 장 | 알고리즘 | 한 줄 요약 |
|---|---|---|
| 2장 | ε-greedy, UCB | 탐험과 활용의 균형을 맞춘다 |
| 3장 | 정책 반복, 가치 반복 | 모델을 알 때 벨만 방정식을 반복 계산으로 푼다 |
| 4장 | MC, TD, SARSA, Q-learning | 경험 $(s, a, r, s')$만으로 가치를 배운다 |
| 5장 | DQN | 신경망 + 경험 리플레이 + 타깃 네트워크 |
| 6장 | REINFORCE | $\nabla \log \pi \times$ 리턴으로 정책을 직접 배운다 |
| 7장 | PPO | 크리틱으로 분산을 줄이고, 클리핑으로 갱신 폭을 제한한다 |

모든 장에 공통으로 나온 생각은 두 가지다. 하나는 **"새 추정값 = 이전 추정값 + α(타깃 − 이전 추정값)"** 꼴의 갱신이고, 다른 하나는 **평가와 개선을 번갈아 하는 구조(GPI)** 다. 새 알고리즘을 만나면 "타깃이 무엇인가", "무엇을 평가하고 무엇을 개선하는가"를 먼저 찾아보면 이해가 빠르다.

## 8.2 라이브러리 쓰기

직접 구현해 보는 것은 원리를 이해하는 데 좋다. 실제 프로젝트에서는 검증된 라이브러리를 쓰는 편이 낫다. 작은 구현 실수가 성능을 크게 떨어뜨리는데, 강화학습에서는 그런 실수가 에러 없이 "그냥 잘 안 배우는" 모습으로만 나타나기 때문이다.

[Stable-Baselines3](https://stable-baselines3.readthedocs.io)로 7장의 PPO를 돌리면 이렇게 된다.

```python
# pip install stable-baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

model = PPO("MlpPolicy", "CartPole-v1", verbose=1, seed=0)
model.learn(total_timesteps=100_000)
mean_reward, std_reward = evaluate_policy(model, model.get_env(), n_eval_episodes=20)
print(f"평균 리턴 {mean_reward:.1f} ± {std_reward:.1f}")
```

stable-baselines3 2.9.2에서 `verbose=0`으로 실행했을 때 `평균 리턴 500.0 ± 0.0`이 나왔다.

| 라이브러리 | 특징 |
|---|---|
| [Gymnasium](https://gymnasium.farama.org) | 환경의 표준 인터페이스. 이 튜토리얼에서 쓴 `reset`/`step` |
| [Stable-Baselines3](https://stable-baselines3.readthedocs.io) | PyTorch 기반. 검증된 구현과 쉬운 API. 처음 쓰기에 가장 무난하다 |
| [CleanRL](https://github.com/vwxyzjn/cleanrl) | 알고리즘마다 파일 하나로 된 구현. 이 튜토리얼 다음에 읽기 좋다 |
| [RLlib](https://docs.ray.io/en/latest/rllib/index.html) | Ray 기반의 대규모 분산 학습 |
| [TorchRL](https://github.com/pytorch/rl) | PyTorch 팀이 만든 강화학습 라이브러리 |

## 8.3 심화 주제

| 주제 | 다루는 문제 | 대표 알고리즘 |
|---|---|---|
| 연속 행동 | 로봇 관절처럼 행동이 실수 값일 때 | DDPG, TD3, SAC |
| 모델 기반 강화학습 | 환경 모델을 배워서 계획에 쓴다 | Dyna-Q, World Models, Dreamer, MuZero |
| 오프라인 강화학습 | 새로 상호작용하지 않고 이미 모은 데이터로만 배운다 | CQL, IQL, Decision Transformer |
| 탐험 | 보상이 아주 드물게 나오는 문제 | 호기심(ICM), RND |
| 다중 에이전트 | 여러 에이전트가 협력하거나 경쟁한다 | MAPPO, QMIX |
| 모방 학습 | 전문가의 시연에서 배운다 | Behavior Cloning, GAIL |
| 언어 모델과 강화학습 | 사람의 선호나 정답 여부를 보상으로 쓴다 | RLHF(PPO), DPO, GRPO |

## 8.4 참고 자료

### 교재와 강의

- Richard S. Sutton, Andrew G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., 2018. 강화학습의 표준 교재이고 [온라인에서 무료로](http://incompleteideas.net/book/the-book-2nd.html) 볼 수 있다. 1~4장의 내용과 표기는 이 책을 따랐다.
- [David Silver의 UCL 강화학습 강의](https://davidsilver.uk/teaching/) (2015). Sutton & Barto의 앞부분을 강의로 정리했다.
- [OpenAI Spinning Up](https://spinningup.openai.com). 심층 강화학습의 핵심 알고리즘과 논문 목록.
- [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course). 무료 실습 강좌.

### 이 튜토리얼에서 다룬 논문

- Watkins & Dayan (1992). Q-learning. *Machine Learning* 8.
- Williams (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning* 8. (REINFORCE)
- Mnih et al. (2015). Human-level control through deep reinforcement learning. *Nature* 518. (DQN)
- van Hasselt, Guez & Silver (2016). Deep Reinforcement Learning with Double Q-learning. *AAAI*.
- Schulman et al. (2016). High-Dimensional Continuous Control Using Generalized Advantage Estimation. *ICLR*. (GAE)
- Schulman et al. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). (PPO)
- Ouyang et al. (2022). Training language models to follow instructions with human feedback. *NeurIPS*. (InstructGPT, RLHF)

처음으로: [README](../README.md)
