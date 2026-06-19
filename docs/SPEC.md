# SPEC — Robot Arm Grasping with RL (Isaac Lab)

작성일: 2026-06-18 (M1 진입). 본 문서는 설계 기준이며, 마일스톤 진행에 따라 갱신한다.
환경/스택 세부는 `CLAUDE.md` 환경 섹션, M0 실행 기록은 `docs/M0_notes.md` 참조.

---

## 1. 프로젝트 정체성과 범위

- **탐구 주제:** "보상 설계가 정책 행동을 어떻게 바꾸는가". 무대(Isaac Lab + 기성 태스크 +
  PPO)는 통제된 실험 환경으로 쓰고, **본인 기여 = 보상 항 설계 + reward hacking 디버깅 +
  보상 구성별 통제 비교 실험 + 분석**.
- **서사 구조 (망가뜨리기 ↔ 개선, 양면):** 기존 항을 끄거나 키워 **보상을 망가뜨리면** 정책이
  어떻게 무너지나(E3 과행동·E5 무행동, reward hacking) ↔ **새 항을 직접 설계해** 약점을 고칠 수
  있나(E7 hold 보상, 드리프트 개선). 두 방향이 합쳐져 "보상 설계가 정책을 만든다"를 완결한다(§4.2).
- **범위 한정 (이번 프로젝트 안에서 완결):** 전 과정이 시뮬 학습 환경에서 끝난다.
  sim-to-real, 실물 배포, 커스텀 씬 이식, domain randomization 일반화는 **범위 밖**(Future work).
- **확정 태스크:** `Isaac-Lift-Cube-Franka-v0` (Franka Panda + DexCube lift to commanded pose).
  평가/재생은 `Isaac-Lift-Cube-Franka-Play-v0`.

### 1.1 파이프라인 개요

```
M1 베이스라인 학습 (기본 보상, 수렴까지)
   └─ 성공률/학습곡선 확보, 성공 판정·평가 프로토콜 확정
        ↓
M2 보상 설계 실험 (보상 항 변형 × 통제 변수 고정)
   └─ 가설별 학습 → reward hacking 관찰 → 행동 변화 측정
        ↓
M3 분석 (보상 구성별 성공률·행동 비교표, 곡선, 서술)
```

---

## 2. 태스크 상세 — 소스 확인 결과 (추측 아님)

출처: `source/isaaclab_tasks/.../manipulation/lift/`
(`lift_env_cfg.py`, `config/franka/joint_pos_env_cfg.py`, `mdp/rewards.py`, `mdp/observations.py`,
`config/franka/agents/rsl_rl_ppo_cfg.py`). Isaac Lab 2.2.1 기준.

### 2.1 씬 / 에피소드

| 항목 | 값 | 근거 |
|---|---|---|
| 로봇 | Franka Panda (`FRANKA_PANDA_CFG`), EE = `panda_hand` (+0.1034m offset) | joint_pos_env_cfg.py:31,68 |
| 대상 객체 | DexCube, scale 0.8, init pos `[0.5, 0, 0.055]` (env frame) | joint_pos_env_cfg.py:47 |
| 테이블 | SeattleLabTable, ground plane z=-1.05 | lift_env_cfg.py:46 |
| 기본 병렬 환경 수 | 4096 (학습), 50 (Play) | lift_env_cfg.py:198, joint_pos_env_cfg.py:90 |
| 에피소드 길이 | 5.0 s, dt=0.01, decimation=2 → 제어 0.02s, **에피소드당 250 제어 스텝** | lift_env_cfg.py:212-215 |

### 2.2 목표 명령 (Command) — `object_pose`

`UniformPoseCommand`, 5초마다 리샘플(=에피소드당 1회 고정). 로봇 root 기준 목표 위치를 랜덤 샘플:

| 축 | 범위 | 회전 |
|---|---|---|
| x | (0.4, 0.6) | roll/pitch/yaw 전부 0 (회전 목표 없음) |
| y | (-0.25, 0.25) | |
| z | (0.25, 0.5) | |

목표 z가 0.25~0.5 → **큐브를 들어 올려 공중 목표점으로 옮기는 태스크**. (단순 reach 아님.)
객체 초기 위치도 reset마다 x±0.1, y±0.25 랜덤(EventCfg `reset_object_position`).

### 2.3 관측 공간 (policy group, 하나로 concat, 학습 시 corruption=on / Play=off)

| 관측 항 | 함수 | 차원 |
|---|---|---|
| joint_pos | `joint_pos_rel` (기본값 대비 상대) | 9 (arm 7 + finger 2) |
| joint_vel | `joint_vel_rel` | 9 |
| object_position | `object_position_in_robot_root_frame` (root frame 큐브 위치) | 3 |
| target_object_position | `generated_commands(object_pose)` (목표 pose 명령) | 7 (pos3 + quat4) |
| actions | `last_action` | 8 |
| **합계** | | **≈ 36** |

> 주: 관측에 그리퍼 접촉/큐브 잡힘 여부 같은 명시적 신호는 없다. 정책은 joint/큐브 위치로 간접 추론.

### 2.4 액션 공간 (8-dim)

| 액션 | 타입 | 세부 |
|---|---|---|
| arm_action | `JointPositionActionCfg` | `panda_joint.*` 7개, scale=0.5, use_default_offset=True |
| gripper_action | `BinaryJointPositionActionCfg` | `panda_finger.*`, open=0.04 / close=0.0 (이진 1-dim) |

### 2.5 보상 항 (RewardsCfg) — **M2 실험의 핵심 대상**

전부 composite. tanh 커널 `1 - tanh(d/std)`는 거리 d가 작을수록 1에 가까움(양의 shaping).

| # | 항 이름 | 함수 | 의미 | std/params | weight |
|---|---|---|---|---|---|
| 1 | `reaching_object` | `object_ee_distance` | EE→큐브 접근 (tanh) | std=0.1 | **+1.0** |
| 2 | `lifting_object` | `object_is_lifted` | 큐브 z > 0.04 이면 1, 아니면 0 (이진) | minimal_height=0.04 | **+15.0** |
| 3 | `object_goal_tracking` | `object_goal_distance` | (들림)×(큐브→목표 거리 tanh, 넓은 std) | std=0.3, h=0.04 | **+16.0** |
| 4 | `object_goal_tracking_fine_grained` | `object_goal_distance` | 위와 동일하나 정밀(좁은 std) | std=0.05, h=0.04 | **+5.0** |
| 5 | `action_rate` | `action_rate_l2` | 액션 급변 패널티 | — | **-1e-4** → 커리큘럼 **-1e-1** |
| 6 | `joint_vel` | `joint_vel_l2` | 관절 속도 패널티 | robot 전체 | **-1e-4** → 커리큘럼 **-1e-1** |

핵심 구조: **접근(1) → 들기(2) → 목표 이송(3,4)** 단계적 shaping. 들림(h=0.04) 게이트가
항 3·4에 곱해져, 큐브를 들지 않으면 이송 보상이 0 → "먼저 들어야 보상이 열린다".

**커리큘럼 (CurriculumCfg):** `action_rate`·`joint_vel` 패널티 가중치를 `num_steps=10000`
(env.step 기준, num_steps_per_env=24 → **약 417 iteration**)에서 `-1e-4 → -1e-1` 로 1000배 강화.
즉 학습 초반엔 매끄러움 패널티가 사실상 없다가 중반부터 부드러운 움직임을 강제. (M2 변수.)

### 2.6 종료 조건 (TerminationsCfg)

| 항 | 조건 | time_out 여부 |
|---|---|---|
| `time_out` | 5초(250 스텝) 경과 | True (truncation) |
| `object_dropping` | 큐브 world z < -0.05 (테이블 밖으로 떨어짐) | False (failure) |

> **중요: "성공(success)" 종료 항이 없다.** 에피소드는 시간초과 또는 낙하로만 끝난다.
> 따라서 **성공률은 기본 제공되지 않으며 우리가 정의/계측해야 한다** (→ §5.1, §7).

### 2.7 기본 학습 설정 (rsl_rl PPO, `LiftCubePPORunnerCfg`)

| 항목 | 값 |
|---|---|
| max_iterations | 1500 |
| num_steps_per_env | 24 |
| 기본 num_envs | 4096 (CLI `--num_envs`로 조정) |
| save_interval | 50 iter |
| experiment_name | `franka_lift` (로그: `logs/rsl_rl/franka_lift/<timestamp>/`) |
| policy MLP | actor/critic [256,128,64], ELU, init_noise_std=1.0 |
| PPO | clip=0.2, entropy_coef=0.006, epochs=5, mini_batches=4, lr=1e-4 (adaptive KL, desired_kl=0.01) |
| γ / λ | 0.98 / 0.95 |
| value_loss_coef / max_grad_norm | 1.0 / 1.0 |
| empirical_normalization | False |

총 env-step ≈ num_envs × 24 × 1500. (M0 Reach 경험상 lift는 수렴에 수백~1500 iter 필요.)

---

## 3. M1 — 태스크 확정 + 베이스라인

**목표:** 기본 보상(§2.5) 그대로 수렴까지 학습해 베이스라인 성공률·곡선을 확보하고,
이후 M2가 비교 기준으로 삼을 **평가 프로토콜과 성공 판정을 확정**한다. 보상 미수정.

### 3.1 작업

1. **베이스라인 학습 (헤드리스, 백그라운드, 로그 파일).**
   - `--task Isaac-Lift-Cube-Franka-v0 --headless --num_envs 4096 --max_iterations 1500 --seed 42`
   - VRAM(4090 16GB) 부족 시 num_envs 단계적 하향(2048→1024). OOM은 env 수로 먼저 대응.
   - tensorboard로 `Mean reward` 및 보상 항별 곡선 모니터. 체크포인트 50 iter마다 저장.
2. **성공 판정 정의 확정 (§5.1).** 기본 제공 안 됨 → 직접 정의·계측.
3. **베이스라인 평가.** 고정 시드·고정 env 수로 성공률/평균 도달거리 측정, Play 영상 1편 렌더.
   영상 거동(접근→잡기→이송)은 사용자가 관찰해 전달(헤드리스라 Claude는 곡선·수치만 확인).
4. **재현 정보 기록:** seed, num_envs, iter, timestamp, 곡선, 성공률을 `docs/` 결과 노트에.

### 3.2 완료 기준 (Definition of Done)

- 학습이 수렴 징후(Mean reward 안정/plateau)를 보이고 체크포인트가 저장됨.
- 정의된 성공률 지표가 **재현 가능하게** 산출됨(같은 시드·프로토콜 → 같은 수치 ±노이즈).
- M2가 그대로 복제할 **통제 변수 셋(시드/스텝수/평가 프로토콜)** 이 문서로 고정됨.

---

## 4. M2 — 보상 설계 실험

**핵심 산출물.** 베이스라인 대비 보상 항을 **한 번에 하나씩** 바꿔(통제 비교) 행동 변화를
측정하고, reward hacking을 관찰·기술한다. 각 실험 = 가설 → 변형 → 학습 → 측정 → 해석.

### 4.1 통제 변수 (모든 M2 실험 고정)

- **학습 시드 세트 = {42, 123, 7}** (최소 2~3 시드로 분산 확인. 단일 시드 결론 금지).
  **평가 전용 시드 = {1000}** 로 분리 — 학습/평가 환경 누수 방지(§7).
- **동일 학습 예산** (num_envs, max_iterations 베이스라인과 동일).
- **동일 평가 프로토콜** (§7: 같은 eval 시드, env 수, 스텝수, 성공 판정).
- 한 실험에서 **보상 1축만 변경** (가중치 또는 항 추가/제거). 동시 다축 변경 금지.
- 변경 내역은 코드 diff가 아니라 **별도 cfg/override**로 남겨 추적(어떤 항을 왜 바꿨는지 기록).

### 4.2 실험 후보 (가설 중심 — 우선순위 확정)

**핵심(완료): E3, E5.** 둘 다 극적인 reward hacking 사례라 "보상이 행동을 만든다"를
양면으로 보여준다 — E3=과행동("들기만 하고 안 옮김"), E5=무행동("아예 안 움직임").
**핵심(설계됨, 직접 설계 실험): E7** — E3/E5의 "망가뜨리기"(부정적)에 대비되는 "개선"(긍정적) 실험.
**여유분: E1.** **후보(여유 시): E2, E4, E6.**

| ID | 우선 | 방식 | 변형 | 가설 / 관찰 포인트 |
|---|---|---|---|---|
| **E3** | **핵심✔** | CLI 조작 | `object_goal_tracking` (항3,4) 제거 | 이송 신호 제거 → "들기만 하고 안 옮김" (과행동 hacking) |
| **E5** | **핵심✔** | CLI 조작 | 매끄러움 패널티 과대(−1e-1→−1.0, 커리큘럼 포함) | 과도한 패널티 → "안 움직이는" 정지 정책 (무행동 hacking) |
| **E7** | **핵심** | **직접 설계(새 term 코드)** | **목표 근처 유지(hold) 보상 추가** | hold 보상이 종료-드리프트를 줄이고 성공률(특히 seed 42)을 올리는가 (개선) |
| E1 | 여유분 | CLI 조작 | `lifting_object` weight ↓ (15→예: 3) | 들기 유인 약화 시 EE만 근처서 맴도는가(접근 보상만 수확)? |
| E2 | 후보 | CLI 조작 | `reaching_object` 제거 | 접근 shaping 없이도 학습되나, 탐색 급격 악화? |
| E4 | 후보 | CLI 조작 | 매끄러움 커리큘럼 강화 제거(계속 −1e-4) | 부드러움 강제 없을 때 떨림/거친 동작 + 성공률 변화 |
| E6 | 후보 | 직접 설계 | `lifting_object` 이진 → 높이 비례 shaping | dense화가 학습 속도/최종 성능에 주는 영향 |

> reward hacking 후보 가설: (a) 들지 않고 접근 보상만 수확, (b) 큐브를 들되 목표로 안 옮김,
> (c) 큐브를 쳐서 튕겨 순간적으로 높이 게이트만 만족, (d) 패널티 과대 시 정지 정책.
> 각 사례는 **영상 거동 + 보상 항별 분해 곡선 + 성공률 괴리**(보상↑인데 성공률↓ 등)로 식별.

**보상 변형 적용 방법 (소스 확인 완료, 2026-06-18):** Isaac Lab은 Hydra로 env cfg 필드를 CLI
오버라이드한다(`hydra.py` env→dict→from_dict). **소스 미수정**으로 명령줄에서만 변경 → 완전 추적
가능(§8). `weight=0.0`이면 RewardManager가 해당 항을 매스텝 skip하되 항 리스트엔 남겨 `Episode_
Reward/<term>=0`으로 로깅(reward_manager.py:144) → baseline과 비교 컬럼 정렬 유지(None 제거보다 우월).
- **E3 (검증된 명령):** baseline 학습 명령에 다음 2개만 추가, 나머지 항·커리큘럼 불변(dry-run 표로 확인):
  ```
  env.rewards.object_goal_tracking.weight=0.0
  env.rewards.object_goal_tracking_fine_grained.weight=0.0
  ```
  (목표는 관측 `target_object_position`엔 그대로 남음 — E3는 *보상* 축만 변경.)
- **E5:** `env.rewards.action_rate.weight`/`joint_vel.weight`를 더 큰 음수로. 단 커리큘럼이 ~417 iter에
  -1e-1로 덮어쓰므로 `env.curriculum.action_rate.params.weight`/`joint_vel...`도 함께 키워야 실효(검증 완료).

### 4.2.1 E7 — 커스텀 hold 보상 (직접 설계, 소스 미수정)

**E3/E5와의 근본 차이:** E3/E5는 *기존* 보상 항을 CLI로 끄거나 키운 **"조작"**(부정적 방향, reward
hacking 유발). E7은 **새 reward term을 코드로 작성해 추가하는 "직접 설계"**(긍정적 방향, 개선). 이로써
프로젝트가 "보상을 망가뜨리면 어떻게 되나(E3/E5)"에 더해 **"보상을 더 잘 설계하면 고칠 수 있나(E7)"**
까지 다뤄 서사를 완결한다. (이 양면 대비가 §1의 탐구 주제 "보상 설계가 정책 행동을 바꾼다"의 완성형.)

**동기 (M1 베이스라인의 실측 약점):**
- **종료-직전 드리프트:** baseline seed 42 `min_dist_lifted` p50 0.067 vs `final_dist` p50 0.106 —
  큐브를 목표 근처까지 가져갔다가 **에피소드 끝에서 다시 벗어남**. (좋은 시드 123/7은 sub-cm로 유지하나
  seed 42는 정렬이 불안정.) 기존 `object_goal_tracking`은 *근접*은 보상하나 *유지*에 추가 유인이 없음.
- **가설:** "목표 근처에 **머무는 것**"에 직접 보상을 주면 드리프트가 줄고, 특히 불안정한 seed 42의
  성공률이 오른다. (이미 100%인 seed 123/7은 성공률 천장 → 개선은 **연속 지표 final_dist 드리프트
  감소**와 **seed 42 성공률 상승**으로 측정.)

**reward term 후보 설계 (구현 시 1개 확정):**
- (a) **sustained-proximity 보너스:** `lifted ∧ (‖obj−goal‖<r_tight)` 가 **연속 N스텝** 유지되면 가산
  (성공판정 §5.1과 같은 hold 개념을 보상에 직접 인코딩). r_tight≈0.05, N≈10.
- (b) **목표 근처 저속 패널티:** 목표 근처에서 큐브/EE 속도에 음의 보상 → "갖다 두고 멈춤" 유도(드리프트 억제).
- (c) **시간 가중 근접:** 에피소드 후반일수록 근접 보상 가중치↑ → 끝까지 유지할 유인.
- 1축 원칙: **E7은 새 항 1개만 추가**, 기존 6개 항·가중치·커리큘럼은 baseline 그대로(추가만, 변경 없음).

**구현 메커니즘 (소스 확인 완료 — IsaacLab 소스 미수정):**
- **CLI로 새 term 추가는 불가(소스 확인):** `update_class_from_dict`가 cfg에 없는 키에 **KeyError**
  (`dict.py:165`). 따라서 E3/E5식 `+env.rewards.hold=...` 주입 불가 → **코드(cfg 서브클래스)가 필수**.
  이것이 E7이 "조작"이 아니라 "직접 설계"인 소스적 근거.
- **새 term 등록 경로:** RewardManager는 `cfg.__dict__`를 순회(`reward_manager.py:221`)하므로
  **RewardsCfg 서브클래스에 `RewTerm` 필드 1개 추가** → 자동 등록. 함수 시그니처는 기존 `mdp/rewards.py`와
  동일: `func(env, **params) -> torch.Tensor[num_envs]`. (stateful이면 `ManagerTermBase` 클래스 term 사용
  — RewardManager가 `_class_term_cfgs`로 reset까지 관리.)
- **코드는 전부 `RL_isaac/` 안**(IsaacLab 트리 미수정): ① 커스텀 보상 함수/클래스 모듈,
  ② `FrankaCubeLiftEnvCfg`+RewardsCfg 서브클래스(hold term 추가, 기존 6항 불변), ③ `gym.register`로
  새 학습 task id(agent cfg는 stock `LiftCubePPORunnerCfg` 재사용 → experiment_name 그대로 `franka_lift`),
  ④ stock `train.py`에 `import <our_pkg>` 한 줄 더한 얇은 래퍼(`RL_isaac/scripts/`).
- **평가는 무변경 재사용:** hold term은 obs/action 공간을 안 바꾸므로 체크포인트는 stock play env와 호환.
  `eval_success.py`(object→goal 직접 측정, reward 무관)를 **stock `-Play-v0` task로 그대로** 사용 가능
  (E7용 등록·수정 불필요). run dir는 manifest로 추적(E3/E5와 동일).
- §8 "소스 직접 수정보다 cfg/별도 파일로 추적" 원칙과 양립: 변경이 전부 우리 레포 안에 격리·버전관리.

**평가:** baseline과 **seed-paired**(42/123/7), §7 동일 프로토콜. 핵심 측정 = (1) seed 42 성공률↑ 여부,
(2) 전 시드 `final_dist` 드리프트(= final_dist − min_dist_lifted) 감소 여부, (3) 영상에서 "갖다 두고 유지"
거동 강화. 천장 효과(123/7 이미 100%) 때문에 성공률 단독이 아니라 **연속 드리프트 지표**를 주지표로 본다.

### 4.3 reward hacking 관찰 방법

- **보상 항별 분해 로깅:** tensorboard에 항목별 reward가 분리되어 찍히므로, "총 보상은 오르는데
  특정 항만 비대"하거나 "성공률과 보상이 괴리"되는 패턴을 탐지.
- **성공률 vs 평균 보상 괴리** 추적 (보상 해킹의 1차 신호).
- **행동 영상** (Play): 사용자 관찰 → 정성 기술(접근/잡기/이송/튕김/정지 중 무엇).
- 의심 사례는 `docs/`에 **재현 cfg + 곡선 + 영상 경로 + 해석**으로 상세 기록(프로젝트 핵심 기록물).

---

## 5. 성공 판정 (직접 정의)

### 5.1 정의 — **확정 (M1 베이스라인 분포로 보정 완료, 2026-06-18)**

태스크 의미(큐브를 들어 목표 pose로 이송)에 맞춰 **에피소드 성공**을 다음으로 확정:

> **성공 = 에피소드 내에서 (큐브 z > `lift_height` = 0.04 m) 그리고
> (‖큐브−목표‖ < `dist_thresh` = **0.08 m**) 인 상태가 **연속 `hold_steps` = 10 스텝(0.2s) 이상**
> 유지됨.** (sustained 정의 — 순간 튕김을 성공으로 오인하지 않기 위함.)

- **임계값 보정 근거:** 베이스라인(seed 42, model_1499) 512 에피소드 평가의 sustained-success
  vs `dist_thresh` 곡선: `{0.05:0.236, 0.06:0.354, 0.08:0.529, 0.10:0.701}`.
  **0.08 m → 52.9%**로 목표 대역(50~80%) 중앙에 위치, M2 양방향(개선/악화) 헤드룸 확보.
  (대안: 0.10 m → 70.1%. 0.08 채택 이유는 핵심 M2 실험 E3/E5가 *악화* 케이스라 바닥 여유 필요.)
- **계측 도구:** `scripts/eval_success.py` (object→goal 직접 측정. 내장 `Metrics/object_pose/
  position_error`는 EE→goal이라 부적합). `--dist_thresh_sweep`로 여러 임계값을 1패스에 동시 평가,
  raw 배열을 JSON에 저장 → 임계값 재보정이 sim 재실행 없이 오프라인 가능.
- **고정 평가 설정:** `--num_envs 64 --eval_seed 1000 --num_episodes 8` (=512 에피소드). 전 실험 동일.

### 5.2 보조 지표

- 평균 최종 목표 거리, 들기까지 걸린 스텝, 낙하(`object_dropping`) 비율, 에피소드 평균 보상.

---

## 6. M3 — 분석

- **보상 구성별 비교표:** 각 실험(베이스라인 + E1~En) × {성공률, 보조 지표, 정성 거동}.
- **학습 곡선 비교:** 총 보상 + 항별 분해, 시드 분산(평균±범위).
- **서술:** "보상 설계가 정책에 미치는 영향" — 어떤 항이 어떤 행동을 만들고, 어떤 변형이
  reward hacking을 유발/해소했는지. PushT 프로젝트식 "무대-탐구주제" 프레이밍 유지.

---

## 7. 평가 프로토콜 (공정 비교 — PushT §6 교훈 적용)

모든 모델(베이스라인·실험군)을 **동일 조건**에서 평가한다:

1. **고정 평가 시드 = {1000}** (학습 시드 {42,123,7}와 **분리** — 환경 초기화 누수 방지).
   학습 시드별 모델을 모두 동일 eval 시드 {1000}로 평가.
2. **고정 env 수·고정 스텝수**로 동일 표본 크기. (예: 50 env × 250 스텝 × K회.)
3. **동일 성공 판정**(§5.1) 적용. 보상값이 아니라 성공률·보조 지표로 비교.
4. **다중 시드 평균±범위** 보고. 단일 시드/단일 실행 결론 금지.
   **+ seed-paired 비교 필수:** baseline과 변형을 *같은 학습 시드끼리* 1:1로 비교한다.
   (M1에서 베이스라인 시드 분산이 큼을 확인 — seed 42=53% vs seed 123=100%. basin 효과를
   통제하려면 시드별 짝비교가 필수. 시드 평균 단독 비교는 분산에 묻힘. `docs/M1_notes.md`.)
5. **Play=corruption off**(관측 노이즈 비활성)로 평가 일관성 확보(기본 PLAY cfg가 이미 off).
6. 변경은 보상 1축만 — 평가 파이프라인·환경·하이퍼파라미터는 전 실험 동일.

---

## 8. 재현성 / 로깅 규약

- 모든 학습은 `--seed` 명시, 헤드리스 백그라운드 + 로그 파일(`logs/*.log`).
- 실행 명령·timestamp·num_envs·iter·곡선·성공률을 `docs/`의 마일스톤 노트에 기록.
- 보상 변형은 코드 직접 수정보다 **cfg override/별도 파일**로 추적 가능하게.
- 커밋: 영어, conventional commits. **Claude 공동저자 트레일러 금지**(저자=사용자 단독).
- 명령 앞 `TERM=xterm` 필수, 실행은 `./isaaclab.sh -p <script>` (CLAUDE.md 환경 섹션).

---

## 9. 위험 / 미해결

- **수렴 비용:** lift는 reach보다 어려움(들기+이송). 1500 iter × 4096 env가 길 수 있음 →
  M1에서 실제 소요/곡선 보고 iter·env 조정.
- **VRAM:** 16GB에서 4096 env가 OOM이면 단계 하향(통제 변수이므로 **확정 후 전 실험 동일 적용**).
- ~~성공 판정 임계값~~ **해결(2026-06-18):** lift_height 0.04 / dist_thresh **0.08** / hold 10 으로 §5.1 확정.
- **커리큘럼 상호작용:** action_rate/joint_vel 커리큘럼(~417 iter)이 보상 변형과 엉킬 수 있음 →
  M2에서 커리큘럼 자체가 변수일 땐(E4/E5) 명시적으로 분리.
- **단일 시드 함정:** 보상 변형 효과가 시드 노이즈에 묻힐 수 있음 → 다중 시드 필수(§4.1, §7).

---

## 10. 마일스톤 체크박스 (이 문서가 기준)

- [x] M0: 스택 검증 (Reach, 기본 보상, 50 iter 파이프라인 한 바퀴). `docs/M0_notes.md`.
- [x] M1: 태스크 확정(Lift-Cube-Franka) + 베이스라인 3시드(42/123/7) 1500 iter 수렴 + 평가 +
      성공판정·평가 프로토콜 확정(§5.1). **baseline 성공률 0.843, 범위 [0.53,1.00]**(큰 시드 분산
      발견: 2/3 시드 100%, seed 42 53%). 상세 `docs/M1_notes.md`. (선택: 영상 정성 확인은 미완.)
- [x] M2: 보상 항 변형 3실험 seed-paired 완료 — E3(이송 제거→과행동), E5(패널티 ×10→무행동),
      E7(hold 보상 직접 설계→개선, mean 성공률 0.843→1.000). reward hacking 관찰·기록. `docs/M2_notes.md`.
- [x] M3: 종합 비교·보상 항 분해·시드 분산 분석 + "보상 설계가 정책을 만든다" 3축 서술 + 한계. `docs/M3_analysis.md`.
- [ ] M4: (선택) PPO vs SAC 또는 추가 보상 실험. 시뮬 내 완결. (현재 스킵 예정 — 핵심 서사 완결.)
- [ ] M5: 마감 — 데모 GIF, README(보상 실험 스토리), Future work(sim-to-real + 고-W hacking 탐색 명시).
