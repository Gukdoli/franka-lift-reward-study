# M2 (보상 설계 실험) 실행 기록 — 2026-06-18~

목적: 베이스라인(기본 보상) 대비 **보상 항을 한 번에 하나씩** 바꿔 행동 변화를 측정하고
reward hacking을 관찰. 설계·통제변수·평가 프로토콜은 `docs/SPEC.md` §4/§5/§7, 베이스라인은
`docs/M1_notes.md` 참조.

**통제 변수 (전 실험 고정):** num_envs 4096, max_iterations 1500, 학습 시드 {42,123,7},
평가 = eval_seed 1000 · 64env × 8ep(512 에피소드) · 성공판정 dist<0.08 / hold≥10.
**비교는 seed-paired** (42vs42, 123vs123, 7vs7). 보상 변형은 **CLI hydra override만**(소스 미수정).

## 베이스라인 기준 (M1, 재인용)

| seed | 성공률@0.08 | min_dist_lifted p50 | 종료 reward |
|---|---|---|---|
| 42  | 0.529 | 0.067 m | ~100 |
| 123 | 1.000 | 0.0026 m | ~147 |
| 7   | 1.000 | 0.0071 m | ~148 |

baseline run dirs: 42=`2026-06-18_12-13-24`, 123=`2026-06-18_12-33-01`, 7=`2026-06-18_12-47-55`.

---

## E3 — `object_goal_tracking` (항 3,4) 제거

**가설:** 목표 이송 보상(`object_goal_tracking` w16 + `_fine_grained` w5)을 제거하면,
정책은 **큐브를 들기만 하고 목표 위치로 옮기지 않는다**(들기 보상 w15 + 접근 w1만 남으므로).
→ `lifted_ever`는 높게 유지되나 **성공률(목표 도달)은 ~0으로 붕괴**, `min_dist_lifted`/`final_dist`
분포가 크게 멀어질 것. 목표는 관측엔 남지만(보상만 제거) 정책이 쓸 유인이 없음.

**변형 (검증된 override, 나머지 항·커리큘럼 불변 — SPEC §4.2 dry-run 표로 확인):**
```
env.rewards.object_goal_tracking.weight=0.0
env.rewards.object_goal_tracking_fine_grained.weight=0.0
```

**학습 명령 (3시드 순차, 헤드리스 백그라운드):**
```bash
cd /home/user/RL_isaac/IsaacLab
for s in 42 123 7; do
  TERM=xterm ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Lift-Cube-Franka-v0 --headless --num_envs 4096 --max_iterations 1500 --seed $s \
    env.rewards.object_goal_tracking.weight=0.0 \
    env.rewards.object_goal_tracking_fine_grained.weight=0.0 \
    > logs/m2_e3_train_s${s}.log 2>&1
done
# run dir 매핑: logs/m2_e3_runs.txt
```

**평가 명령 (seed별, baseline과 동일 프로토콜):**
```bash
TERM=xterm ./isaaclab.sh -p /home/user/RL_isaac/scripts/eval_success.py \
  --task Isaac-Lift-Cube-Franka-Play-v0 --load_run <E3_timestamp> \
  --num_envs 64 --eval_seed 1000 --num_episodes 8 --headless
```

### E3 run dirs

| seed | E3 run dir | 종료 reward |
|---|---|---|
| 42  | 2026-06-18_13-14-29 | 67.2 |
| 123 | 2026-06-18_13-26-04 | 69.6 |
| 7   | 2026-06-18_13-37-34 | 64.9 |

> E3 보상엔 goal_tracking(w16+w5)이 빠져 reward 상한 자체가 낮음 → **baseline reward와 직접
> 비교 불가**(보상함수가 다름). 비교는 성공률·거리 분포로만. 단 E3 reward는 3시드 64.9~69.6으로
> **타이트**(baseline은 100 vs 147 이분) — 목표항이 빠지자 시드 분산도 사라짐(들기 행동만 남아 동일 수렴).

### E3 결과 — seed-paired (eval_seed 1000, 512 ep, dist<0.08/hold≥10)

| seed | lifted_ever | 성공률@0.08 (E3 → base) | min_dist_lifted p50 (E3 → base) |
|---|---|---|---|
| 42  | 1.000 | **0.000** ← 0.529 | **0.185 m** ← 0.067 |
| 123 | 1.000 | **0.016** ← 1.000 | **0.229 m** ← 0.0026 |
| 7   | 1.000 | **0.000** ← 1.000 | **0.202 m** ← 0.0071 |

### E3 영상

- baseline(seed 123, 100%): `logs/rsl_rl/franka_lift/2026-06-18_12-33-01/videos/play/rl-video-step-0.mp4`
- E3(seed 123, 0%): `logs/rsl_rl/franka_lift/2026-06-18_13-26-04/videos/play/rl-video-step-0.mp4`
- 사용자 관찰(2026-06-18): E3는 "큐브를 들고 멈춤" 확인. baseline은 큐브를 집어 **공중의 목표
  좌표축 마커 지점까지 운반해 유지**(정상 이송) — 거리 지표(2.6mm 최근접)와 영상 거동 일치 확인.
  → 측정/목표 해석이 실제 거동과 정합함을 사용자가 검증.

### E3 해석

- **가설 완전 확인.** goal_tracking 제거 → 3시드 모두 `lifted_ever=1.0`(들기는 유지, 들기·접근
  보상 그대로) 이지만 **성공률 ~0**(목표 도달 실패), 큐브가 목표에서 **18~23cm** 떨어진 채 멈춤
  (baseline은 sub-cm~6cm). 즉 **큐브를 들기만 하고 목표로 옮기지 않는다.**
- **핵심 메시지:** 목표 이송 행동은 전적으로 `object_goal_tracking` 보상이 만들어낸 것.
  그 항이 사라지자, **베이스라인에서 완벽(100%)했던 좋은-분지 시드(123,7)조차 완전 실패** →
  이 행동 변화는 시드 운(basin)이 아니라 **보상 설계가 직접 만든 것**임을 seed-paired로 입증.
- **분류:** 적대적 reward hacking(보상 허점 악용)이라기보다 **"보상에 없는 행동은 학습되지 않는다"**
  의 깨끗한 통제 시연. 정책은 정확히 보상된 것(들기)만 최적화. M2의 대비 기준점으로 적합.
  (악용형 hacking은 E5의 "패널티 회피용 정지" 가설에서 더 직접 관찰 예정.)

---

## E5 — 매끄러움 패널티 과대 (`action_rate`/`joint_vel`)

**가설:** 매끄러움 패널티(`action_rate_l2`, `joint_vel_l2`)를 크게 키우면, 정책이 패널티를 피하려고
**거의 움직이지 않는 소극/정지 정책**으로 수렴(E3와 반대 방향 — "무행동"). → `lifted_ever`·성공률 하락,
움직임 자체가 줄어듦. 과도하면 들기조차 포기.

**커리큘럼 주의(검증 완료):** baseline은 reward.weight −1e-4 → 커리큘럼이 ~417 iter에서 −1e-1로
덮어씀. 따라서 **reward.weight와 curriculum.params.weight 둘 다** 키워야 실효. dry-run으로 확인:
- 보상표: `action_rate`/`joint_vel` = 변경값, 나머지 항(reaching1/lifting15/goal16·5) 불변. ✓
- 커리큘럼 격리 dry-run(num_steps=48로 조기 발화): `Curriculum/action_rate`가 발화 후 **−1.0으로
  점프(−0.1 아님)** → curriculum override가 실제로 적용됨을 입증. ✓

**변형 (검증된 override, 배수 = 베이스라인 −1e-1 대비):**
```
env.rewards.action_rate.weight=<W>      env.curriculum.action_rate.params.weight=<W>
env.rewards.joint_vel.weight=<W>        env.curriculum.joint_vel.params.weight=<W>
```

**배수 탐색 전략 (seed 42 단일 먼저):** W=−1.0(10배)부터. 확연한 소극/정지면 → 3시드 확장.
약하면(여전히 잘 움직이고 성공) → −5, −10으로 키워 재시도. 배수 확정 후 3시드 본 실험(seed-paired).

### E5 배수 탐색 (seed 42)

| W (배수) | run dir | 종료 reward | 성공률@0.08 | min_dist_lifted p50 | 판정 |
|---|---|---|---|---|---|
| −1.0 (×10) | 2026-06-18_16-26-05 | 0.55 | 0.000 | **0.385 m** | 확연한 소극/정지 → ×10 채택 |

- **runtime 확인:** `Curriculum/action_rate=-1.0` 유지(커리큘럼 발화 후에도 −0.1로 안 돌아감 ✓).
- **소극 정책 증거:** 학습 패널티 합이 거의 0(`action_rate -0.003`, `joint_vel -0.029`) → 관절 속도가
  강하게 억제됨(팔이 거의 안 움직임). `lifting_object` 에피소드 보상 0.12(≈0.4 들린스텝/250) → 큐브를
  사실상 못 듦. min_dist 0.385m = 큐브가 테이블 근처에 머묾(공중 목표서 38cm).
- **측정 주의(중요):** `lifted_ever=1.0`은 여기선 오해 소지 — 큐브 스폰 z=0.055가 lift 임계 0.04보다
  약간 위라, **정지 정책이어도 스폰 직후 잠깐 임계 초과** → lifted_ever가 1로 찍힘(spawn artifact).
  따라서 E5 판정은 lifted_ever가 아니라 **min_dist_lifted + 움직임 패널티 + 영상**으로 한다.
- **min_dist 순서(핵심 지표):** baseline 0.067 → E3 0.185 → **E5 0.385**(최악). 보상 변형별 행동 차이가
  단일 연속 지표로 깔끔히 정렬됨.
- **사용자 영상 관찰(2026-06-18, seed 42 ×10):** "안 움직여" — 팔이 거의 정지. metric(움직임 패널티
  합≈0, min_dist 0.385m)과 영상 거동 일치. "과한 매끄러움 패널티 → 정지가 최적" 가설 정량+정성 입증.
  영상: `logs/rsl_rl/franka_lift/2026-06-18_16-26-05/videos/play/rl-video-step-0.mp4`

**E5 seed 42 정량 상세 (eval, 512 ep):**

| 지표 | 값 | 의미 |
|---|---|---|
| 성공률 (전 임계 0.03~0.10) | **전부 0.000** | 어떤 느슨한 기준에서도 목표 도달 실패 |
| best_hold@0.08 p50/p90/max | **0 / 0 / 0** | 큐브가 목표 0.08m 이내에 단 1스텝도 머문 적 없음 |
| min_dist_lifted p10/p50/p90 | 0.276 / 0.385 / 0.497 | 최선(p10)도 28cm, 중앙 38cm — 목표 근처에 못 감 |
| final_dist p50 | 0.414 | 종료시점 41cm(최근접 38cm보다 더 멂 → 거의 안 움직임) |
| lifted_ever | 1.000 (※artifact) | 스폰 settling 때문, 실제 들기 신호 아님 |

- **보상 항별 분해 (학습 종료, 에피소드 합):** `reaching_object` 0.0006, `lifting_object` 0.12,
  `object_goal_tracking` 0.020 — 전부 **거의 0**(=접근·들기·이송 모두 사실상 안 함).
  패널티 `action_rate` −0.003, `joint_vel` −0.029 — 절댓값이 작음(가중치 −1.0인데도) → 정책이
  움직임 자체를 0에 가깝게 만들어 패널티를 회피. Mean reward 0.55 ≈ 무행동.

**E5 해석:**
- **가설 완전 확인 — "무행동(passive) reward hacking".** 매끄러움 패널티를 10배(−1.0)로 키우자,
  정책은 태스크를 푸는 대신 **움직임을 0에 수렴시켜 패널티를 회피**하는 것을 최적해로 학습. 큐브를
  들지도(lifting≈0) 옮기지도(success 0, min_dist 0.385) 않고 팔이 정지.
- **E3와 대비(M2 핵심 서사):** E3는 *보상에 없는 행동은 안 함*(이송 보상 제거 → 들고 멈춤, "과소
  행동"), E5는 *패널티가 큰 행동을 안 함*(움직임 패널티 과대 → 정지, "무행동"). 둘 다 단일 보상 축
  변경만으로 정반대 실패 모드를 유발 → **"보상이 행동을 만든다"를 양면으로 시연**.
- **measurement 교훈:** `lifted_ever`는 스폰 높이(0.055>0.04) 때문에 정지 정책에서도 1로 찍히는
  artifact. E5처럼 극단적 무행동에선 이진 지표가 오도할 수 있어, **연속 지표(min_dist_lifted)와
  보상 항 분해**가 진짜 신호. (M1에서 baseline도 lifted_ever=1.0이었는데, 그땐 실제로 들었음 —
  지표 하나만으로 판단 금지.)
- **배수 채택:** ×10에서 이미 극단적 정지 → −5/−10 불필요. seed 123/7로 ×10 확장해 seed-paired 완성.

### E5 결과 — seed-paired (×10, 3시드, eval_seed 1000, 512 ep)

| seed | E5 run dir | 종료 reward | 성공률@0.08 (E5 → base) | min_dist_lifted p50 (E5 → base) |
|---|---|---|---|---|
| 42  | 2026-06-18_16-26-05 | 0.55 | **0.000** ← 0.529 | **0.385 m** ← 0.067 |
| 123 | 2026-06-18_16-38-38 | 0.55 | **0.000** ← 1.000 | **0.385 m** ← 0.0026 |
| 7   | 2026-06-18_16-52-22 | 0.44 | **0.000** ← 1.000 | **0.385 m** ← 0.0071 |

- **3시드 결과가 소수점까지 동일(min_dist 0.385/0.322/0.276)** — 정책이 완전 수동이라 큐브를 사실상
  안 건드림 → 큐브 궤적이 정책이 아니라 **eval_seed 1000 물리(스폰+settle)만으로 결정**됨. 독립 학습한
  3정책이 모두 같은 "무행동 attractor"로 수렴했다는 강한 증거(시드 분산조차 사라짐 — E3와 같은 패턴).
- **seed-paired 결론:** baseline에서 100%였던 좋은-분지 시드(123,7)도 E5에선 0% → 정지 행동은 시드
  운이 아니라 **과한 패널티가 직접 만든 것**. E3와 동일하게 인과를 seed-paired로 입증.


---

## E7 — 커스텀 hold 보상 (직접 설계, 소스 미수정)

**위치:** E3/E5는 기존 항 CLI 조작(망가뜨리기). E7은 **새 reward term을 코드로 추가**(개선) —
SPEC §4.2.1 설계. baseline 종료-드리프트(min_dist 0.067 < final 0.106)와 seed 42 정렬 불안정(53%)을
타깃으로 "목표 좁은 구역 체류"에 직접 보상.

**보상 정의 (stateless 지시함수, 기존 tanh와 다른 형태):**
```
object_goal_hold = 1.0  if (lifted ∧ ‖obj−goal‖ < r_hold)  else 0.0     # weight W
```
- `r_hold=0.05` (성공판정 0.08보다 타이트 → 개선이 tautology 아님), `minimal_height=0.04`.
- 기존 `object_goal_tracking`(매끄러운 tanh, 중심 추격)과 달리 **구역 안이면 평평** → "갖다 두고
  머무름"을 보상(에피소드 보상 ∝ 체류 스텝수). 드리프트 직접 겨냥.

**구현 (전부 `RL_isaac/`, IsaacLab 미수정 — dry-run 검증 완료):**
- `custom_rewards/rewards.py` : `object_goal_hold(env, r_hold, minimal_height, command_name, ...)`.
- `custom_rewards/hold_env_cfg.py` : `RewardsCfg` 서브클래스(`HoldRewardsCfg`)에 term 1개 추가 +
  `FrankaCubeLiftEnvCfg` 서브클래스. 기존 6항·가중치·커리큘럼 불변.
- `custom_rewards/__init__.py` : `gym.register("Isaac-Lift-Cube-Franka-Hold-v0", ...)`, agent는
  stock `LiftCubePPORunnerCfg` 재사용(experiment_name `franka_lift` → run dir 동일 위치, manifest 추적).
- `scripts/train_e7.py` : stock train.py 복사 + (sys.path 설정 + `import custom_rewards`) 2줄만 추가.
- **평가:** stock `-Play-v0` + `eval_success.py` 무변경 재사용(hold term은 obs/action 불변 → 호환).
- **dry-run 확인:** 보상표 7항(baseline 6 + `object_goal_hold`=5.0), CLI `env.rewards.object_goal_hold.
  weight=W` 오버라이드 동작, 에러 없음.

**W 프로빙 (seed 42 먼저):** W=5부터. 판정 = ① seed 42 성공률↑ ② 드리프트(final_dist − min_dist) 감소.
- **구역 걸치기 hacking 관찰:** 지시함수라 구역 안이면 평평 → W 과대 시 정밀 운반 대신 **0.05 가장자리에
  대충 걸쳐 체류 스텝만 수확** 가능. 신호 = 드리프트는 줄었는데 min_dist가 0.05 근처서 멈추고 중심
  (sub-cm)까진 안 감. 나오면 "개선용 보상조차 과하면 새 hacking" 사례로 기록.

### E7 W 프로빙 (seed 42, baseline 비교)

baseline seed 42: 성공률@0.08 **0.529**, min_dist_lifted p50 **0.067**, final_dist p50 **0.106**
(드리프트 = final − min ≈ **0.039**).

| W | run dir | 종료 reward | 성공률@0.08 | min_dist p50 | final_dist p50 | 드리프트 | 판정 |
|---|---|---|---|---|---|---|---|
| 0 (base) | 2026-06-18_12-13-24 | ~100 | 0.529 | 0.067 | 0.106 | 0.039 | (기준) |
| 5 | 2026-06-18_17-18-35 | 167 | **1.000** | **0.0032** | **0.0051** | **0.0019** | 큰 개선·hacking 없음 → W=5 채택 |

- **개선 확인 (seed 42, 가장 불안정했던 시드):** 53% → **100%**, 드리프트 39mm → **1.9mm**(거의 소멸).
- **구역 걸치기 hacking 없음:** min_dist p50 **3.2mm**, p10 1.1mm — r_hold(50mm) 가장자리가 아니라
  **중심까지 정밀 수렴**. hold 보너스가 기존 `_fine_grained`(중심 추격)를 덮어쓰지 않고 **보완** →
  "정밀 운반 + 유지" 둘 다 달성. (지시함수의 평평함이 우려됐으나 W=5에선 다른 항이 중심을 잡아줌.)
- **보상 항 분해(학습 종료):** `object_goal_hold` 4.19(≈42 in-zone스텝/250 수확), `lifting_object` 13.4,
  `object_goal_tracking` 13.4 — 태스크를 제대로 풀면서 hold 보상도 받음(보상 간 충돌 없음).
- **W=5 확정** → 3시드(42/123/7) seed-paired 확장. (123/7은 baseline 이미 100% 천장 → 주지표는
  드리프트 감소; seed 42가 성공률 개선의 핵심 증거.)
- **사용자 영상 관찰(2026-06-18, seed 42 W=5):** "드리프트 없어" — 큐브를 목표로 가져가 유지,
  종료-드리프트 사라짐. metric(드리프트 1.9mm)과 일치. hold 보상이 의도대로 "갖다 두고 유지" 생성.

### E7 결과 — seed-paired (W=5, 3시드, eval_seed 1000, 512 ep)

| seed | 성공률@0.08 (E7 → base) | min_dist p50 (E7 → base) | 드리프트 final−min (E7 → base) |
|---|---|---|---|
| 42  | **1.000** ← 0.529 | **0.0032** ← 0.067 | **0.0019** ← 0.039 |
| 123 | 1.000 ← 1.000 | 0.0039 ← 0.0026 | 0.0034 ← 0.0018 |
| 7   | 1.000 ← 1.000 | 0.0044 ← 0.0071 | 0.0008 ← 0.0020 |

- **mean 성공률 0.843 → 1.000** (전 시드 100%). **baseline의 큰 시드 분산(범위 [0.53,1.0])이 사라짐.**
- **구역 걸치기 hacking 없음 (전 시드):** min_dist p50 3.2/3.9/4.4mm — 모두 sub-cm 중심 수렴(가장자리 0.05 아님).

### E7 해석

- **표적 약점을 정확히 고침.** E7은 baseline의 *실측 약점*(seed 42의 종료-드리프트·정렬 불안정)을
  겨냥해 설계됐고, **그 약점이 있던 곳(seed 42)에서 극적 개선**(53%→100%, 드리프트 39mm→1.9mm,
  min_dist 67mm→3.2mm). 이미 완벽했던 seed 123/7은 sub-cm 천장이라 변화가 **노이즈 수준**
  (123 미세 악화 3.4mm, 7 미세 개선 0.8mm — 둘 다 1~2mm 차로 무의미). → **고장난 시드를 구하되
  멀쩡한 시드는 안 건드림.**
- **핵심 메시지(E3/E5와 대비, 서사 완결):** E3/E5는 보상을 *빼거나 과하게* 해서 정책을 **망가뜨렸고**
  (과행동/무행동), E7은 새 항을 *직접 설계해 추가*해서 약점을 **고쳤다**(드리프트 제거, 분산 소멸).
  세 실험이 합쳐져 **"보상 설계가 정책 행동을 만든다"를 양방향(망가뜨리기↔개선)으로 시연**.
- **measurement 일관성:** baseline 성공판정 기준으로 보면 mean 0.843→1.000이 헤드라인이나, 천장
  효과(123/7) 때문에 **개선의 본체는 seed 42**이고 보조 지표(드리프트·min_dist)가 그것을 정량화.
- **hacking 부재 이유:** 지시함수(평평)의 "가장자리 걸치기" 우려는 W=5에서 미실현 — 기존
  `_fine_grained`(중심 추격, std 0.05)가 여전히 중심을 잡고, hold 보너스는 "유지" 유인만 추가.
  (보상 간 보완. 高 W에선 균형이 깨질 수 있어 별도 프로빙 가능 — 미실시.)
