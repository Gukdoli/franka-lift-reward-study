# M1 (베이스라인 + 평가 프로토콜) 실행 기록 — 2026-06-18

목적: 본 태스크 `Isaac-Lift-Cube-Franka-v0` 확정 후, **기본 보상 그대로** 수렴까지 학습해
베이스라인 성공률/곡선을 확보하고, M2 전 실험이 공유할 **성공 판정·평가 프로토콜**을 확정.
설계 근거는 `docs/SPEC.md`, 태스크 소스 분석도 SPEC §2 참조.

## 확정 사항

- **본 태스크:** `Isaac-Lift-Cube-Franka-v0` (학습) / `-Play-v0` (평가). Franka + DexCube lift-to-pose.
- **성공 판정 (SPEC §5.1, 보정 완료):** `lift_height=0.04`, `dist_thresh=0.08`, `hold_steps=10`
  — object→goal 거리가 0.08m 이내이고 큐브가 들린 상태가 연속 10스텝(0.2s) 유지되면 성공.
- **고정 평가 프로토콜:** `--num_envs 64 --eval_seed 1000 --num_episodes 8` (=512 에피소드).
  학습 시드({42,123,7})와 평가 시드({1000}) 분리. 전 M2 실험 동일 적용.

## 실행한 명령 (재현용)

```bash
cd /home/user/RL_isaac/IsaacLab

# 1) 베이스라인 학습 (seed 42, 기본 보상, 헤드리스 백그라운드)
TERM=xterm ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Lift-Cube-Franka-v0 --headless --num_envs 4096 --max_iterations 1500 --seed 42
# 로그: logs/m1_lift_train_s42.log (exit 0). 소요 ~13분, VRAM ~3GB/16GB (OOM 없음).

# 2) 성공률 평가 + 임계값 보정 sweep (object→goal 직접 측정)
TERM=xterm ./isaaclab.sh -p /home/user/RL_isaac/scripts/eval_success.py \
  --task Isaac-Lift-Cube-Franka-Play-v0 --load_run 2026-06-18_12-13-24 \
  --num_envs 64 --eval_seed 1000 --num_episodes 8 --headless
# 로그: logs/m1_eval_baseline_s42.log. 결과 JSON: <run>/eval_success.json
```

## 학습 결과 (seed 42)

- 학습 디렉터리: `logs/rsl_rl/franka_lift/2026-06-18_12-13-24/`
  - 체크포인트 50 iter마다 (`model_0.pt` … `model_1499.pt`), tensorboard `events.*`.
- **Mean reward 곡선:** 0.7(iter~3) → 73(iter~200) → 102(iter~373) → ~100~110 plateau(이후).
  - 수렴 확인. action_rate/joint_vel 커리큘럼(~417 iter, -1e-4→-1e-1)에도 보상 안정 유지.
  - 보상 항 분해(초반): `lifting_object`가 가장 먼저 켜짐 → 들기부터 학습, 이후 goal_tracking 상승.

## 평가 결과 (seed 42 model_1499, 512 에피소드, eval_seed 1000)

- **`lifted_ever = 1.000`** — 모든 에피소드에서 큐브를 듦. **들기는 완전히 해결됨.**
  병목은 들기가 아니라 **목표 위치 정렬**.
- **성공률(확정 기준 dist<0.08, hold≥10): 0.529.** (final-state 변형: 0.123.)
- **거리 분포:** `min_dist_lifted`(들린 동안 목표 최근접) p10/p25/p50/p75/p90 =
  0.023/0.043/0.067/0.099/0.136. `final_dist`(종료시점) p50 = 0.106.
- **임계값 보정 곡선 (sustained, hold≥10):**

  | dist_thresh | 0.03 | 0.04 | 0.05 | 0.06 | 0.08 | 0.10 |
  |---|---|---|---|---|---|---|
  | success | .088 | .141 | .236 | .354 | **.529** | .701 |

  → 0.08 채택(대역 50~80% 중앙, M2 악화 실험 헤드룸). 0.10(70%)은 대안으로 기록.

## 다중 시드 결과 — **큰 시드 분산 발견 (중요)**

| seed | run dir | 종료 Mean reward | 성공률(dist<0.08, hold≥10) | min_dist_lifted p50 |
|---|---|---|---|---|
| 42  | 2026-06-18_12-13-24 | ~100 | **0.529** | 0.067 m |
| 123 | 2026-06-18_12-33-01 | ~147 | **1.000** (모든 임계서 100%) | **0.0026 m** |
| 7   | 2026-06-18_12-47-55 | ~148 | **1.000** (모든 임계서 100%) | 0.0071 m |

**베이스라인 결론: 보통은 태스크를 완전 해결(2/3 시드 → 100%, reward ~147~148),
가끔 나쁜 basin에 갇힘(seed 42 → 53%, reward ~100). 성공률 평균 0.843, 범위 [0.53, 1.00].**

- **동일 1500 iter·동일 보상인데 결과가 극적으로 갈림.** 좋은 시드(123,7)는 sub-cm 정밀 배치까지
  완전 해결, seed 42는 "nail-or-miss" 이분 행동에 멈춤. → **PPO 시드 민감성**: 좋은 basin vs
  나쁜 basin. 첫 RL 프로젝트에서 흔한 현상이자, "통제 비교가 왜 필요한가" 서사에 그대로 쓸 소재.
- **결과적 함의 (M2 설계 보강):**
  1. **임계값(0.08)은 seed 42 분포로 보정됐음** → 좋은 시드(123)에선 포화(100%). 즉 ruler는
     베이스라인 *개선* 측정엔 둔감하나, **악화(E3/E5) 측정엔 충분**(100%/53% → ~0으로 명확히 하락).
     핵심 M2가 악화 실험이므로 ruler 유지 가능.
  2. **M2 비교는 반드시 seed-paired**로 한다: 같은 시드의 baseline vs 변형을 1:1 비교(시드 basin
     효과를 통제). 시드 평균만 비교하면 분산에 묻힘. SPEC §7의 "다중시드 평균±범위"에 더해
     **paired(시드별 짝지은) 비교**를 M2 평가에 명시(반영 완료).
  3. **이진 성공률 포화 → 연속 지표 병행:** 2/3 시드가 0.08에서 100% 포화라 이진 성공률은
     *부분적* 악화에 둔감할 수 있음. eval 스크립트가 이미 `min_dist_lifted`/`final_dist` 연속
     분포를 기록하므로, M2에선 **성공률 + 연속 거리 분포(중앙값/분위)** 를 함께 본다. 큰 악화
     (E3/E5 예상)는 이진 성공률만으로도 명확, 미세 변화는 연속 지표가 잡음.

## 관찰된 거동 특징 (M2 baseline로서 중요)

- **이분(bimodal) 행동:** `best_hold` p50=0, p90=116, max=186. 절반 가까운 에피소드는 0.05m
  이내로 단 한 스텝도 못 들어가고, 성공하는 에피소드는 100+ 스텝을 길게 유지. 중간이 드묾.
- **종료 직전 드리프트:** `min_dist_lifted`(p50 0.067) < `final_dist`(p50 0.106).
  큐브를 목표 근처까지 가져갔다가 에피소드 끝에서 다시 벗어나는 경향. (정밀 정렬/유지 미완성.)
  → seed 42 단일·1500 iter 기준. 더 긴 학습/다중 시드에서 재확인 필요.

## 비차단 경고

- play/eval 중 `Warp CUDA error: ... cuDeviceGetUuid` 출력(드라이버 CUDA13 vs Warp, cosmetic).
  학습·렌더·평가 정상.

## 평가 스크립트 메모 (`scripts/eval_success.py`)

- object→goal 거리·들림을 tf 없이 scene 직접 조회(`combine_frame_transforms`로 명령 pose를
  world로 변환 후 큐브 root와 거리). 내장 metric은 EE→goal이라 부적합해 직접 구현.
- 디버깅 이력: success 누적 텐서를 `inference_mode` 안에서 갱신하면 done env in-place 리셋이
  "inference tensor inplace update" 에러 → **bookkeeping은 inference_mode 밖, policy+step만 안**으로 수정.
- `--dist_thresh_sweep`로 여러 임계값을 1패스 동시 평가 + raw 배열 JSON 저장 → 임계값/hold
  재보정이 sim 재실행 없이 오프라인 가능(M2에서 동일 ruler 재사용).

## M1 종료 상태

- [x] 본 태스크 확정(Lift-Cube-Franka), 소스 기반 보상/관측/액션/성공판정 분석(SPEC §2).
- [x] 베이스라인 학습 3시드(42/123/7) 1500 iter 수렴 + 평가(각 512 ep) → 성공률 0.843, 범위 [0.53,1.00].
- [x] 성공판정·평가 프로토콜 확정(§5.1: dist 0.08/hold 10; 평가 seed 1000, 64env×8ep) + seed-paired 비교 명시.
- [x] eval 도구(`scripts/eval_success.py`) 구현·검증, 임계값 sweep 1패스 + raw JSON(오프라인 재보정).

### 남은 권장 작업 (M2 착수 전 선택)
- [ ] 베이스라인 Play 영상 1편 렌더 → 사용자가 거동(접근→들기→이송, seed 42의 드리프트) 확인.
      (헤드리스 검증은 끝났고, 영상은 정성 확인용이라 선택. M2와 병행 가능.)

## 다음: M2 (보상 설계 실험)
- E3(`object_goal_tracking` 항3,4 제거) — 가설: 들기만 하고 목표 이송 안 함.
- E5(`action_rate`/`joint_vel` 패널티 과대) — 가설: 거의 안 움직이는 소극 정책.
- 둘 다 동일 3시드(42/123/7)로 학습 → 동일 프로토콜 평가 → **seed-paired**로 baseline과 비교.
- 측정: 성공률(@0.08) + 연속 거리 분포 + 보상 항별 분해 곡선 + Play 영상 정성 거동.
