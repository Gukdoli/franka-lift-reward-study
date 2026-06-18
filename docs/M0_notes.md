# M0 (탐색) 실행 기록 — 2026-06-18

목적: 학습 성과가 아니라 **스택이 끝까지 한 바퀴 도는지** 검증. 커스텀 보상 미수정.

## 확정된 환경

| 항목 | 값 |
|---|---|
| OS | Ubuntu 22.04.5 LTS |
| GPU / 드라이버 | RTX 4090 (16GB), NVIDIA 580.159, `nvidia-smi` CUDA 13.0 |
| Isaac Sim | 5.0.0 (kit/바이너리, `/home/user/isaacsim`), kit python 3.11, torch 2.7.0+cu128 |
| Isaac Lab | repo 2.2.1 (패키지 0.45.9), canonical `/home/user/RL_isaac/IsaacLab` |
| RL 워크플로 | rsl_rl(PPO 기본) — `./isaaclab.sh -i rsl_rl`로 설치 |
| 가상환경 | 전용 conda 없음. `./isaaclab.sh -p` → `_isaac_sim/python.sh`(kit python) |

주의: 다른 복사본 `/home/user/IsaacLab`도 존재(건드리지 않음). 모든 명령 앞에 `TERM=xterm` 필요
(없으면 isaaclab.sh의 `tabs` 호출이 실패). `python -c "import isaaclab"`는 omni.physics 때문에
단독 실행 불가 → AppLauncher 띄우는 스크립트 안에서만 import.

## 실행한 명령 (재현용)

```bash
cd /home/user/RL_isaac/IsaacLab

# 0) 설치 (최초 1회) — isaaclab 패키지들 + rsl_rl editable
TERM=xterm ./isaaclab.sh -i rsl_rl                       # 로그: logs/m0_install.log (exit 0)

# 1) torch/CUDA 확인
TERM=xterm ./isaaclab.sh -p -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# -> 2.7.0+cu128 True NVIDIA GeForce RTX 4090 ...

# 2) 등록 태스크 목록 (136개)
TERM=xterm ./isaaclab.sh -p scripts/environments/list_envs.py   # 로그: logs/m0_list_envs.log

# 3) 짧은 PPO 학습 (Reach, 기본 보상)
TERM=xterm ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Reach-Franka-v0 --headless --num_envs 1024 --max_iterations 50 --seed 42
# 로그: logs/m0_reach_train.log (exit 0)

# 4) play + 영상
TERM=xterm ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Reach-Franka-Play-v0 --headless --video --video_length 200 \
  --num_envs 16 --load_run 2026-06-18_11-33-32
# 로그: logs/m0_reach_play.log (exit 0)
```

## 결과

- 학습 디렉터리: `logs/rsl_rl/franka_reach/2026-06-18_11-33-32/`
  - 체크포인트: `model_0.pt`, `model_49.pt`
  - tensorboard: `events.out.tfevents.*`
- 영상: `logs/rsl_rl/franka_reach/2026-06-18_11-33-32/videos/play/rl-video-step-0.mp4` (~608 KB) — play가 `model_49.pt` 로드 후 렌더.
- 보상 곡선(Mean reward, 50 iter): `-0.11 → (탐색 하락) → -2.42(≈iter17) → (회복) → -1.45`.
  - U자형: 초반 탐색으로 악화 후 후반 단조 개선. 50 iter는 수렴 전(Reach 통상 ~1500 iter).
- Reach 기본 보상 항(M2 실험 대상): `end_effector_position_tracking`,
  `end_effector_position_tracking_fine_grained`, `end_effector_orientation_tracking`,
  `action_rate`, `joint_vel` — 전부 음수 패널티형 composite.

## 비차단 경고

- play 중 `Warp CUDA error: Failed to get driver entry point 'cuDeviceGetUuid'` 등 출력.
  드라이버 CUDA 13 vs Warp가 기대하는 엔트리 불일치(cosmetic). torch CUDA·학습·렌더는 정상.

## 다음(M1) 메모

- grasping 본 태스크는 `Isaac-Lift-Cube-Franka-v0` 유력 → M1에서 확정 + 충분 학습(베이스라인 성공률/곡선) + SPEC 작성.
- 영상은 Claude가 못 보므로, 사용자가 위 mp4를 보고 정책 거동(팔이 목표로 reach하는지)을 확인해 전달.
  → **사용자 확인(2026-06-18): 완벽하진 않지만 reach 하려는 경향이 보임.** 50 iter(수렴 전)치고
  파이프라인이 의도대로 동작한다는 증거 → M0 검증 완료로 종료.
