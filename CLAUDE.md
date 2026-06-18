# Robot Arm Grasping with RL (Isaac Lab)

Isaac Lab에서 로봇팔 reaching/grasping을 강화학습(PPO 등)으로 학습하고, 보상 설계가
정책에 미치는 영향을 통제 실험으로 분석하는 프로젝트. 시뮬레이션 전용(실물 없음).

**현재 단계: M0 완료(2026-06-18) → M1 진입 예정.** 스택 파악 완료(아래 환경 섹션). Reach 태스크로
기본 보상 그대로 PPO 짧은 학습→체크포인트→play 영상까지 한 바퀴 검증함. 다음은 M1(태스크 확정+베이스라인).
전체 설계(SPEC.md)는 M1에서 작성한다. 지금은 이 파일만 사용.

## 프로젝트 정체성 (프레이밍)

- 이건 "Isaac Lab 표준 태스크를 돌려본 것"이 아니다. 무대(프레임워크/환경/PPO)는 기성품을
  쓰되, **본인의 기여는 보상 설계 + reward hacking 디버깅 + 보상별 통제 비교 실험**이다.
- PushT 프로젝트의 교훈 적용: 표준 벤치마크는 "변수를 통제하는 무대"로 쓰고,
  탐구 주제(여기선 "보상 설계가 정책 행동을 어떻게 바꾸는가")를 분명히 한다.
- **범위 한정: 전 과정이 시뮬 학습 환경 안에서 완결된다.** sim-to-real, 실물 배포,
  커스텀 씬에 정책 이식은 별도의 큰 난제(인터페이스 정합·도메인 갭)라 이번 프로젝트
  범위에서 제외하고 Future work로만 둔다. 첫 RL 프로젝트의 완주 가능성을 우선한다.

## 목표 스택 (M0에서 확정)

- 시뮬: **Isaac Sim (설치 확인됨)** + **Isaac Lab (설치 여부 미확인 — M0 1순위 확인)**
  - Isaac Sim = 시뮬레이터 엔진. Isaac Lab = 그 위의 RL 학습 프레임워크(태스크+보상+PPO).
  - Lab이 없으면 Sim 위에 Lab 설치가 M0 첫 작업. (Isaac Gym은 deprecated — 쓰지 않는다.)
- RL 알고리즘: PPO로 시작(Isaac Lab 표준, on-policy, 병렬환경에 적합). SAC 등은 비교용 후순위.
- GPU: RTX 4090. Isaac Lab은 수천 병렬환경을 GPU에서 굴림 — GPU 필수.
- 이 스택은 처음 다룸 → 버전·API·태스크 이름은 내 기억이 아니라 **현재 공식 문서 기준** 확인.

## 환경 (M0에서 확인 완료, 2026-06-18)

- OS: **Ubuntu 22.04.5 LTS**
- GPU/드라이버: **RTX 4090 (16GB)**, NVIDIA 드라이버 580.159, `nvidia-smi` CUDA 13.0. torch에서 CUDA 인식됨(`torch.cuda.is_available()=True`).
- Isaac Sim 버전 / 설치 방식: **5.0.0** (kit/바이너리 설치, 경로 `/home/user/isaacsim`. Omniverse Launcher 아님). 번들 python = `isaacsim/python.sh` (kit python **3.11**), torch **2.7.0+cu128** 내장.
- Isaac Lab 설치 여부 + 버전: **설치됨. repo 버전 2.2.1** (isaaclab 패키지 내부 버전 0.45.9). **Canonical 경로 = `/home/user/RL_isaac/IsaacLab`** (`_isaac_sim -> /home/user/isaacsim` 심링크). 주: `/home/user/IsaacLab`에 또 다른 복사본이 있으나 건드리지 않음. 최초엔 isaaclab이 kit python에 미설치 상태여서 `./isaaclab.sh -i rsl_rl`로 editable 설치 완료.
- Python / 가상환경: **전용 conda env 없음.** 모든 실행은 `./isaaclab.sh -p <script>`로 하며, 내부적으로 `_isaac_sim/python.sh`(kit python 3.11) 사용. ⚠️ `TERM`이 비어있으면 isaaclab.sh가 `tabs` 호출에서 죽으므로 **`TERM=xterm` 붙여 실행**. ⚠️ `isaaclab` 모듈은 단독 `python -c "import isaaclab"`로는 import 안 됨(omni.physics 필요) → 반드시 AppLauncher를 띄우는 스크립트 안에서 사용.
- 학습/플레이 CLI (rsl_rl, PPO 기본):
  - 학습: `./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task <id> --headless --num_envs N --max_iterations N --seed S`
  - 재생/영상: `./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task <id> --headless --video --video_length L --num_envs N --load_run <timestamp>`
  - 태스크 목록: `./isaaclab.sh -p scripts/environments/list_envs.py` (136개 등록 확인)
  - 로그/체크포인트: `logs/rsl_rl/<experiment>/<timestamp>/` 아래 `model_*.pt` + tensorboard `events.*`. 영상은 그 아래 `videos/play/*.mp4`.
- 표준 태스크 이름 (등록 확인):
  - Reaching: `Isaac-Reach-Franka-v0`(+`-Play-v0`, `-IK-Abs/Rel-v0`, `-OSC-v0`), `Isaac-Reach-UR10-v0`
  - Grasping/조작 (M1 후보): **`Isaac-Lift-Cube-Franka-v0`**(+`-Play-v0`), `Isaac-Stack-Cube-Franka-v0`, `Isaac-Open-Drawer-Franka-v0`, `Isaac-Franka-Cabinet-Direct-v0`
  - Reach 기본 보상 항(M2 실험 대상): `end_effector_position_tracking`, `end_effector_position_tracking_fine_grained`, `end_effector_orientation_tracking`, `action_rate`, `joint_vel` (전부 음수 패널티형 composite)
- 알려진 경고(비차단): play 시 `Warp CUDA error: cuDeviceGetUuid ...` 출력되나 학습·렌더 정상 동작(드라이버 CUDA 13 vs Warp 기대 엔트리 불일치, cosmetic).

## 작업 원칙

- **단계(M0~M5) 범위만 구현한다.** 다음 단계 내용을 미리 만들지 않는다.
- 설치·버전·API·태스크 이름은 추측하지 말고 공식 문서/소스를 확인한 뒤 적용한다.
  Isaac Lab은 버전마다 API가 바뀌므로 학습 데이터 기반 기억은 낡았을 수 있다.
- RL 학습은 길고 무겁다 → 백그라운드+로그 파일로 돌리고, 학습 곡선(보상/성공률)을 기록.
- **보상 설계는 핵심 산출물** → 보상 항(term)별로 무엇을 왜 넣었는지, 바꿨을 때 행동이
  어떻게 변했는지를 그때그때 기록한다. reward hacking 사례는 특히 자세히.
- 실험 결과(보상 구성, 학습 곡선, 성공률, 시드)는 재현 가능하게 기록한다.
- 커밋 메시지는 영어, conventional commits.
- **커밋에 Claude/Claude Code를 공동저자로 넣지 않는다.** `Co-Authored-By: Claude ...`
  트레일러나 "Generated with Claude Code" 류 문구를 커밋 메시지에 포함하지 말 것
  (공개 레포 기준, 저자는 사용자 단독).
- GUI/시각화가 필요한 평가(정책이 실제로 어떻게 움직이는지)는 Claude가 직접 못 보므로,
  내가 관찰 결과(영상/행동 묘사)를 전달한다. 헤드리스 검증 가능한 부분(학습 도는지,
  보상 곡선, 체크포인트)은 Claude가 확인.

## 마일스톤 (잠정 — M0 후 SPEC.md로 구체화)

- [x] M0: 탐색 완료(2026-06-18). Isaac Lab 2.2.1 설치 확인+`./isaaclab.sh -i rsl_rl`로 editable 설치,
      `Isaac-Reach-Franka-v0`를 기본 보상 그대로 PPO 50 iter(1024 envs, seed 42) 짧은 학습 →
      체크포인트(`model_49.pt`)+tensorboard 저장 → play로 mp4 렌더까지 한 바퀴 검증. **커스텀 보상 미수정.**
      학습 곡선: 초반 탐색으로 보상 하락(-0.1→-2.4) 후 후반 회복(-2.4→-1.45), 50 iter는 수렴 전(참고 ~1500 iter 필요).
      스택 세부는 환경 섹션 참조. (로그: `logs/m0_*.log`, 실행 기록은 `docs/M0_notes.md`.)
- [ ] M1: 태스크 확정 + 베이스라인. 어떤 grasping 태스크로 갈지 정하고, 기본 보상으로
      충분히 학습해 베이스라인 성공률/곡선 확보. SPEC 작성.
- [ ] M2: 보상 설계 실험. 보상 항을 바꿔가며(예: 거리/잡기/에너지/자세 항 추가·제거·가중치)
      행동이 어떻게 변하는지 통제 비교. reward hacking 관찰·해결.
- [ ] M3: 분석. 보상 구성별 성공률·행동 비교표, 학습 곡선. "보상 설계가 정책에 미치는 영향" 정리.
- [ ] M4: (선택) PPO vs SAC 알고리즘 비교, 또는 보상 구성 추가 실험. **시뮬 학습 환경
      안에서 완결 — 실물/커스텀 씬 배포(sim-to-real)는 이번 범위 밖.**
- [ ] M5: 마감. 데모 GIF(학습된 grasping), README(보상 실험 스토리 중심), 정리.
      Future work에 "학습 정책의 커스텀 씬/실물 배포(sim-to-real), domain randomization으로
      일반화 견고성 향상"을 적되 이번 범위 밖임을 명시.

## 자주 막히는 지점 (M0에서 확인되면 구체화)

- Isaac Sim ↔ Isaac Lab 버전 호환 (Lab이 특정 Sim 버전을 요구).
- 헤드리스 실행 (학습은 GUI 없이, 평가 영상은 별도 렌더).
- 병렬환경 수 vs VRAM (env 개수 너무 높으면 OOM).
- 보상 설계 실수 → reward hacking (의도와 다른 행동 학습). 이건 버그가 아니라 관찰 대상.
- 태스크 id / 설정 이름이 버전마다 다름 → 추측 말고 등록된 목록 확인.
