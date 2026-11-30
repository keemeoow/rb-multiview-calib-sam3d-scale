# Cube-in-Hand 캘리브 → 물체 크기·포즈 (robot base 기준)

2026-11-27 기준. 성공한 절차와 최종 결과만 기록.

## 결과 요약

- 사용 캘리브 회차: **`1127_16:59_cube_1920x1080`** (A6KSFFP)
  - 원본: `/home/jysim/*jiwoo/Cube_in_hand Calibration/results/zeus_i611/1127_16:59_cube_1920x1080/calibration.json` (sha256 `4fe06c1d8c57…`)
  - 변환본: `data_cubeinhand/calib/1127_16:59_cube_1920x1080/`
- 고정캠 3대 → base 변환, 렌즈 K·D, 그리퍼캠 장착값 확보
- 크기 추정 완료: 4개 물체 모두 평균 IoU 0.97 ~ 0.98, 캘리퍼 대비 외곽 치수 평균 절대 오차 0.80 mm (최대 2.72 mm)
- FoundationPose (4물체 × 4카메라) + Isaac Sim 패키지 `outputs/sim_cubeinhand/` (Isaac Sim 5.1 에서 열기·물리 확인)
- 물체 촬영 완료: set1 (peg1, hole1), set2 (peg2, hole2) — 고정캠 3대 + 그리퍼캠(파킹 탑뷰) 4시점, `data_cubeinhand/capture_obj_set{1,2}/`
- 바닥 보드는 물체 촬영 전에 제거함 → 이후 촬영은 검사 없이 촬영만

## 구성

| 위치 | 역할 |
|---|---|
| `/home/jysim/*jiwoo/Cube_in_hand Calibration/` | 캘리브 촬영·계산 (`cih.py`), 촬영 데이터 `data/`, 결과 `results/` |
| `cubeinhand/` (이 폴더) | 조준 검사, 캘리브 1회차 실행, 결과 가져오기, 물체 촬영 |
| `data_cubeinhand/` | `calib/` 변환본, `aim/` 조준 기준, `capture_obj_*` · `masks_*` · `outputs_*` |
| 기존 `Obj_Step2/3/5` | SAM2 마스크, SAM3D 크기, FoundationPose 포즈 (수정 없이 사용) |

| 파일 | 역할 |
|---|---|
| `A6_cih_round.py` | 캘리브 1회차: 모든 카메라 검사 → `cih.py` new·check·capture·calibrate → 가져오기 → 조준 기준 갱신 |
| `A6_aim_fixed_cameras.py` | 조준 기준 계산(`fit`), 실시간 조준(`live`), 통과 검사(`gate`), 예측 검증(`check`) |
| `A6_Step0_import_calibration.py` | `calibration.json` → `a6_cameras.json`, `T_R_Ci_all.json`, `device_map.json` |
| `A6_Step1_capture_object.py` | 물체 촬영: 고정캠 3대 + 그리퍼캠 (로봇 이동 없음, 관절값 읽기만) → 왜곡 보정 rgb·depth, K, `T_cam_to_world` = base |
| `_gripper_pose.py` | 그리퍼캠 base 자세 = 보정 FK(관절값) × `T_flange_cam` |
| `A6_verify_board.py` | 바닥 보드 재투영으로 변환·왜곡 보정·카메라 이동 확인 (보드 있을 때만) |
| `A6_export_sim.py` | Isaac Sim 패키지: USD 장면 (물체·카메라·물리), 메쉬, 포즈, 주점 정렬 영상 |
| `measured_sizes.yaml` | 캘리퍼 실측 |
| `SIM_CUBEINHAND_HANDOFF.md` | Isaac Sim 전달 안내서 (내보낼 때 복사) |
| `_a6_common.py` | 공통 함수 |

## 카메라

| idx | 이름 | 시리얼 | 모델 | 위치 (base, m) |
|---|---|---|---|---|
| cam1 | fixed1 | 319522062138 | D415 | (-1.216, 0.500, 0.412) |
| cam2 | fixed2 | 912322060991 | D415 | (-0.180, 1.046, 0.338) |
| cam3 | fixed3 | 039422061216 | D415 | (-0.505, -0.389, 0.380) |
| cam4 | gripper | 752112070297 | D435 | 플랜지 장착. 물체 촬영 때 파킹 자세(탑뷰) → 위치는 촬영 순간 관절값으로 계산 |

- 카메라 간 거리: cam1–cam2 1173.8 mm, cam1–cam3 1138.6 mm, cam2–cam3 1472.2 mm
- 해상도: color 1920×1080, depth 1280×720 (color 에 정렬), 렌즈 왜곡 k1 = +0.13 ~ +0.17 → 촬영 직후 보정

## 절차

환경: `PY=~/miniconda3/bin/python` (pyrealsense2 포함). 카메라는 한 번에 한 프로그램만 사용.

### 1. 고정캠 조준 (로봇 이동 없음) — 캘리브 다시 할 때만

- 바닥 보드 필요 (지금은 제거됨). 보드를 다른 위치에 깔면 큐브를 든 S1 촬영본으로 `fit` 부터 다시

```bash
cd "/home/jysim/*jiwoo/rb-multiview-calib-sam3d-scale"
PY=~/miniconda3/bin/python
REF=data_cubeinhand/aim/1127_16:59_cube_1920x1080/aim_reference.json
$PY cubeinhand/A6_aim_fixed_cameras.py live --ref $REF --show      # f = 전체화면
```

- 화면: 계획된 큐브 위치 (S1 `+`, S2 `□`) — 초록 = 보임, 노랑 = 면이 비스듬함, 빨강 화살표 = 화면 밖
- 통과 기준 (모든 카메라 전부)
  - fixed1·2·3: S1 16/16, S2 15/15, 바닥 보드 코너 ≥ 6
  - gripper (계획 자세 + 장착값 계산): 보드 16/16, 큐브 29/30 (S3-000은 계획상 원래 안 보임)

### 2. 캘리브 1회차 — 캘리브 다시 할 때만

```bash
$PY cubeinhand/A6_cih_round.py --dry_run   # 검사 + 경로 확인만
$PY cubeinhand/A6_cih_round.py             # 검사 → 촬영 → 계산 → 가져오기 → 조준 기준 갱신
```

- 검사 미달이면 로봇이 움직이기 전에 중단 (종료코드 2)
- 끝나면 `CAL=data_cubeinhand/calib/<회차>`

### 3. 물체 촬영 — 페그인홀 2세트

| 세트 | 물체 (한 번에 촬영) |
|---|---|
| set1 | peg1, hole1 |
| set2 | peg2, hole2 |

```bash
CAL=data_cubeinhand/calib/1127_16:59_cube_1920x1080
SET=set1   # set2
$PY cubeinhand/A6_Step1_capture_object.py --calib_dir $CAL \
  --out_dir data_cubeinhand/capture_obj_$SET --show
```

- 기본 = 4대: 고정캠 3대 + 그리퍼캠(cam4)
  - 로봇은 절대 움직이지 않음. 관절값만 읽어 cam4 위치 계산 (보정 FK × `T_flange_cam`)
  - 로봇은 S2 파킹 자세(탑뷰)에 둔 상태로 촬영. 파킹이 아니면 경고만 하고 그 자세로 계산
  - 저장 전후 관절값 변화 > 0.05°면 cam4 무효 (`raw/INVALID_*`)
  - 고정캠만: `--no_gripper`
- 검사 생략 (보드 없음). 보드를 다시 깔았을 때만 `--board_check`
- 물체 위치: 캘리브 큐브 첫 배치 자리 (base x ≈ -0.29 m, y ≈ 0.40 m) 근처, 4대 모두에서 서로 가리지 않게
- 미리보기 창: 화면(1920×1080)에 맞춰 자동 크기, `f` = 전체화면 / SPACE: 저장 후 종료 / q: 취소
- 세트마다 명령을 따로 실행 (물체 바꾼 뒤 다음 세트)

### 4. 마스크 · 크기 · 포즈 (기존 스크립트)

```bash
# 마스크 (sam2gb10, 최초 1회: pip install opencv-python)
OBJS=peg1,hole1   # set2: peg2,hole2
PYTHONWARNINGS=ignore /home/jysim/miniconda3/envs/sam2gb10/bin/python Obj_Step2_mask_sam2.py \
  --capture_dir data_cubeinhand/capture_obj_$SET --masks_dir data_cubeinhand/masks_$SET \
  --sam_checkpoint /home/jysim/third_party/sam2/checkpoints/sam2.1_hiera_large.pt \
  --sam_config configs/sam2.1/sam2.1_hiera_l.yaml --objects $OBJS --device cuda

# 크기 (sam3d)
source sam3d_env_gb10.sh
~/.claude/tools/memguard.sh -m 20 -- python Obj_Step3_sam3d_scale.py \
  --data_dir data_cubeinhand/capture_obj_$SET --mask_dir data_cubeinhand/masks_$SET \
  --out_dir data_cubeinhand/outputs_$SET \
  --depth_scale 0.001 --mask_erode_px 3 --keep_largest_cc \
  --run_sam3d --sam3d_root /home/jysim/third_party/sam-3d-objects \
  --sam3d_config checkpoints/hf-download/checkpoints/pipeline.yaml \
  --sam3d_cam cam4 --spconv_algo native \
  --estimate_size --size_save_overlay
# 두 세트 순차 실행 스크립트: data_cubeinhand/logs/run_size_sets.sh (setsid nohup, 끝난 세트 건너뜀)

# 포즈 (FoundationPose docker) — 물체마다, --cam·--mask·--t_r_c0 같은 카메라
OBJ=peg1; CAM=cam1
R="/home/jysim/*jiwoo/rb-multiview-calib-sam3d-scale"
docker run --rm --gpus all --env NVIDIA_DISABLE_REQUIRE=1 --ipc=host \
  -v /home:/home -v /home/jysim/Desktop/FoundationPose:/workspace/FoundationPose \
  foundationpose-arm64-ready:latest bash -lc "python3 '$R/Obj_Step5_foundationpose_register.py' \
    --fp_root /workspace/FoundationPose \
    --scene_dir '$R/data_cubeinhand/capture_obj_$SET' --cam $CAM \
    --mesh '$R/data_cubeinhand/outputs_$SET/$OBJ/${OBJ}_sam3d_scaled.glb' \
    --mask '$R/data_cubeinhand/masks_$SET/$OBJ/${CAM}_mask.png' \
    --t_r_c0 '$R/data_cubeinhand/capture_obj_$SET/${CAM}_T_R_cam.json' \
    --out_dir '$R/data_cubeinhand/outputs_$SET/$OBJ/fp_pose' --iter 5"
```

- SAM3D 는 repo 밖 `/home/jysim/third_party/sam-3d-objects` (기본값 `third_party/sam-3d-objects` 는 없음)
- SAM3D 입력 = cam4 (탑뷰, 마스크가 가장 큼). 크기 맞추기는 4대 실루엣 모두 사용
- 크기 결과: `outputs_$SET/<obj>/<obj>_size.json` — mean IoU < 0.85 이면 `--sam3d_cam` 을 바꿔 다시
- 포즈 결과: `fp_pose/T_R_obj.json` = base 기준


### 5. FoundationPose (물체 4 × 카메라 4, docker 1개)

```bash
setsid nohup bash data_cubeinhand/logs/run_fp.sh > data_cubeinhand/logs/fp.log 2>&1 &   # 끝난 조합 건너뜀
```

- 결과: `outputs_<set>/obj<obj>/fp_pose_cam{1..4}/T_R_obj.json` (base 기준). 16회 약 3.5 분

### 6. Isaac Sim 패키지

```bash
/home/jysim/miniconda3/envs/sam3d/bin/python cubeinhand/A6_export_sim.py     # → outputs/sim_cubeinhand/
```

- 최종 포즈 = 다시점 실루엣 (기본), `--pose_source fp_best` 로 FoundationPose 선택 가능
- 사용법·주의: `outputs/sim_cubeinhand/SIM_CUBEINHAND_HANDOFF.md`
- Isaac Sim 확인 (env_isaaclab): `OMNI_KIT_ACCEPT_EULA=YES LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1` 필요

## 2026-11-27 결과

### 캘리브 `1127_16:59_cube_1920x1080`

| 항목 | 값 |
|---|---|
| 큐브 재투영 RMSE (전체 / held-out) | 3.85 px / 3.25 px |
| 관절 held-out 오차 | 2.05 mm / 0.32° |
| 카메라 간 일관성 | 0.757 px |
| 보드 재투영 RMSE (학습 / held-out) | 0.35 px / 0.37 px |
| S1 유효 PnP | fixed1 16/16, fixed2 16/16, fixed3 16/16 |
| 그리퍼 큐브 관측 | S2 15/15, S3 14/15 (S3-000, 조준 도구 예측과 일치) |

### 검증

| 검사 | 결과 |
|---|---|
| 촬영 전 조준 검사 (`gate`) | 모든 카메라 통과 |
| 바닥 보드 재투영 (이번 회차 사진, 원본 + K·D) | median 0.21 ~ 0.30 px |
| 바닥 보드 재투영 (왜곡 보정 + 핀홀 K, 물체 파이프라인 입력 형식) | median 0.29 ~ 0.42 px |
| 캘리브 후 실시간 시험 촬영 (`A6_Step1`) | 보드 median 0.23 ~ 0.28 px, depth 유효 87 ~ 91 % |
| 그리퍼캠 위치 (이번 회차 파킹 사진 15장, 보정 FK) | 보드 재투영 median 0.16 px (보정 없는 FK: 4.89 px) |
| 4대 실시간 시험 촬영 (파킹 자세, 로봇 이동 없음) | cam1~3 보드 median 0.22 ~ 0.25 px, cam4 0.53 px, 촬영 중 관절 변화 0.0000° |
| 조준 도구 예측 vs 실제 검출 (1123 데이터) | 고정캠 48/48, 그리퍼 큐브 25/30, T_base_board 차이 3.1 mm / 0.3° |
| depth 재격자화 자체 시험 (평면) | 잔차 median 0.24 mm |

### 물체 촬영

| 세트 | 물체 | 시점 | 촬영 시각 | 로봇 관절 변화 |
|---|---|---|---|---|
| set1 | peg1, hole1 | cam1~4 | 17:37:11 | 0.0000° |
| set2 | peg2, hole2 | cam1~4 | 17:38:29 | 0.0000° |

- 보드 제거 후라 보드 검사 없음
- 참고 (1회 확인): 캘리브 직후 시험 촬영 대비 고정캠 배경 특징점 이동 median 0.9 ~ 1.2 px (변화 없는 두 시험 촬영끼리는 0.1 px, set1↔set2 는 0.2 px) → 보드 제거·매트 설치 때 약간 흔들린 것으로 추정, 경고 기준(3 px) 이내

### 크기 추정 (SAM3D + 4시점 실루엣, 비등방 스케일)

| 세트 | 물체 | 추정 치수 (mm, 큰 순) | 높이 (base z, mm) | 평균 IoU | IoU cam1 / cam2 / cam3 / cam4 | 바닥 z (mm) | 중심 x, y (base, m) |
|---|---|---|---|---|---|---|---|
| set1 | hole1 | 60.6 × 59.9 × 59.5 | 60.6 | 0.984 | 0.986 / 0.988 / 0.981 / 0.980 | -44.5 | -0.357, 0.470 |
| set1 | peg1 | 80.2 × 31.7 × 30.1 | 80.6 | 0.973 | 0.978 / 0.983 / 0.975 / 0.955 | -42.7 | -0.490, 0.287 |
| set2 | hole2 | 52.1 × 51.8 × 50.3 | 52.1 | 0.981 | 0.980 / 0.985 / 0.984 / 0.976 | -44.5 | -0.410, 0.419 |
| set2 | peg2 | 46.0 × 30.4 × 29.0 | 46.0 | 0.973 | 0.971 / 0.974 / 0.976 / 0.970 | -42.9 | -0.355, 0.274 |

- 결과 파일: `data_cubeinhand/outputs_set{1,2}/obj<이름>/` — `*_sam3d_scaled.glb` (실척 m, 원점 중심), `*_size.json`, `*_size_overlay.jpg`
- 바닥 z 4개가 -42.7 ~ -44.5 mm 로 서로 1.8 mm 안 (같은 테이블 위) → base 기준 위치·높이 일관
- 실측 치수(GT) 대비 오차는 아직 없음
- 실행 시간: 세트당 약 13분, 최대 시스템 메모리 60 GB

### 캘리퍼 대비 (축 기준: 최소부피 OBB 중 세운 축 = 높이, 나머지 = 바닥 단면)

| 물체 | 추정 높이 / 단면 (mm) | 캘리퍼 높이 / 단면 (mm) | 오차 높이 / 단면 (mm) | 평균 절대 (mm) |
|---|---|---|---|---|
| hole1 | 59.9 / 59.4 × 59.3 | 59.5 / 59.5 × 59.5 | +0.39 / −0.08, −0.19 | 0.22 |
| peg1 | 80.2 / 31.7 × 30.1 | 80 / 29 × 29 | +0.18 / +2.72, +1.12 | 1.34 |
| hole2 | 51.7 / 52.1 × 50.3 | 51.5 / 50 × 50 | +0.21 / +2.13, +0.28 | 0.87 |
| peg2 | 46.0 / Ø 30.4 × 29.0 | 45 / Ø30 | +0.97 / +0.36, −1.01 | 0.78 |
| 전체 12개 | | | 평균 부호 +0.59 (과대 경향), 최대 +2.72 | **0.80** |

- 세운 축 기울기 0.3 ~ 1.0° (테이블 위에 똑바로 놓인 상태와 일치)
- hole2 캘리퍼 값 수정 (51.5 × 49.5 × 49 → 51.5 × 50 × 50, 사용자 2026-11-27), 51.5 를 높이로 봄
- 캘리퍼 값은 비교용. 메쉬·포즈에는 절대 반영하지 않음
- 내부 구멍: hole2 Ø30.7 (캘리퍼 Ø31, −0.3 mm) 이지만 **바닥까지 뚫림** (실제는 막힘, 카메라에 구멍 바닥이 안 보여 SAM3D 가 추측) / hole1 은 cam4 입력에서 구멍이 옆을 향했음 → 고정캠(cam2) 입력 SAM3D + SAM3D 자세(규약 A·PyTorch3D·wxyz·R, 세워진 물체로 검증)로 재정합해 위를 향함, 구멍 31.8 × 31.0, 바닥 관통
- SAM3D 입력 시점: cam4(그리퍼 비스듬한 위)는 SAM3D 자세가 불안정 (peg1·peg2 세로축 |z| 0.33·0.51). 고정캠 입력은 hole1 구멍 축 |z| 0.98~1.00
- SAM3D 메쉬는 속이 빈 얇은 껍데기 (hole2 부피 25 cm³ vs 꽉 찬 상자 261 cm³)

### FoundationPose (단일 시점) vs 다시점 실루엣 포즈

| 물체 | FP 카메라별 위치 차이 최대 (mm) | 최선 FP (4시점 IoU) | 최선 FP ↔ 실루엣 (mm) | 실루엣 4시점 IoU |
|---|---|---|---|---|
| hole1 | 14.7 | cam2 (0.957) | 1.6 | 0.981 |
| peg1 | 16.2 | cam3 (0.946) | 1.0 | 0.970 |
| hole2 | 13.7 | cam2 (0.949) | 1.0 | 0.978 |
| peg2 | 15.0 | cam2 (0.874) | 1.9 | 0.969 |

- FP 는 자기 카메라에선 맞지만 깊이 방향으로 밀림. cam4 (D435) 결과가 약 20 mm 위로 뜸 → 최종 포즈는 다시점 실루엣

### Isaac Sim 5.1 확인

| 항목 | 결과 |
|---|---|
| `scene.usda` 열기 (set1, set2) | 성공, Z-up, 1 m/unit, 물체 2 + 카메라 4 |
| 물리 2 s | hole 0 mm, peg1 1.8 mm (z −1.4), peg2 1.2 mm (z −1.1) 이동 후 정지 |
| USD 카메라 투영 vs `K_sim` | < 0.0001 px |
| 주점 정렬 영상 기준 실루엣 IoU | 0.94 ~ 0.99 |
