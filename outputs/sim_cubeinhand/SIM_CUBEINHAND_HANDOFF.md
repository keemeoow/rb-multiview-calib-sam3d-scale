# Cube-in-Hand 페그인홀 → Isaac Sim 전달 패키지

2026-11-27 생성 (`cubeinhand/A6_export_sim.py`). 경로는 이 폴더 기준.

## 바로 열기

| 방법 | 내용 |
|---|---|
| Isaac Sim GUI | File → Open → `trials/set1/scene.usda` (또는 `set2`) |
| Isaac Lab | `sim_utils.UsdFileCfg(usd_path=".../trials/set1/scene.usda")` 로 spawn |
| 다른 엔진 | `objects/<obj>/<obj>.obj`·`.glb` + `trials/<set>/poses/<obj>.json` 의 `T_world_obj` |

- 검증: Isaac Sim 5.1 (GB10) 에서 두 장면 열림, 물리 2 s — hole 고정, peg 1.1 ~ 1.4 mm 내려앉아 정지 (테이블 높이는 추정값)
- USD 카메라 투영 vs `K_sim` 투영: 차이 < 0.0001 px

## 규약

| 항목 | 값 |
|---|---|
| world | 로봇 base (Zeus i611), Z-up, m |
| pose | `T_world_obj` 4×4 (행 우선, p_world = T · p_obj), quaternion wxyz |
| 카메라 | OpenCV 핀홀 `K_sim` (주점 = 영상 중앙, fx = fy). USD 카메라 = OpenCV 카메라 · diag(1, −1, −1, 1) |
| 영상 | `trials/<set>/camN/rgb.png`·`depth.png`(uint16 mm)·`mask_<obj>.png` — 왜곡 보정 + `K_sim` 으로 정렬 (USD 카메라 화면과 픽셀 일치) |
| 물리 | peg = 동적 rigid body, convexHull 충돌 / hole = 정적, 삼각형 메쉬 충돌 / 질량 미측정 (PhysX 기본 밀도) |

- Omniverse RTX 는 USD aperture offset 을 무시 → 촬영 K 의 주점 차이(16 ~ 33 px)를 영상 쪽에서 맞춤 (`K_capture` 도 `cameras.yaml` 에 있음)

## 구성

```
manifest.yaml
objects/<obj>/<obj>.glb, <obj>.obj, object.yaml     추정 실척 메쉬, 치수·실측·오차·주의
trials/set1|set2/scene.usda                          테이블 + 물체 2개 + 카메라 4대 + 물리
trials/set1|set2/scene_world.glb, world/            크기·포즈 적용 메쉬 (뷰어용)
trials/set1|set2/cameras.yaml                        K_sim, K_capture, T_world_cam (OpenCV / USD)
trials/set1|set2/poses/<obj>.json                    최종 포즈 + 후보 (다시점 실루엣, FoundationPose cam1~4) 와 IoU
trials/set1|set2/camN/                               rgb, depth, mask
```

## 물체 (추정 vs 캘리퍼, 축 기준)

| 세트 | 물체 | 추정 높이 / 단면 (mm) | 캘리퍼 높이 / 단면 (mm) | 오차 높이 / 단면 (mm) | 4시점 IoU |
|---|---|---|---|---|---|
| set1 | hole1 | 59.9 / 59.4 × 59.3 | 59.5 / 59.5 × 59.5, 구멍 30 × 30 | +0.39 / −0.08, −0.19, 구멍 31.8 × 31.0 (+1.8 / +1.0), 바닥 뚫림 | 0.984 |
| set1 | peg1 | 80.2 / 31.7 × 30.1 | 80 / 29 × 29 | +0.18 / +2.72, +1.12 | 0.970 |
| set2 | hole2 | 51.7 / 52.1 × 50.3 | 51.5 / 50 × 50, 구멍 Ø31 (바닥 막힘) | +0.21 / +2.13, +0.28, 구멍 Ø30.7 (−0.3), 바닥 뚫림 | 0.978 |
| set2 | peg2 | 46.0 / Ø 30.4 × 29.0 | 45 / Ø30 | +0.97 / +0.36, −1.01 | 0.969 |

- 12개 치수 평균 절대 오차 0.80 mm, 최대 2.72 mm, 과대 경향 (+0.59 mm). 캘리퍼 값은 비교용이며 메쉬에는 반영하지 않음

## 바로 보기 (크기·포즈 적용 메쉬)

| 파일 | 좌표 | 열기 |
|---|---|---|
| `trials/<set>/world/<obj>_world.ply`·`.obj`, `table_world.ply` | base 그대로 (Z-up, m) | MeshLab, CloudCompare, Open3D |
| `trials/<set>/scene_world.glb` | glTF 규약 Y-up 으로 회전 (x, z, −y) | Blender, 웹 glTF 뷰어, Windows 3D 뷰어 |
| `trials/<set>/scene.usda` | base (Z-up, m) + 카메라·물리 | Isaac Sim |

## 주의 (시뮬레이션 전에 확인)

- **hole1 구멍 바닥이 뚫려 있음 (관통)**: 구멍은 위를 향함 (고정캠 cam2 입력 SAM3D + SAM3D 자세로 재정합). cam4(비스듬한 위) 입력에서는 SAM3D 자세가 불안정해 구멍이 옆을 향했었음
- **hole2 구멍 바닥이 뚫려 있음** (실제는 막힘): 카메라가 구멍 바닥을 볼 수 없어 SAM3D 가 관통 구멍으로 추측 → 삽입 깊이가 실제와 다름 (peg 가 테이블까지 내려감)
- **peg 단면이 실측보다 큼**: peg1 31.7 × 30.1 (실측 29 × 29), peg2 30.4 × 29.0. 추정끼리의 틈: set1 +0.1 / +0.9 mm, set2 +0.3 mm (실측 기준 1.0 mm)
- SAM3D 메쉬는 속이 빈 껍데기 (벽 약 1 mm, 부피가 꽉 찬 상자의 약 10 %) → 질량·관성은 메쉬 부피로 계산하지 말 것
- 테이블 = 물체 바닥 z 평균 (set1 −43.6 mm, set2 −43.7 mm), 크기 0.8 × 0.8 m 임의
- 포즈 = 다시점 실루엣 정합 (4시점 IoU 최고). FoundationPose 결과는 `poses/<obj>.json` 의 `candidates` 에 있음 — 단일 시점이라 깊이 방향 오차가 큼 (카메라별 위치 차이 최대 13.7 ~ 16.2 mm, 최선 카메라는 실루엣과 1.0 ~ 1.9 mm)
- 정육면체·원기둥은 대칭이라 회전 값은 등가 자세 중 하나
- 메쉬 색 = 실제 촬영 사진 4장에서 정점별로 가져온 색 (안 보인 면은 그 물체의 대표색)
- hole1 은 cam2 입력 SAM3D 메쉬 + SAM3D 자세로 재정합 (FoundationPose 후보 없음 — 메쉬가 바뀌어 다시 돌려야 함)

## 다시 만들기

```bash
cd "/home/jysim/*jiwoo/rb-multiview-calib-sam3d-scale"
/home/jysim/miniconda3/envs/sam3d/bin/python cubeinhand/A6_export_sim.py              # 포즈 = 다시점 실루엣
/home/jysim/miniconda3/envs/sam3d/bin/python cubeinhand/A6_export_sim.py --pose_source fp_best
```
