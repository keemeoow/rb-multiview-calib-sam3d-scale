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

메쉬 = 사진 경계 직접 정합 형상 (`A6_param_fit.py`): SAM3D 로 형상 종류(상자·원기둥·사각/원형 구멍)와 초기값만 정하고, 치수·자세는 4시점 영상 경계에, 구멍 깊이는 위 카메라(cam4) 사진에 맞춤. 속이 꽉 찬 닫힌 메쉬. 캘리퍼는 비교에만 사용.

| 세트 | 물체 | 추정 높이 / 단면 (mm) | 캘리퍼 높이 / 단면 (mm) | 오차 높이 / 단면 (mm) | 구멍 (추정 vs 캘리퍼) |
|---|---|---|---|---|---|
| set1 | hole1 | 59.1 / 58.7 × 58.4 | 59 / 59 × 59 | +0.07 / −0.30, −0.64 | 30.2 × 29.3, 깊이 19.3 vs 30 × 30, 깊이 20 |
| set1 | peg1 | 79.0 / 29.3 × 29.0 | 80 / 29 × 29 | −1.00 / +0.29, −0.03 | |
| set2 | hole2 | 50.1 / 50.7 × 49.8 | 49 / 52 × 50 | +1.05 / −1.33, −0.20 | Ø30.8, 깊이 44.3 vs Ø31, 깊이 45 |
| set2 | peg2 | 45.0 / Ø 29.5 | 45 / Ø30 | −0.01 / −0.49 | |

- 외곽 12치수 평균 절대 오차 0.49 mm, 최대 1.33 mm (hole2 가로). 캘리퍼는 2026-11-30 재측정
- 틈 (구멍 − peg, 구멍 깊이 중간 / peg 높이 중간): set1 +0.88 / +0.32 mm (peg 를 90° 돌리면 +0.01 / +1.20 → 거의 꼭 맞음), set2 +1.31 mm (설계 1.0 mm)
- 이전 SAM3D 메쉬 결과는 `data_cubeinhand/outputs_set*/obj*_prev_1130_1613*/` 에 보관 (외곽 평균 0.62 mm, 구멍 관통)

## 바로 보기 (크기·포즈 적용 메쉬)

| 파일 | 좌표 | 열기 |
|---|---|---|
| `trials/<set>/world/<obj>_world.ply`·`.obj`, `table_world.ply` | base 그대로 (Z-up, m) | MeshLab, CloudCompare, Open3D |
| `trials/<set>/scene_world.glb` | glTF 규약 Y-up 으로 회전 (x, z, −y) | Blender, 웹 glTF 뷰어, Windows 3D 뷰어 |
| `trials/<set>/scene.usda` | base (Z-up, m) + 카메라·물리 | Isaac Sim |

## 주의 (시뮬레이션 전에 확인)

- **두 구멍 모두 막힌 구멍**: 깊이는 위 카메라(cam4) 사진에서 추정 (hole1 19.3 mm, hole2 44.3 mm; 실측 20, 45). 고정캠은 구멍 바닥을 못 봄
- **set1 은 거의 꼭 맞음**: 틈 +0.88 / +0.32 mm, peg 를 90° 돌려 넣으면 한쪽 틈 +0.01 mm → 시뮬레이션에서 걸릴 수 있음
- 메쉬는 속이 꽉 찬 닫힌 메쉬 → 부피로 질량 계산 가능 (`mass_kg` 는 비어 있음, 재질 밀도 필요)
- 형상은 곧은 벽·각진 모서리 가정 (모서리 둥글림 없음). 외곽 치수 불확실성 약 ±0.6 mm (가중치 바꿔 다시 맞춘 범위, hole2 가 가장 큼)
- 테이블 = 물체 바닥 z 평균 (set1 −42.8 mm, set2 −43.0 mm), 크기 0.8 × 0.8 m 임의
- 포즈 = 다시점 영상 경계 정합. FoundationPose 후보 없음 (이전 결과: 단일 시점이라 카메라별 위치 차이 13.7 ~ 16.2 mm)
- 정육면체·원기둥은 대칭이라 회전 값은 등가 자세 중 하나
- 메쉬 색 = 실제 촬영 사진 4장에서 정점별로 가져온 색 (안 보인 면은 그 물체의 대표색)

## 다시 만들기

```bash
cd "/home/jysim/*jiwoo/rb-multiview-calib-sam3d-scale"
source sam3d_env_gb10.sh
for so in set1:peg1 set1:hole1 set2:peg2 set2:hole2; do
  python cubeinhand/A6_param_fit.py --set ${so%%:*} --obj ${so##*:}            # 사진 경계 정합 → data_cubeinhand/param_fit/
  python cubeinhand/A6_param_fit.py --set ${so%%:*} --obj ${so##*:} --apply    # outputs_<set>/ 에 설치
done
python cubeinhand/A6_export_sim.py                                              # → outputs/sim_cubeinhand/
```
