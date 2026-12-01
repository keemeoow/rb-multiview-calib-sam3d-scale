# 주황 머그 · 칫솔 SAM3D 메쉬 (2026-05-24, 예전 촬영)

| 파일 | 물체 | 원본 | 크기 (OBB, mm) | 정점 / 면 |
|---|---|---|---|---|
| `mug_set4_obj1_scaled_obb.glb` | 주황 머그 | `~/Downloads/scaled_sam3d_glb/scaled_sam3d_glb/set4_obj1_scaled_obb.glb` | 102.4 × 113.1 × 130.8 | 582,686 / 1,165,648 |
| `toothbrush_set4_obj2_scaled_obb.glb` | 칫솔 | `~/Downloads/scaled_sam3d_glb/scaled_sam3d_glb/set4_obj2_scaled_obb.glb` | 14.7 × 27.4 × 182.8 | 38,268 / 76,524 |

- 촬영: `data(1)/capture_obj_set4` (고정캠 3대 cam0~2, 머그 + 치약 + 칫솔). obj3 = 치약 (복사 안 함)
- 메쉬 = SAM3D 단일 시점 출력 (정점 색) → OBB 기준 배율 적용. 파일 크기로 보아 머그는 cam2, 칫솔은 cam2 입력 메쉬 (`~/Downloads/output_native_glb/set4_obj{1,2}_cam2.glb` 보다 48 / 44 B 큼, 추정)
- 같은 폴더의 다른 세트(set1~3)는 다른 물체. 시점별 원본(배율 전) `output_native_glb/set4_obj{1,2}_cam{0,1,2}.glb` 은 복사 안 함
- 저장소의 `data(1)/outputs_set4/obj{1,2}/*.glb` 와 내용 다름 (md5 불일치)
- 좌표계·배율 근거(OBB 기준 치수)는 원 작성 코드 미확인 → 실측 크기로 쓰기 전 확인 필요
- 머그 면 116만 개 → 실루엣 정합 전에 ~30K 로 줄일 것
