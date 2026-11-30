#!/usr/bin/env python3
"""
A6_refit_rot_prior.py — SAM3D 자세(회전)로 실루엣 정합의 방향 모호성을 푼 재정합

문제: 정육면체·원기둥처럼 대칭인 외곽은 90°(또는 임의) 회전해도 실루엣이 같아서, depth-ICP 초기화가 고른
      방향이 임의로 정해진다 (hole1: 구멍이 옆을 향함).
해결: 메쉬 OBB 축 대칭 후보 24개 중 실루엣 손실이 최선 + tol 이내인 후보들 가운데,
      SAM3D 가 입력 카메라 기준으로 예측한 자세(A6_sam3d_pose_probe.py 의 R_cv_glb)를 base 로 옮긴 회전에
      가장 가까운 후보를 고른 뒤, 등방 → 비등방 정합을 그대로 진행한다. 캘리퍼 값은 쓰지 않는다.

출력 (기존 결과는 <obj>_prev_<시각>/ 로 이동)
  <obj>_sam3d.glb, <obj>_sam3d_scaled.glb, <obj>_size.json(+ rotation_prior), <obj>_size_overlay.jpg

실행 (sam3d 환경)
  python cubeinhand/A6_refit_rot_prior.py --set set1 --obj hole1 --probe data_cubeinhand/pose_probe/hole1_cam2 --input_cam cam2
  (2026-11-27: cam4(비스듬한 위) 입력은 SAM3D 자세가 불안정 → 고정캠 입력 사용. 규약은 세워진 물체로 검증: 고정캠 입력 hole1 구멍 축 |z| 0.98~1.00)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.optimize import minimize

THIS = Path(__file__).resolve().parent
REPO = THIS.parent
sys.path.insert(0, str(REPO))

import Obj_Step3_sam3d_scale as S3  # noqa: E402
from _silhouette_fit import (SurfaceQuery, _axis_rotations, _icp_fixed_scale, _pack, _sil_loss,  # noqa: E402
                             _unpack, fit_mesh_aniso, obb_frame, per_view_iou)


def rot_deg(A, B):
    return float(np.degrees(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--obj", required=True, help="예: hole1 (마스크 폴더 이름)")
    ap.add_argument("--probe", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=REPO / "data_cubeinhand")
    ap.add_argument("--input_cam", default="cam4", help="SAM3D 입력 카메라")
    ap.add_argument("--convention", default="A_p3d_wxyz_R",
                    help="SAM3D 자세 규약. A_p3d_wxyz_R (기본, 이론: glb=local·A, PyTorch3D 카메라, wxyz, Transform3d) | probe (probe json 의 R_cv_glb)")
    ap.add_argument("--tol", type=float, default=0.02, help="실루엣 손실(1-IoU) 허용 폭")
    ap.add_argument("--max_fev", type=int, default=4000)
    ap.add_argument("--decimate", type=int, default=30000)
    args = ap.parse_args()

    tag = f"obj{args.obj}"
    cap = args.data / f"capture_obj_{args.set}"
    od = args.data / f"outputs_{args.set}" / tag
    probe = json.load(open(args.probe / f"{tag}_sam3d_pose.json"))

    cams = S3.load_cameras_from_folder(cap)
    raw = {cid: cv2.imread(str(args.data / f"masks_{args.set}" / args.obj / f"{cid}_mask.png"), 0) > 127
           for cid in cams if (args.data / f"masks_{args.set}" / args.obj / f"{cid}_mask.png").is_file()}
    views, cam_meta = S3.views_from_cameras(cams, raw)
    cloud = np.asarray(trimesh.load(od / f"{tag}_cloud_clean.ply").vertices, float)

    mesh = S3.decimate_mesh(S3.load_mesh_any(Path(probe["glb"])), args.decimate, obj_tag=tag)
    V, F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    R_wc = np.loadtxt(cap / f"{args.input_cam}_T_cam_to_world.txt")[:3, :3]
    if args.convention == "probe":
        R_cv_glb = np.asarray(probe["R_cv_glb"])
    else:
        from scipy.spatial.transform import Rotation
        q = probe["rotation"]
        Rq = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()          # wxyz
        A = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)                 # to_glb z-up → y-up
        R_cv_glb = np.diag([-1.0, -1.0, 1.0]) @ Rq.T @ A                        # glb → PyTorch3D 카메라 → OpenCV
    R_prior = R_wc @ R_cv_glb

    # 등방 초기화 (fit_cad_to_views 와 같은 방식) + 대칭 후보
    pq = SurfaceQuery(mesh)
    c_m, R_m, e_m = obb_frame(V)
    c_c, _, e_c = obb_frame(cloud)
    s_obb = float(np.mean(e_c / e_m))
    best = None
    for f in (0.8, 0.9, 1.0, 1.1):
        _, R, t = _icp_fixed_scale(V, pq, cloud, s_obb * f)
        L = _sil_loss(V, F, s_obb * f, R, t, views)
        if best is None or L < best[0]:
            best = (L, s_obb * f, R, t)
    _, s0, R_icp, _ = best
    cands = []
    for G in _axis_rotations():
        R = R_icp @ (R_m @ G @ R_m.T)                      # 메쉬를 자기 OBB 축 기준으로 돌린 후보
        t = c_c - s0 * R @ c_m
        L = _sil_loss(V, F, s0, R, t, views)
        cands.append({"L": float(L), "R": R, "t": t, "ang_prior": rot_deg(R, R_prior)})
    Lmin = min(c["L"] for c in cands)
    ok = [c for c in cands if c["L"] <= Lmin + args.tol]
    pick = min(ok, key=lambda c: c["ang_prior"])
    print(f"[{tag}] 후보 24개, 실루엣 손실 최선 {Lmin:.4f}, 허용 {len(ok)}개, "
          f"선택 손실 {pick['L']:.4f} / SAM3D 자세와 {pick['ang_prior']:.1f}°")

    # 등방 정밀화 → 비등방
    res = minimize(lambda x: _sil_loss(V, F, *_unpack(x), views), _pack(s0, pick["R"], pick["t"]), method="Powell",
                   options={"maxiter": 100000, "maxfev": args.max_fev, "xtol": 1e-5, "ftol": 1e-7})
    s, R, t = _unpack(res.x)
    iso = {"scale": float(s), "R_cad_to_world": R, "t_cad_to_world": t}
    fit = fit_mesh_aniso(mesh, cloud, views, max_fev=args.max_fev, warm=iso)
    print(f"[{tag}] 비등방 scale_vec {np.round(fit['scale_vec'], 4).tolist()}  mean IoU {fit['mean_iou']:.3f} "
          f"per-view {np.round(fit['per_view_iou'], 3).tolist()}  SAM3D 자세와 {rot_deg(fit['R_cad_to_world'], R_prior):.1f}°")

    # 기존 결과 보관 후 저장
    prev = od / f"{tag}_prev_{time.strftime('%m%d_%H%M%S')}"
    prev.mkdir()
    for p in list(od.iterdir()):
        if p.name.startswith(f"{tag}_prev") or p.name.endswith("_cloud_clean.ply"):
            continue
        if p.is_dir() and p.name.startswith("fp_pose_"):
            # docker(root) 소유라 다른 폴더로 못 옮김 → 같은 폴더 안에서 이름만 바꿔 무효 표시 (메쉬 축이 바뀌어 더는 안 맞음)
            p.rename(od / f"{tag}_prev_stale_{p.name}")
            continue
        shutil.move(str(p), prev / p.name)
    shutil.copy(probe["glb"], od / f"{tag}_sam3d.glb")
    render = trimesh.Trimesh(vertices=np.asarray(fit["V_scaled_meshframe"]), faces=F, process=False)
    scaled = od / f"{tag}_sam3d_scaled.glb"
    Vs = S3.export_scaled_mesh(render, 1.0, scaled)
    # export_scaled_mesh 는 bbox 중심을 원점으로 옮김 → 포즈 t 보정
    shift = (np.asarray(fit["V_scaled_meshframe"]) - Vs)[0]
    T = np.eye(4)
    T[:3, :3] = fit["R_cad_to_world"]
    T[:3, 3] = fit["t_cad_to_world"] + fit["R_cad_to_world"] @ shift
    ext = np.sort(fit["extents_m"])[::-1] * 1000
    S3.save_size_overlay(cam_meta, views, render, {**fit, "scale": 1.0}, tag, od / f"{tag}_size_overlay.jpg")
    info = {
        "obj": tag, "mesh_source": "sam3d", "mesh": str(od / f"{tag}_sam3d.glb"),
        "method": "sam3d_anisotropic_silhouette + sam3d_rotation_prior", "anisotropic": True,
        "shape_ok_by_iou": bool(fit["mean_iou"] >= 0.85), "min_iou_threshold": 0.85, "w_depth": 0.0,
        "scale_mesh_to_world": fit["scale"], "scale_vec": fit["scale_vec"], "T_world_mesh_4x4": T.tolist(),
        "extents_m": np.asarray(fit["extents_m"]).tolist(), "extents_mm_sorted_desc": [float(x) for x in ext],
        "per_view_iou": fit["per_view_iou"], "mean_iou": float(fit["mean_iou"]), "scaled_glb": str(scaled),
        "rotation_prior": {"source": str(args.probe / f"{tag}_sam3d_pose.json"), "input_cam": args.input_cam,
                           "convention": args.convention, "n_candidates_within_tol": len(ok),
                           "picked_loss": pick["L"], "best_loss": Lmin,
                           "angle_to_prior_deg_final": rot_deg(fit["R_cad_to_world"], R_prior)},
        "previous_result_dir": str(prev),
    }
    json.dump(info, open(od / f"{tag}_size.json", "w"), indent=2)
    print(f"[{tag}] {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm  → {od}")


if __name__ == "__main__":
    main()
