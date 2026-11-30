#!/usr/bin/env python3
"""
A6_sam3d_pose_probe.py — SAM3D 를 다시 돌려 자세(rotation·translation·scale)의 좌표 규약을 pointmap 으로 확정

SAM3D 는 메쉬와 함께 '입력 카메라 기준 자세'와 pointmap(카메라 기준 점군)을 낸다.
자세를 메쉬에 적용했을 때 pointmap 의 마스크 영역 점들과 겹쳐야 그 규약이 맞다.

저장 (--out_dir)
  <obj>_sam3d.glb            새 SAM3D 메쉬 (같은 seed)
  <obj>_sam3d_pose.json      rotation/translation/scale 원본, 확정된 규약, glb 축 → OpenCV 카메라 회전 R_cv_glb
  <obj>_pointmap_obj.npy     마스크 영역 pointmap 점 (SAM3D 카메라 좌표)

실행 (sam3d 환경)
  python cubeinhand/A6_sam3d_pose_probe.py --image <rgb> --mask <mask> --obj objhole1 --out_dir <dir>
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parent
sys.path.insert(0, str(REPO))

A_Z2Y = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)   # to_glb: v_glb = v_local @ A  (z-up → y-up)


def quat_to_R(q, order):
    from scipy.spatial.transform import Rotation
    q = np.asarray(q, float).reshape(-1)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]] if order == "wxyz" else q).as_matrix()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--obj", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sam3d_root", default="/home/jysim/third_party/sam-3d-objects")
    ap.add_argument("--sam3d_config", default="checkpoints/hf-download/checkpoints/pipeline.yaml")
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    import cv2
    import trimesh
    from Obj_Step3_sam3d_scale import Sam3DRunner
    from scipy.spatial import cKDTree

    img = cv2.cvtColor(cv2.imread(args.image), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(args.mask, 0) > 127
    runner = Sam3DRunner(args.sam3d_root, args.sam3d_config, spconv_algo="native")
    output = runner.inference(img, mask, seed=args.seed)
    glb_path = out / f"{args.obj}_sam3d.glb"
    output["glb"].export(str(glb_path))

    t2n = lambda v: v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
    rot, trans, scale = t2n(output["rotation"]).reshape(-1), t2n(output["translation"]).reshape(-1), t2n(output["scale"]).reshape(-1)
    pm = t2n(output["pointmap"])
    pm = pm.reshape(-1, 3) if pm.shape[-1] == 3 else np.moveaxis(pm.reshape(3, -1), 0, -1)
    H, W = mask.shape
    if pm.shape[0] == H * W:
        sel = mask.reshape(-1) & np.isfinite(pm).all(1)
        pts = pm[sel]
        uu = np.tile(np.arange(W), H)[sel]; vv = np.repeat(np.arange(H), W)[sel]
    else:                                   # pointmap 이 다른 해상도면 마스크를 그 크기로
        side = int(round(np.sqrt(pm.shape[0] * W / H))); h2 = pm.shape[0] // side
        m2 = cv2.resize(mask.astype(np.uint8), (side, h2), interpolation=cv2.INTER_NEAREST).reshape(-1) > 0
        sel = m2 & np.isfinite(pm).all(1); pts = pm[sel]
        uu = np.tile(np.arange(side), h2)[sel] * W / side; vv = np.repeat(np.arange(h2), side)[sel] * H / h2
    np.save(out / f"{args.obj}_pointmap_obj.npy", pts)
    # pointmap 축 방향: 영상 오른쪽(u↑) 으로 x 가 커지면 OpenCV, 작아지면 PyTorch3D
    cx = float(np.corrcoef(uu, pts[:, 0])[0, 1]); cy = float(np.corrcoef(vv, pts[:, 1])[0, 1])

    Vg = np.asarray(trimesh.load(glb_path, force="mesh").vertices, float)
    tree = cKDTree(pts)
    results = []
    for (gname, G), qo, tr in itertools.product({"A": A_Z2Y, "A^T": A_Z2Y.T, "I": np.eye(3)}.items(),
                                                ["wxyz", "xyzw"], [False, True]):
        Rq = quat_to_R(rot, qo)
        Vl = Vg @ G.T                                    # glb → local (열벡터: v_local = G v_glb)
        Rm = Rq.T if tr else Rq
        P = (Vl * scale) @ Rm + trans                    # PyTorch3D Transform3d: (s·p) @ R + t
        d, _ = tree.query(P)
        dv, _ = cKDTree(P).query(pts)                    # pointmap → 메쉬 (보이는 면이 덮이는지)
        results.append({"glb_to_local": gname, "quat_order": qo, "R_applied": "R^T" if tr else "R",
                        "pm_to_mesh_median": float(np.median(dv)), "mesh_to_pm_median": float(np.median(d)),
                        "G": G.tolist(), "Rm": Rm.tolist()})
    results.sort(key=lambda r: r["pm_to_mesh_median"])
    best = results[0]
    D = np.eye(3) if (cx > 0 and cy > 0) else np.diag([-1.0, -1.0, 1.0])   # SAM3D 카메라 → OpenCV
    # 열벡터 회전: p_cam = Rm^T (s G v_glb) + t → R_cam_glb = Rm^T G
    R_cv_glb = D @ np.asarray(best["Rm"]).T @ np.asarray(best["G"])
    obj_extent = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    rep = {"obj": args.obj, "image": args.image, "mask": args.mask, "seed": args.seed, "glb": str(glb_path),
           "rotation": rot.tolist(), "translation": trans.tolist(), "scale": scale.tolist(),
           "pointmap_axis_corr": {"u_vs_x": cx, "v_vs_y": cy}, "pointmap_obj_extent": obj_extent,
           "convention_ranking": [{k: v for k, v in r.items() if k not in ("G", "Rm")} for r in results[:6]],
           "best": {k: v for k, v in best.items() if k not in ("G", "Rm")},
           "R_cv_glb": R_cv_glb.tolist(),
           "note": "R_cv_glb: glb 축 → OpenCV 입력 카메라. world 자세 = R_world_cam @ R_cv_glb"}
    json.dump(rep, open(out / f"{args.obj}_sam3d_pose.json", "w"), indent=2)
    print(json.dumps({k: rep[k] for k in ("pointmap_axis_corr", "pointmap_obj_extent", "best")}, indent=1))
    for r in rep["convention_ranking"]:
        print("  ", r)


if __name__ == "__main__":
    main()
