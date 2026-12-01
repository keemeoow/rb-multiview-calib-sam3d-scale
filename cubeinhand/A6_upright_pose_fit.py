#!/usr/bin/env python3
"""
A6_upright_pose_fit.py — 테이블 위에 '똑바로 선' 물체(머그 등)의 자세를 세운 조건으로 다시점 실루엣 정합 (cubeinhand 세트)

배경: set3 머그는 자유 회전 실루엣 정합(Obj_Step3)이 기울어진 해로 빠짐 (4시점 IoU 0.757),
      FoundationPose 카메라별 결과도 손잡이 방향이 제각각 (회전 차 87 ~ 168°, 위치 퍼짐 26 mm).
방법: 메쉬의 세운 축(기존 자세에서 base z 에 가장 가까운 메쉬 축) = base z 로 고정.
      맞추는 값 = yaw, 위치 x·y·z, 배율 2개 (수평 공통 sr, 세로 sh). 크기는 영상에서만 (캘리퍼 미사용).
      yaw 12 개 시작점 → Powell (손실 = 1 − 4시점 IoU 평균). 마스크 주변만 잘라 1/2 해상도로 계산.
입력: data_cubeinhand/outputs_<set>/obj<o>/obj<o>_sam3d_scaled.glb, _size.json, masks_<set>/<o>/cam*_mask.png
출력: data_cubeinhand/outputs_<set>/obj<o>/obj<o>_upright_size.json, obj<o>_upright_scaled.glb, obj<o>_upright_overlay.jpg
      A6_export_sim.py --variant upright 로 sim 패키지에 반영

실행: ~/miniconda3/envs/sam3d/bin/python cubeinhand/A6_upright_pose_fit.py --set set3 --obj mug
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.optimize import minimize

THIS = Path(__file__).resolve().parent
REPO = THIS.parent
SCALE = 0.5          # IoU 계산 해상도
PAD = 120            # 마스크 주변 여백 (원본 px)


class CropView:
    def __init__(self, K, T_c2w, mask):
        ys, xs = np.nonzero(mask)
        x0, y0 = max(xs.min() - PAD, 0), max(ys.min() - PAD, 0)
        x1, y1 = min(xs.max() + PAD, mask.shape[1]), min(ys.max() + PAD, mask.shape[0])
        Kc = np.array(K, float).copy()
        Kc[0, 2] -= x0; Kc[1, 2] -= y0
        Kc[:2] *= SCALE
        self.K = Kc
        self.W = np.linalg.inv(T_c2w)
        m = mask[y0:y1, x0:x1].astype(np.uint8)
        self.mask = cv2.resize(m, (int((x1 - x0) * SCALE), int((y1 - y0) * SCALE)), interpolation=cv2.INTER_NEAREST) > 0

    def sil(self, Vw, F):
        Vc = Vw @ self.W[:3, :3].T + self.W[:3, 3]
        uv = Vc @ self.K.T
        uv = uv[:, :2] / uv[:, 2:3]
        s = np.zeros(self.mask.shape, np.uint8)
        for tri in uv[F].astype(np.int32):
            cv2.fillConvexPoly(s, tri, 1)
        return s > 0

    def iou(self, Vw, F):
        s = self.sil(Vw, F)
        return float((s & self.mask).sum()) / max(int((s | self.mask).sum()), 1)


def decimate(V, F, n):
    """open3d quadric 간소화 (trimesh 는 fast_simplification 필요)."""
    import open3d as o3d
    om = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.ascontiguousarray(V, dtype=np.float64)),
                                   o3d.utility.Vector3iVector(np.ascontiguousarray(np.asarray(F), dtype=np.int32)))
    om = om.simplify_quadric_decimation(int(n))
    return np.asarray(om.vertices, float), np.asarray(om.triangles, np.int64)


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="set3")
    ap.add_argument("--obj", default="mug")
    ap.add_argument("--data", type=Path, default=REPO / "data_cubeinhand")
    ap.add_argument("--faces", type=int, default=8000, help="정합용 간소화 면 수")
    ap.add_argument("--mesh", type=Path, default=None,
                    help="다른 SAM3D 메쉬 (예: mv_sam3d/<set>/<obj>/cam1/obj<obj>_sam3d.glb, 배율 전). 없으면 기존 scaled 메쉬")
    ap.add_argument("--pose_json", type=Path, default=None,
                    help="--mesh 의 SAM3D 자세 (A6_sam3d_pose_probe.py 출력) → 세운 축 결정")
    ap.add_argument("--export_faces", type=int, default=30000, help="--mesh 결과 메쉬 간소화 면 수")
    ap.add_argument("--up", default="pose", help="pose: 기존(또는 --pose_json) 자세에서 세운 축 / all: 메쉬 6개 부호 축 모두 시도 / +x 등: 지정")
    ap.add_argument("--yaw_step", type=float, default=30.0)
    ap.add_argument("--refine_tilt", action="store_true",
                    help="최선 해에서 기울기 2개(메쉬 축 ↔ 실제 세운 축 차이)를 더 풀어 정밀화")
    ap.add_argument("--tag", default="upright", help="출력 이름 obj<o>_<tag>_size.json 등")
    args = ap.parse_args()

    cap = args.data / f"capture_obj_{args.set}"
    od = args.data / f"outputs_{args.set}" / f"obj{args.obj}"
    size = json.load(open(od / f"obj{args.obj}_size.json"))
    Tsil = np.array(size["T_world_mesh_4x4"], float)
    mesh = trimesh.load(od / f"obj{args.obj}_sam3d_scaled.glb", force="mesh")
    V = np.asarray(mesh.vertices, float)
    # 시작 위치: 기존 자세의 바닥 중심
    Vw0 = V @ Tsil[:3, :3].T + Tsil[:3, 3]
    c0 = np.r_[(Vw0[:, :2].max(0) + Vw0[:, :2].min(0)) / 2, Vw0[:, 2].min()]
    h_ref = float(Vw0[:, 2].max() - Vw0[:, 2].min())

    # 세운 축: 기존 자세에서 base z 에 가장 가까운 메쉬 축 (부호 포함)
    R0 = Tsil[:3, :3]
    R0 = R0 / np.linalg.norm(R0, axis=0)
    if args.mesh is not None:                         # 다른 시점 SAM3D 메쉬: 그 시점 SAM3D 자세로 세운 축, 높이로 초기 배율
        pj = json.load(open(args.pose_json))
        cam_in = Path(pj["image"]).name.split("_")[0]
        R0 = np.loadtxt(cap / f"{cam_in}_T_cam_to_world.txt")[:3, :3] @ np.array(pj["R_cv_glb"], float)
        raw = trimesh.load(args.mesh, force="mesh")
        if len(raw.faces) > args.export_faces:
            raw = trimesh.Trimesh(*decimate(np.asarray(raw.vertices, float), np.asarray(raw.faces), args.export_faces), process=False)
        V = np.asarray(raw.vertices, float); V -= (V.max(0) + V.min(0)) / 2
        kk = int(np.argmax(np.abs(R0[2, :])))
        V *= h_ref / (V[:, kk].max() - V[:, kk].min())
        mesh = trimesh.Trimesh(V, np.asarray(raw.faces), process=False)
        print(f"  mesh {args.mesh} ({cam_in} 입력), 면 {len(mesh.faces)}, 세운 축 = 메쉬 축 {kk}")
    k0 = int(np.argmax(np.abs(R0[2, :])))
    tilt0 = float(np.degrees(np.arccos(min(1.0, abs(R0[2, k0])))))
    Vdec, Fs = decimate(V, np.asarray(mesh.faces), args.faces) if len(mesh.faces) > args.faces else (V, np.asarray(mesh.faces, np.int64))

    def upright(k, sgn):
        """메쉬 축 k(부호 sgn) → z. 나머지 두 축은 오른손 좌표. 바닥 중심 원점."""
        up = np.zeros(3); up[k] = sgn
        a = np.zeros(3); a[(k + 1) % 3] = 1.0
        Rup = np.stack([a, np.cross(up, a), up])      # 행 = 새 x, y, z 축 (메쉬 좌표 기준)
        Vu = V @ Rup.T
        org = np.r_[(Vu[:, :2].max(0) + Vu[:, :2].min(0)) / 2, Vu[:, 2].min()]
        return Rup, Vu - org, Vdec @ Rup.T - org

    if args.up == "all":
        ups = [(k, sg) for k in range(3) for sg in (1.0, -1.0)]
    elif args.up[:1] in "+-" and args.up[1:] in ("x", "y", "z"):    # 예: +x (이전 실행 결과의 up_axis_mesh)
        ups = [("xyz".index(args.up[1]), 1.0 if args.up[0] == "+" else -1.0)]
    else:
        ups = [(k0, float(np.sign(R0[2, k0])))]

    views, names = [], []
    for c in sorted(p.stem.split("_")[0] for p in cap.glob("cam*_K.txt")):
        mp = args.data / f"masks_{args.set}" / args.obj / f"{c}_mask.png"
        if not mp.is_file():
            continue
        views.append(CropView(np.loadtxt(cap / f"{c}_K.txt"), np.loadtxt(cap / f"{c}_T_cam_to_world.txt"),
                              cv2.imread(str(mp), 0) > 127))
        names.append(c)

    def world(p, Vx):
        yaw, x, y, z, lr, lh = p
        S = np.diag([np.exp(lr), np.exp(lr), np.exp(lh)])
        return (Vx @ S.T) @ Rz(yaw).T + np.r_[x, y, z]

    best = None
    for k, sg in ups:
        Rup_k, Vu_k, Vs = upright(k, sg)

        def loss(p):
            Vw = world(p, Vs)
            return 1.0 - np.mean([v.iou(Vw, Fs) for v in views])

        l0 = float(np.log(h_ref / (Vu_k[:, 2].max() - Vu_k[:, 2].min())))
        for yaw0 in np.radians(np.arange(0, 360, args.yaw_step)):
            r = minimize(loss, np.r_[yaw0, c0, l0, l0], method="Powell",
                         options={"xtol": 1e-4, "ftol": 1e-5, "maxfev": 600})
            print(f"  up {'+-'[sg < 0]}{'xyz'[k]} yaw0 {np.degrees(yaw0):5.0f} → yaw {np.degrees(r.x[0]) % 360:6.1f}  IoU {1 - r.fun:.4f}", flush=True)
            if best is None or r.fun < best.fun:
                best, Rup, Vu, up_sel = r, Rup_k, Vu_k, (k, sg)
    p = best.x
    Rt = np.eye(3)
    if args.refine_tilt:
        _, _, Vs_b = upright(*up_sel)

        def Rtilt(rx, ry):
            cx, sx, cy, sy = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry)
            return np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])

        def world8(q, Vx):
            S_ = np.diag([np.exp(q[4]), np.exp(q[4]), np.exp(q[5])])
            return (Vx @ S_.T) @ (Rz(q[0]) @ Rtilt(q[6], q[7])).T + q[1:4]

        def loss8(q):
            Vw = world8(q, Vs_b)
            return 1.0 - np.mean([v.iou(Vw, Fs) for v in views])

        r8 = minimize(loss8, np.r_[p, 0.0, 0.0], method="Powell", options={"xtol": 1e-4, "ftol": 1e-5, "maxfev": 1500})
        print(f"  tilt refine: IoU {1 - best.fun:.4f} → {1 - r8.fun:.4f}, tilt rx {np.degrees(r8.x[6]):.1f}° ry {np.degrees(r8.x[7]):.1f}°")
        if r8.fun < best.fun:
            p, Rt = r8.x[:6], Rtilt(r8.x[6], r8.x[7])
    def world_f(q, Vx):
        S_ = np.diag([np.exp(q[4]), np.exp(q[4]), np.exp(q[5])])
        return (Vx @ S_.T) @ (Rz(q[0]) @ Rt).T + q[1:4]
    Vw_full = world_f(p, Vu)
    ious = [v.iou(Vw_full, np.asarray(mesh.faces)) for v in views]

    # 결과 메쉬 (물체 좌표 = 바닥 중심 원점, z 위) + 자세
    S = np.diag([np.exp(p[4]), np.exp(p[4]), np.exp(p[5])])
    Vobj = Vu @ S.T
    T = np.eye(4); T[:3, :3] = Rz(p[0]) @ Rt; T[:3, 3] = p[1:4]
    out_glb = od / f"obj{args.obj}_{args.tag}_scaled.glb"
    trimesh.Trimesh(Vobj, np.asarray(mesh.faces), process=False).export(out_glb)
    ext = Vobj.max(0) - Vobj.min(0)
    res = {
        "obj": args.obj, "set": args.set, "method": "upright multiview silhouette fit (A6_upright_pose_fit.py)",
        "constraint": "mesh up axis = base z (yaw, xyz, horizontal/vertical scale fitted; caliper not used)",
        "source_size_json": str(od / f"obj{args.obj}_size.json"), "source_tilt_deg": tilt0,
        "T_world_mesh_4x4": T.tolist(), "scaled_glb": str(out_glb),
        "scale_horizontal": float(np.exp(p[4])), "scale_vertical": float(np.exp(p[5])),
        "extents_m": ext.tolist(), "extents_mm_sorted_desc": sorted((1000 * ext).tolist(), reverse=True),
        "per_view_iou": ious, "per_view_cams": names, "mean_iou": float(np.mean(ious)),
        "source_mean_iou": size.get("mean_iou"), "tilt_from_mesh_axis_deg": float(np.degrees(np.arccos(np.clip(Rt[2, 2], -1, 1)))), "up_axis_mesh": f"{'+-'[up_sel[1] < 0]}{'xyz'[up_sel[0]]}",
        "mesh_input": str(args.mesh) if args.mesh else str(od / f"obj{args.obj}_sam3d_scaled.glb"),
    }
    json.dump(res, open(od / f"obj{args.obj}_{args.tag}_size.json", "w"), indent=2)

    tiles = []
    for c in names:
        img = cv2.imread(str(cap / f"{c}_rgb.png"))
        K = np.loadtxt(cap / f"{c}_K.txt"); W = np.linalg.inv(np.loadtxt(cap / f"{c}_T_cam_to_world.txt"))
        mk = cv2.imread(str(args.data / f"masks_{args.set}" / args.obj / f"{c}_mask.png"), 0) > 127
        Vc = Vw_full @ W[:3, :3].T + W[:3, 3]; uv = Vc @ K.T; uv = uv[:, :2] / uv[:, 2:3]
        s = np.zeros(mk.shape, np.uint8)
        for tri in uv[np.asarray(mesh.faces)].astype(np.int32):
            cv2.fillConvexPoly(s, tri, 1)
        for m_, col in ((mk, (255, 255, 255)), (s > 0, (0, 220, 255))):
            cs, _ = cv2.findContours(m_.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cs, -1, col, 2)
        ys, xs = np.nonzero(mk); cx, cy = int(xs.mean()), int(ys.mean())
        cr = img[max(cy - 220, 0):cy + 220, max(cx - 220, 0):cx + 220]
        cr = cv2.resize(cr, (440, 440))
        cv2.putText(cr, f"{c} IoU {res['per_view_iou'][names.index(c)]:.3f}", (8, 30), 0, 0.8, (255, 255, 255), 2)
        tiles.append(cr)
    cv2.imwrite(str(od / f"obj{args.obj}_{args.tag}_overlay.jpg"), np.hstack(tiles))
    print(f"[OK] {args.obj}: IoU {res['mean_iou']:.4f} (기존 {size.get('mean_iou')}) "
          f"extents {np.round(res['extents_mm_sorted_desc'], 1)} mm, yaw {np.degrees(p[0]) % 360:.1f}°, "
          f"source tilt {tilt0:.1f}°")


if __name__ == "__main__":
    main()
