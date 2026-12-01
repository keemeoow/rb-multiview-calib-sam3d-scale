#!/usr/bin/env python3
"""
A6_export_sim.py — 크기·포즈 추정 결과를 Isaac Sim 에 바로 넣을 수 있는 패키지로 내보내기

입력 (세트마다)
  data_cubeinhand/capture_obj_<set>/   cam{i}_rgb/depth/K/T_cam_to_world (base 기준, 왜곡 보정 후)
  data_cubeinhand/masks_<set>/<obj>/cam{i}_mask.png
  data_cubeinhand/outputs_<set>/obj<obj>/obj<obj>_sam3d_scaled.glb, _size.json, fp_pose_cam{i}/T_R_obj.json
  cubeinhand/measured_sizes.yaml (캘리퍼 실측)

출력 (--out, 기본 outputs/sim_cubeinhand/)
  manifest.yaml                       규약·세트·물체·요약
  objects/<obj>/<obj>.glb, .obj       추정 실척 메쉬 (m, 물체 좌표 원점)
  objects/<obj>/object.yaml           추정 치수, 실측, 오차, 메쉬 주의사항
  trials/<set>/scene.usda             Isaac Sim 에서 바로 여는 장면 (Z-up, m, 물리 설정, 카메라 4대)
  trials/<set>/cameras.yaml           K, T_world_cam (OpenCV / USD), 해상도
  trials/<set>/poses/<obj>.json       최종 포즈 + 후보(FoundationPose 카메라별, 다시점 실루엣)·IoU
  trials/<set>/cam{i}/rgb.png, depth.png, mask_<obj>.png   (K_sim 정렬)
  trials/<set>/world/<obj>_world.ply·.obj  크기·포즈 적용 메쉬 (base 좌표, Z-up, m)
  trials/<set>/scene_world.glb             두 물체 + 테이블, 뷰어용 (glTF Y-up 으로 회전)

포즈 선택 (--pose_source)
  fp_best      FoundationPose 4개 카메라 결과 중 4시점 실루엣 IoU 평균이 가장 높은 것
  fp:camN      특정 카메라의 FoundationPose
  silhouette   다시점 실루엣 정합 결과 (Obj_Step3) — 기본. 2026-11-27: 4시점 IoU 0.97~0.98, FP 최선(cam2·3)과 1.0~1.9 mm 일치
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
import yaml
from scipy.spatial.transform import Rotation

THIS = Path(__file__).resolve().parent
REPO = THIS.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(THIS))
from _silhouette_fit import View, render_silhouette  # noqa: E402

CV_TO_USD = np.diag([1.0, -1.0, -1.0, 1.0])     # OpenCV 카메라 → USD 카메라 (-Z 를 봄, +Y 위)
H_APERTURE_MM = 20.955


# ------------------------------------------------------------------ #

def ortho(T):
    T = np.array(T, float)
    U, _, Vt = np.linalg.svd(T[:3, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    T[:3, :3] = R
    T[3] = [0, 0, 0, 1]
    return T


def quat_wxyz(R):
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return [float(w), float(x), float(y), float(z)]


def rot_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def mask_iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def reproj_iou(V, F, T, views):
    return [mask_iou(render_silhouette(V, F, 1.0, T[:3, :3], T[:3, 3], v), v.mask) for v in views]


def pose_entry(T):
    return {"T_world_obj": T.tolist(), "position_m": T[:3, 3].tolist(), "quat_wxyz": quat_wxyz(T[:3, :3])}


def usd_matrix(T):
    """USD 는 행벡터 규약 (p' = p · M) → M = T^T."""
    M = T.T
    return "( " + ", ".join("(" + ", ".join(f"{v:.9g}" for v in row) + ")" for row in M) + " )"


def sim_K(K, w, h):
    """Omniverse RTX 는 aperture offset 을 무시 → 주점 = 영상 중앙, fx = fy 인 K 로 맞춤."""
    f = 0.5 * (K[0, 0] + K[1, 1])
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]])


def warp_to_simK(img, K, Ks, interp):
    """핀홀 → 핀홀 (같은 광학 중심·방향): u' = fs/fx (u - cx) + cxs. 순수 2D 아핀이라 정확."""
    A = np.array([[Ks[0, 0] / K[0, 0], 0, Ks[0, 2] - Ks[0, 0] / K[0, 0] * K[0, 2]],
                  [0, Ks[1, 1] / K[1, 1], Ks[1, 2] - Ks[1, 1] / K[1, 1] * K[1, 2]]])
    return cv2.warpAffine(img, A, (img.shape[1], img.shape[0]), flags=interp,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def usd_camera(name, cam, indent="        "):
    w, h, Ks = cam["width"], cam["height"], np.asarray(cam["K_sim"])
    pix = H_APERTURE_MM / w
    focal = Ks[0, 0] * pix
    v_ap = h * pix
    T_usd = np.asarray(cam["T_world_cam_usd"])
    return f'''{indent}def Camera "{name}"
{indent}{{
{indent}    matrix4d xformOp:transform = {usd_matrix(T_usd)}
{indent}    uniform token[] xformOpOrder = ["xformOp:transform"]
{indent}    float focalLength = {focal:.6f}
{indent}    float horizontalAperture = {H_APERTURE_MM:.6f}
{indent}    float verticalAperture = {v_ap:.6f}
{indent}    float2 clippingRange = (0.01, 10)
{indent}    custom string realsense:serial = "{cam.get('serial', '')}"
{indent}    custom string note = "intrinsics = K_sim (cx,cy = center, fx = fy); trial images are warped to K_sim"
{indent}}}
'''


def usd_mesh(name, V, F, T, dynamic, colors=None, indent="        "):
    pts = ", ".join(f"({x:.7g}, {y:.7g}, {z:.7g})" for x, y, z in V)
    idx = ", ".join(str(int(i)) for i in F.reshape(-1))
    cnt = ", ".join("3" for _ in range(len(F)))
    meta = (f''' (\n{indent}    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]\n{indent})'''
            if dynamic else "")
    approx = "convexHull" if dynamic else "none"
    if colors is None:
        dcol, dint = "(0.7, 0.7, 0.7)", "constant"
    else:
        c = (np.asarray(colors, float) / 255.0) ** 2.2          # sRGB → linear (USD displayColor 는 linear)
        dcol, dint = ", ".join(f"({r:.4f}, {g:.4f}, {b:.4f})" for r, g, b in c), "vertex"
    return f'''{indent}def Xform "{name}"{meta}
{indent}{{
{indent}    matrix4d xformOp:transform = {usd_matrix(T)}
{indent}    uniform token[] xformOpOrder = ["xformOp:transform"]
{indent}    def Mesh "mesh" (
{indent}        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
{indent}    )
{indent}    {{
{indent}        uniform token physics:approximation = "{approx}"
{indent}        uniform token subdivisionScheme = "none"
{indent}        point3f[] points = [{pts}]
{indent}        int[] faceVertexCounts = [{cnt}]
{indent}        int[] faceVertexIndices = [{idx}]
{indent}        color3f[] primvars:displayColor = [{dcol}] (
{indent}            interpolation = "{dint}"
{indent}        )
{indent}    }}
{indent}}}
'''


def vertex_colors(Vw, Nw, shots, min_facing=0.15):
    """실제 촬영 사진에서 정점 색 (RGB uint8).
    shots: [(rgb HxWx3 RGB, K, T_world_cam, mask)] — 투영점이 그 물체 마스크 안이고 법선이 카메라를 향할 때만,
    향하는 정도(cos²)로 가중 평균. 어느 사진에도 안 보이는 정점은 보인 정점들의 중앙값 색."""
    acc = np.zeros((len(Vw), 3)); wsum = np.zeros(len(Vw))
    for rgb, K, T, mask in shots:
        Rcw, tcw = T[:3, :3].T, -T[:3, :3].T @ T[:3, 3]
        Pc = Vw @ Rcw.T + tcw
        z = Pc[:, 2]
        ok = z > 1e-3
        uv = (Pc[:, :2] / np.where(ok, z, 1)[:, None]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        H, W = mask.shape
        ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
        ok[ok] &= mask[v[ok], u[ok]]
        view = T[:3, 3] - Vw
        facing = np.einsum("ij,ij->i", Nw, view / np.linalg.norm(view, axis=1, keepdims=True))
        ok &= facing > min_facing
        w = np.where(ok, facing ** 2, 0.0)
        acc[ok] += w[ok, None] * rgb[v[ok], u[ok]].astype(float)
        wsum += w
    seen = wsum > 0
    col = np.zeros((len(Vw), 3), np.uint8)
    col[seen] = np.clip(acc[seen] / wsum[seen, None], 0, 255).astype(np.uint8)
    fill = np.median(col[seen], axis=0).astype(np.uint8) if seen.any() else np.array([160, 160, 160], np.uint8)
    col[~seen] = fill
    return col, float(seen.mean())


def sam3d_input_cam(od, o, size):
    """SAM3D 입력 카메라: 회전 합의 기록 → SAM3D report 의 입력 영상 이름(obj<o>_<cam>_rgb.png) 순."""
    c = size.get("rotation_prior", {}).get("input_cam")
    if c:
        return c
    rp = od / f"obj{o}_sam3d_report.json"
    if rp.is_file():
        img = Path(json.load(open(rp)).get("image", "")).name
        if img.startswith(f"obj{o}_") and img.endswith("_rgb.png"):
            return img[len(f"obj{o}_"):-len("_rgb.png")]
    return "?"


def load_mesh(p):
    m = trimesh.load(p, force="mesh")
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64), m


# ------------------------------------------------------------------ #

def axis_dims_mm(mw):
    """세운 축(z 에 가장 가까운 OBB 축) 높이 + 바닥 두 변 (mm)."""
    To, ext = trimesh.bounds.oriented_bounds(mw)
    R = np.linalg.inv(To)[:3, :3]
    k = int(np.argmax(np.abs(R[2, :])))
    fp = sorted([ext[j] for j in range(3) if j != k], reverse=True)
    return [float(ext[k] * 1000), float(fp[0] * 1000), float(fp[1] * 1000)]


def hole_info(mw):
    """구멍 통로(가장 안쪽 단면 고리) 크기와 관통 여부. 메쉬가 2겹 껍데기라 가장 작은 안쪽 고리 = 통로."""
    from A6_alignment_report import loops_at, widths
    To, ext = trimesh.bounds.oriented_bounds(mw)
    R = np.linalg.inv(To)[:3, :3]
    k = int(np.argmax(np.abs(R[2, :])))
    a = R[:, k] * np.sign(R[2, k]); x = R[:, (k + 1) % 3]
    c = np.linalg.inv(To)[:3, 3]
    res = {}
    for f in (0.05, 0.5, 0.95):
        L = loops_at(mw, c + a * ext[k] * (f - 0.5), a, x)
        if not L:
            res[f] = None; continue
        A = [abs(cv2.contourArea(l.astype(np.float32))) for l in L]
        inner = sorted([l for l, ar in zip(L[1:], A[1:]) if 0.08 < ar / A[0] < 0.6], key=lambda l: abs(cv2.contourArea(l.astype(np.float32))))
        res[f] = widths(inner[0]) if inner else None
    mid = res[0.5]
    txt = "없음" if mid is None else (f"{mid['rect_mm'][0]:.1f} x {mid['rect_mm'][1]:.1f} mm (원 맞춤 지름 {mid['circle_diam_mm']:.1f})")
    return {"through": bool(res[0.05] is not None and res[0.95] is not None),
            "opening": None if mid is None else {"rect_mm": mid["rect_mm"], "circle_diam_mm": mid["circle_diam_mm"]},
            "opening_text": txt}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=REPO / "data_cubeinhand")
    ap.add_argument("--sets", nargs="+", default=["set1", "set2"])
    ap.add_argument("--measured", type=Path, default=THIS / "measured_sizes.yaml")
    ap.add_argument("--pose_source", default="silhouette",
                    help="silhouette (기본: 4시점 IoU 최고) | fp_best | fp:camN")
    ap.add_argument("--out", type=Path, default=REPO / "outputs" / "sim_cubeinhand")
    ap.add_argument("--variant", default="",
                    help="obj<o>_<variant>_size.json 이 있는 물체는 그 메쉬(scaled_glb)·자세 사용 (예: upright = A6_upright_pose_fit.py). "
                         "FP 후보는 원래 메쉬 기준이라 제외")
    args = ap.parse_args()

    measured = yaml.safe_load(open(args.measured)) if args.measured.is_file() else {}
    out = args.out
    if out.exists():
        shutil.rmtree(out)
    (out / "objects").mkdir(parents=True)
    manifest = {
        "schema_version": 1, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "generated_by": "cubeinhand/A6_export_sim.py", "pose_source": args.pose_source,
        "conventions": {"length_unit": "m", "world_frame": "robot_base (Zeus i611 base, Z-up)",
                        "quaternion_order": "wxyz", "matrix_layout": "row_major, p_world = T @ p_obj",
                        "camera_model": "opencv pinhole, K_sim (주점 중앙, fx=fy) — 왜곡 보정 + 주점 정렬된 영상",
                        "usd": "upAxis Z, metersPerUnit 1; USD camera = OpenCV camera @ diag(1,-1,-1,1)",
                        "depth_png": "uint16 mm"},
        "trials": {}, "objects": {},
    }
    summary_rows = []

    for S in args.sets:
        cap, mdir, odir = args.data / f"capture_obj_{S}", args.data / f"masks_{S}", args.data / f"outputs_{S}"
        tdir = out / "trials" / S
        (tdir / "poses").mkdir(parents=True)
        info = json.load(open(cap / "calib_info.json"))
        cams = {}
        for c in info["cameras"]:
            cid = f"cam{c['cam_id']}"
            K = np.loadtxt(cap / f"{cid}_K.txt")
            T = np.loadtxt(cap / f"{cid}_T_cam_to_world.txt")
            img = cv2.imread(str(cap / f"{cid}_rgb.png"))
            Ks = sim_K(K, img.shape[1], img.shape[0])
            cams[cid] = {"serial": c["serial"], "label": c["label"], "width": img.shape[1], "height": img.shape[0],
                         "K_sim": Ks.tolist(), "K_capture": K.tolist(),
                         "K_note": "trials/<set>/camN 영상·depth·마스크 = K_sim 기준 (USD 카메라와 일치). K_capture = 촬영 원본",
                         "T_world_cam_opencv": T.tolist(), "T_world_cam_usd": (T @ CV_TO_USD).tolist(),
                         "position_m": T[:3, 3].tolist(), "quat_wxyz_usd": quat_wxyz((T @ CV_TO_USD)[:3, :3]),
                         "pose_note": "fixed camera (A6 calibration)" if c["label"] != "gripper"
                         else "gripper camera at capture joints (corrected FK x T_flange_cam)"}
            (tdir / cid).mkdir()
            cv2.imwrite(str(tdir / cid / "rgb.png"), warp_to_simK(img, K, Ks, cv2.INTER_LINEAR))
            dep = cv2.imread(str(cap / f"{cid}_depth.png"), cv2.IMREAD_UNCHANGED)
            cv2.imwrite(str(tdir / cid / "depth.png"), warp_to_simK(dep, K, Ks, cv2.INTER_NEAREST))
        yaml.safe_dump({"world_frame": "robot_base", "source_calibration": info["source_calibration"],
                        "cameras": cams}, open(tdir / "cameras.yaml", "w"), sort_keys=False, allow_unicode=True)

        objs = sorted(p.name for p in mdir.iterdir() if p.is_dir())
        poses_final, scene_meshes = {}, []
        for o in objs:
            od = odir / f"obj{o}"
            vj = od / f"obj{o}_{args.variant}_size.json" if args.variant else None
            use_var = vj is not None and vj.is_file()
            V, F, tm = load_mesh(Path(json.load(open(vj))["scaled_glb"]) if use_var else od / f"obj{o}_sam3d_scaled.glb")
            views = []
            for cid in cams:
                m = cv2.imread(str(mdir / o / f"{cid}_mask.png"), 0)
                if m is None:
                    continue
                cv2.imwrite(str(tdir / cid / f"mask_{o}.png"),
                            warp_to_simK(m, np.asarray(cams[cid]["K_capture"]), np.asarray(cams[cid]["K_sim"]), cv2.INTER_NEAREST))
                views.append(View(np.asarray(cams[cid]["K_capture"]), np.asarray(cams[cid]["T_world_cam_opencv"]), m > 127))
            size = json.load(open(vj if use_var else od / f"obj{o}_size.json"))
            if use_var:
                print(f"  {S} {o}: variant {vj.name} ({size.get('method', '')})")
            cand = {"silhouette_multiview": ortho(size["T_world_mesh_4x4"])}
            for cid in ([] if use_var else cams):
                p = od / f"fp_pose_{cid}" / "T_R_obj.json"
                if p.is_file():
                    cand[f"fp:{cid}"] = ortho(json.load(open(p))["T_R_obj_4x4"])
            cinfo = {}
            for k, T in cand.items():
                ious = reproj_iou(V, F, T, views)
                cinfo[k] = {**pose_entry(T), "iou_per_view": ious, "iou_mean": float(np.mean(ious))}
            fp_keys = [k for k in cand if k.startswith("fp:")]
            if args.pose_source == "fp_best":
                sel = max(fp_keys, key=lambda k: cinfo[k]["iou_mean"]) if fp_keys else "silhouette_multiview"
            elif args.pose_source == "silhouette":
                sel = "silhouette_multiview"
            else:
                sel = args.pose_source
            Tsel = cand[sel]
            ref = cand["silhouette_multiview"]
            for k in cinfo:
                cinfo[k]["vs_silhouette"] = {"dt_mm": float(1000 * np.linalg.norm(cand[k][:3, 3] - ref[:3, 3])),
                                             "drot_deg": rot_deg(cand[k][:3, :3], ref[:3, :3])}
            fp_t = np.array([cand[k][:3, 3] for k in fp_keys]) if fp_keys else np.zeros((0, 3))
            spread = float(1000 * np.max(np.linalg.norm(fp_t - fp_t.mean(0), axis=1))) if len(fp_t) else None
            pose = {"object": o, "trial": S, "pose_source": sel, **pose_entry(Tsel),
                    "iou_mean": cinfo[sel]["iou_mean"], "fp_translation_spread_mm": spread,
                    "note": "회전은 대칭 물체(정육면체·원기둥)라 카메라마다 다른 등가 자세가 나올 수 있음",
                    "candidates": cinfo}
            json.dump(pose, open(tdir / "poses" / f"{o}.json", "w"), indent=2, ensure_ascii=False)
            poses_final[o] = Tsel
            Vw = (Tsel[:3, :3] @ V.T).T + Tsel[:3, 3]
            Nw = trimesh.Trimesh(Vw, F, process=False).vertex_normals
            shots = []
            for cid in cams:
                mk = cv2.imread(str(mdir / o / f"{cid}_mask.png"), 0)
                if mk is None:
                    continue
                rgb = cv2.cvtColor(cv2.imread(str(cap / f"{cid}_rgb.png")), cv2.COLOR_BGR2RGB)
                shots.append((rgb, np.asarray(cams[cid]["K_capture"]), np.asarray(cams[cid]["T_world_cam_opencv"]), mk > 127))
            vcol, seen_frac = vertex_colors(Vw, Nw, shots)
            dynamic = not o.startswith("hole")          # hole = 고정 받침, 그 외 (peg·일반 물체) = 강체
            scene_meshes.append((o, V, F, Tsel, dynamic, vcol))

            # 물체 자산 (세트마다 물체가 다르므로 한 번만)
            odst = out / "objects" / o
            odst.mkdir(exist_ok=True)
            tmc = trimesh.Trimesh(V, F, vertex_colors=np.c_[vcol, np.full(len(vcol), 255, np.uint8)], process=False)
            tmc.export(odst / f"{o}.glb")
            tmc.export(odst / f"{o}.obj")
            est = sorted(size["extents_mm_sorted_desc"], reverse=True)
            meas = measured.get(o, {})
            mw_ = trimesh.Trimesh(Vw, F, process=False)
            dims = axis_dims_mm(mw_)                      # [높이, 바닥 큰 변, 바닥 작은 변]
            gt = None
            if meas.get("outer_mm"):
                h = meas.get("height_mm", sorted(meas["outer_mm"], reverse=True)[0])
                rest = sorted(meas["outer_mm"], reverse=True); rest.remove(h)
                gt = [float(h)] + [float(x) for x in rest]
            err = [float(e - g) for e, g in zip(dims, gt)] if gt else None
            obj_yaml = {
                "id": o, "trial": S, "assets": {"mesh_glb": f"objects/{o}/{o}.glb", "mesh_obj": f"objects/{o}/{o}.obj"},
                "mesh_source": ("사진 경계 직접 정합 형상 (A6_param_fit.py: 4시점 영상 경계에 치수·자세 맞춤, 형상 종류·초기값은 SAM3D)"
                                if size.get("mesh_source") == "param_fit" else
                                f"SAM3D ({sam3d_input_cam(od, o, size)} 입력) + 다시점 실루엣 축별 배율"
                                + (" + 시점별 SAM3D 회전 합의" if "consensus" in size.get("method", "") else "")),
                "estimated_extents_mm_sorted_desc": [float(x) for x in est],
                "estimated_axis_dims_mm": {"height": dims[0], "footprint_large": dims[1], "footprint_small": dims[2]},
                "estimated_height_on_table_mm": float(1000 * (Vw[:, 2].max() - Vw[:, 2].min())),
                "measured": meas or None, "measured_axis_dims_mm": gt, "error_mm_axis": err,
                "error_note": "캘리퍼는 비교용 (메쉬에 반영 안 함). 순서: 높이, 바닥 큰 변, 바닥 작은 변",
                "mean_abs_error_mm": float(np.mean(np.abs(err))) if err else None,
                "silhouette_iou_mean": float(size.get("mean_iou", np.mean(size.get("per_view_iou", [0])))),
                "mesh_volume_cm3": float(tm.volume * 1e6), "mesh_watertight": bool(tm.is_watertight),
                "mesh_note": ("속이 꽉 찬 닫힌 메쉬 (해석적 형상 → marching cubes 0.3 mm). 부피로 질량 계산 가능 (재질 밀도 필요)"
                              if size.get("mesh_source") == "param_fit" else
                              "SAM3D 메쉬는 속이 빈 얇은 껍데기(벽 약 1 mm) — 질량은 메쉬 부피로 계산하지 말 것"),
                "vertex_colors": f"촬영 사진 4장에서 투영 (마스크 안·카메라를 향한 면), 보인 정점 {seen_frac*100:.0f}%, 나머지는 중앙값 색",
                "mass_kg": None, "physics": "동적 rigid body, convexHull 충돌" if dynamic else "정적, 삼각형 메쉬 충돌",
            }
            if o.startswith("hole"):
                hi = hole_info(mw_)
                obj_yaml["hole_opening_mm"] = hi["opening"]
                hf = size.get("hole_floor")
                if hf:                                    # 영상으로 추정한 깊이에 바닥 마개를 넣은 메쉬 (A6_hole_floor_from_view.py)
                    hi["through"] = False
                    obj_yaml["hole_depth_mm"] = float(hf["depth_mm"])
                    obj_yaml["hole_floor"] = (f"구멍 바닥: {hf['cam']} 사진에서 추정한 깊이 {hf['depth_mm']:.1f} mm (막힌 구멍)"
                                              if size.get("mesh_source") == "param_fit" else
                                              f"구멍 바닥: {hf['cam']} 사진에서 추정한 깊이 {hf['depth_mm']:.1f} mm 에 바닥 마개를 넣음 "
                                              f"(SAM3D 메쉬는 관통이었음). 마개 = 구멍 단면 상자를 메쉬에 겹쳐 넣음 (불리언 없음)")
                obj_yaml["hole_through"] = hi["through"]
                if hi["through"]:
                    obj_yaml["mesh_warning"] = (f"구멍 바닥이 뚫려 있음 (실제는 막힘): 카메라가 구멍 바닥을 볼 수 없어 SAM3D 가 관통으로 추측 "
                                                f"→ peg 가 테이블까지 내려감 (삽입 깊이가 실제와 다름). 구멍 단면(높이 중간) {hi['opening_text']}")
            yaml.safe_dump(obj_yaml, open(odst / "object.yaml", "w"), sort_keys=False, allow_unicode=True)
            manifest["objects"][o] = {"dir": f"objects/{o}", "yaml": f"objects/{o}/object.yaml", "trial": S}
            summary_rows.append((S, o, dims, gt, err, cinfo[sel]["iou_mean"], sel, spread))

        # 테이블 높이 = 물체 바닥 z 평균 (추정)
        bottoms = [((T[:3, :3] @ V.T).T + T[:3, 3])[:, 2].min() for _, V, F, T, _, _ in scene_meshes]
        z_tab = float(np.mean(bottoms))
        cxy = np.mean([T[:3, 3][:2] for *_, T, _, _ in scene_meshes], axis=0)
        body = ""
        for o, V, F, T, dyn, vc in scene_meshes:
            body += usd_mesh(o, V, F, T, dyn, vc)
        cam_txt = "".join(usd_camera(cid, c) for cid, c in cams.items())
        Ttab = np.eye(4)
        Ttab[:3, 3] = [cxy[0], cxy[1], z_tab - 0.01]
        usda = f'''#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
    doc = "cubeinhand {S}: robot base frame (Zeus i611), SAM3D scaled meshes, poses={args.pose_source}"
)

def Xform "World"
{{
    def PhysicsScene "physicsScene"
    {{
        vector3f physics:gravityDirection = (0, 0, -1)
        float physics:gravityMagnitude = 9.81
    }}

    def Cube "Table" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {{
        double size = 1
        matrix4d xformOp:transform = {usd_matrix(Ttab @ np.diag([0.8, 0.8, 0.02, 1.0]))}
        uniform token[] xformOpOrder = ["xformOp:transform"]
        color3f[] primvars:displayColor = [(0.75, 0.45, 0.25)]
        custom string note = "top z = mean object bottom z (estimated table surface)"
    }}

    def Xform "Objects"
    {{
{body}    }}

    def Xform "Cameras"
    {{
{cam_txt}    }}
}}
'''
        (tdir / "scene.usda").write_text(usda)

        # 바로 보기용: 크기·포즈 적용된 base 좌표 메쉬
        #   world/<obj>_world.ply·.obj : base 좌표 그대로 (Z-up, m) — MeshLab / CloudCompare / Open3D
        #   scene_world.glb            : 두 물체 + 테이블, glTF 규약(Y-up)으로 회전 (x, y, z)_base → (x, z, -y)
        (tdir / "world").mkdir()
        parts = []
        for o, V, F, T, dyn, vc in scene_meshes:
            mw = trimesh.Trimesh((T[:3, :3] @ V.T).T + T[:3, 3], F, process=False,
                                 vertex_colors=np.c_[vc, np.full(len(vc), 255, np.uint8)])
            mw.export(tdir / "world" / f"{o}_world.ply")
            mw.export(tdir / "world" / f"{o}_world.obj")
            parts.append((o, mw))
        tab = trimesh.creation.box(extents=[0.3, 0.3, 0.002])
        tab.apply_translation([cxy[0], cxy[1], z_tab - 0.001])
        tab.visual.face_colors = [200, 150, 110, 120]
        tab.export(tdir / "world" / "table_world.ply")
        sc = trimesh.Scene()
        Zup2Yup = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)
        for o, mw in parts + [("table", tab)]:
            g = mw.copy()
            g.apply_transform(Zup2Yup)
            sc.add_geometry(g, node_name=o, geom_name=o)
        sc.export(tdir / "scene_world.glb")
        manifest["trials"][S] = {"dir": f"trials/{S}", "scene_usd": f"trials/{S}/scene.usda",
                                 "cameras": f"trials/{S}/cameras.yaml", "objects": objs,
                                 "table_top_z_m": z_tab}

    yaml.safe_dump(manifest, open(out / "manifest.yaml", "w"), sort_keys=False, allow_unicode=True)
    doc = THIS / "SIM_CUBEINHAND_HANDOFF.md"          # 전달 안내서 (out 은 매번 새로 만들므로 원본은 cubeinhand/ 에)
    if doc.is_file():
        shutil.copy(doc, out / doc.name)
    print(f"[OK] {out}")
    for S, o, est, gt, err, iou, sel, spread in summary_rows:
        e = "" if not err else "  err " + " / ".join(f"{x:+.2f}" for x in err)
        print(f"  {S} {o:6s} est {' x '.join(f'{x:.1f}' for x in est)}  gt {' x '.join(f'{x:.1f}' for x in gt) if gt else '-'}{e}"
              f"  pose {sel} IoU {iou:.3f}  FP spread {spread if spread is None else round(spread, 1)} mm")


if __name__ == "__main__":
    main()
