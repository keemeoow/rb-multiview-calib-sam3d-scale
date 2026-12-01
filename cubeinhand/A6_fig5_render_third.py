#!/usr/bin/env python3
"""
A6_fig5_render_third.py — 개요 그림 ⑤ 용 Isaac Sim 3인칭 렌더: 물체 + Zeus i611 단순 형상 로봇 + 카메라 4대(D435 모양, 고정캠은 삼각대) + 회색 테이블·바닥

장면 = 패키지 scene.usda (물체 메쉬·자세 그대로) + 세션 레이어에만 소품 추가 (_fig5_props.py, 파일은 그대로)
  로봇: 공칭 DH + 촬영 때 관절값 (capture_obj_<set>/robot_state.json) → 관절 위치·자세 실제와 같음, 형상은 단순 원기둥
  카메라: cameras.yaml 실측 T_world_cam. 테이블·바닥 = 회색 (두 세트 같은 색), 패키지 테이블 판은 숨김
가상 카메라: --eye, --target, --fov (OpenCV 규약 look-at). 해상도 --wh
출력: <out>/<set>_third_isaac.png, <set>_third_cam.json (K, T_world_cam_opencv — A6_fig5_panel.py 가 포즈 축 투영에 사용)

실행 (env_isaaclab, 세트마다 따로):
  OMNI_KIT_ACCEPT_EULA=YES LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 \
    ~/miniconda3/envs/env_isaaclab/bin/python cubeinhand/A6_fig5_render_third.py --pkg outputs/sim_cubeinhand --set set1
"""
import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--pkg", required=True)
ap.add_argument("--set", required=True)
ap.add_argument("--eye", type=float, nargs=3, default=[-1.75, -0.55, 0.85])
ap.add_argument("--target", type=float, nargs=3, default=[-0.35, 0.32, 0.12])
ap.add_argument("--fov", type=float, default=50.0, help="가로 화각 (°)")
ap.add_argument("--wh", type=int, nargs=2, default=[1552, 1312], help="칸 비율 194:164 의 8배")
ap.add_argument("--subframes", type=int, default=48)
ap.add_argument("--out", default="")
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402
app = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade  # noqa: E402

THIS = Path(__file__).resolve().parent
REPO = THIS.parent
sys.path.insert(0, str(THIS))
import _fig5_props as FP  # noqa: E402

PKG = Path(args.pkg) if Path(args.pkg).is_absolute() else REPO / args.pkg
TD = PKG / "trials" / args.set
OUT = Path(args.out) if args.out else REPO / "outputs" / "fig5_real2sim"
OUT.mkdir(parents=True, exist_ok=True)
cams = yaml.safe_load(open(TD / "cameras.yaml"))["cameras"]
q = json.load(open(REPO / "data_cubeinhand" / f"capture_obj_{args.set}" / "robot_state.json"))["before"]["joints"]

ctx = omni.usd.get_context()
ctx.open_stage(str(TD / "scene.usda"))
for _ in range(10):
    app.update()
stage = ctx.get_stage()
stage.SetEditTarget(stage.GetSessionLayer())

dome = UsdLux.DomeLight.Define(stage, "/World/RenderLights/Dome")
dome.CreateIntensityAttr(380.0)
sun = UsdLux.DistantLight.Define(stage, "/World/RenderLights/Sun")
sun.CreateIntensityAttr(900.0); sun.CreateAngleAttr(25.0)
sun.AddRotateXYZOp().Set(Gf.Vec3f(-35.0, 20.0, 0.0))

tab_prim = stage.GetPrimAtPath("/World/Table")
M = UsdGeom.Xformable(tab_prim).ComputeLocalToWorldTransform(0)
z_top = float(M.ExtractTranslation()[2] + 0.5 * M.GetRow3(2).GetLength())
UsdGeom.Imageable(tab_prim).MakeInvisible()

mats = {}


def material(col):
    key = tuple(round(c, 3) for c in col)
    if key not in mats:
        path = f"/World/RenderLooks/M{len(mats)}"
        m = UsdShade.Material.Define(stage, path)
        sh = UsdShade.Shader.Define(stage, path + "/Surf")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*key))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        mats[key] = m
    return mats[key]


def add(i, p):
    path = f"/World/Props/p{i:03d}"
    T = np.array(p["T"], float)
    if p["kind"] == "box":
        g = UsdGeom.Cube.Define(stage, path); g.CreateSizeAttr(1.0)
        S = np.diag(list(p["size"]) + [1.0])
        T = T @ S
    elif p["kind"] == "cyl":
        g = UsdGeom.Cylinder.Define(stage, path)
        g.CreateRadiusAttr(p["r"]); g.CreateHeightAttr(p["h"]); g.CreateAxisAttr("Z")
    else:
        g = UsdGeom.Sphere.Define(stage, path); g.CreateRadiusAttr(p["r"])
    g.AddTransformOp().Set(Gf.Matrix4d(*T.T.flatten().tolist()))   # USD 행벡터 규약 → 전치
    g.CreateDisplayColorAttr([Gf.Vec3f(*p["col"])])
    UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(material(p["col"]))


z_floor = z_top - FP.LEG_H
P, _ = FP.robot_props(q, z_top)
P += FP.camera_props(cams, z_floor) + FP.table_props(z_top)
Tf = np.eye(4); Tf[:3, 3] = [-0.4, 0.35, z_floor - 0.005]
P.append(FP.box(Tf, 8.0, 8.0, 0.01, FP.FLOOR))                                   # 바닥
for i, p in enumerate(P):
    add(i, p)

# 가상 카메라 (USD: OpenCV @ diag(1,-1,-1))
W, H = args.wh
Tc, K = FP.look_at(args.eye, args.target, W, H, args.fov)
cam = UsdGeom.Camera.Define(stage, "/World/RenderCam")
hap = 20.955
cam.CreateHorizontalApertureAttr(hap); cam.CreateVerticalApertureAttr(hap * H / W)
cam.CreateFocalLengthAttr(K[0, 0] * hap / W)
cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
Tu = Tc @ np.diag([1.0, -1.0, -1.0, 1.0])
cam.AddTransformOp().Set(Gf.Matrix4d(*Tu.T.flatten().tolist()))
for _ in range(10):
    app.update()
print(f"[fig5-third] {args.set} table top z {z_top:.4f} m, props {len(P)}, eye {args.eye} target {args.target} fov {args.fov}", flush=True)

rp = rep.create.render_product("/World/RenderCam", (W, H))
ann = rep.AnnotatorRegistry.get_annotator("rgb")
ann.attach([rp])
for _ in range(3):
    rep.orchestrator.step(rt_subframes=args.subframes)
img = np.asarray(ann.get_data())[..., :3]
dst = OUT / f"{args.set}_third_isaac.png"
Image.fromarray(img).save(dst)
json.dump({"K": K.tolist(), "T_world_cam_opencv": Tc.tolist(), "width": W, "height": H, "eye": args.eye,
           "target": args.target, "fov_deg": args.fov, "table_top_z_m": z_top},
          open(OUT / f"{args.set}_third_cam.json", "w"), indent=2)
print(f"[fig5-third] {img.shape} mean {img.mean():.1f} → {dst}", flush=True)
app.close()
