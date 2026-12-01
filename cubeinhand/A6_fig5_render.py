#!/usr/bin/env python3
"""
A6_fig5_render.py — 개요 그림 ⑤ Real to sim 용 Isaac Sim 렌더 (실제 카메라 시점 그대로, 넓은 격자 바닥)

A6_isaac_render.py 와 같은 장면·카메라 (scene.usda, USD 카메라 = K_sim + 실측 외부 파라미터 → 실사진 trials/<set>/<cam>/rgb.png 와 픽셀 일치).
그림용 변경은 세션 레이어에만 (scene.usda 파일은 그대로):
  - 돔 + 방향 조명 (A6_isaac_render.py 와 같은 값)
  - 테이블 판(0.8 m) 숨기고 같은 높이에 3 m × 3 m 바닥 + 10 cm 격자 무늬 (색 = 물체 주변 테이블 사진 색 중앙값)
    → 크롭에 로봇 base 쪽까지 들어가도 바닥이 끊기지 않음. 로봇 몸체는 없음 (Zeus i611 모델 없음, 그림에서 base 좌표축만 표시)
물체 메쉬·자세는 패키지 그대로. 물리 안 돌림.
출력: <out>/<set>_<cam>_isaac.png

실행 (env_isaaclab, 세트마다 따로):
  OMNI_KIT_ACCEPT_EULA=YES LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 \
    ~/miniconda3/envs/env_isaaclab/bin/python cubeinhand/A6_fig5_render.py --pkg outputs/sim_cubeinhand --set set1 --cam cam1
"""
import argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--pkg", required=True)
ap.add_argument("--set", required=True)
ap.add_argument("--cam", default="cam1")
ap.add_argument("--subframes", type=int, default=48)
ap.add_argument("--ground_m", type=float, default=3.0)
ap.add_argument("--grid_m", type=float, default=0.10)
ap.add_argument("--out", default="")
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402
app = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
PKG = Path(args.pkg)
TD = PKG / "trials" / args.set
OUT = Path(args.out) if args.out else REPO / "outputs" / "fig5_real2sim"
OUT.mkdir(parents=True, exist_ok=True)
cams = yaml.safe_load(open(TD / "cameras.yaml"))["cameras"]

# 테이블 색: 물체 주변 사진 색 중앙값
ring = []
for cid in [args.cam]:                                  # 바닥 색 = 렌더하는 카메라 사진 (같은 칸에서 비교)
    img = np.asarray(Image.open(TD / cid / "rgb.png").convert("RGB"))
    mk = np.zeros(img.shape[:2], np.uint8)
    for mp in (TD / cid).glob("mask_*.png"):
        mk |= (np.asarray(Image.open(mp).convert("L")) > 127).astype(np.uint8)
    far = cv2.dilate(mk, np.ones((121, 121), np.uint8)); near = cv2.dilate(mk, np.ones((31, 31), np.uint8))
    ring.append(img[(far > 0) & (near == 0)])
tab = np.median(np.vstack(ring), 0)
# 격자 무늬 텍스처 (한 칸 = grid_m): 바탕 = 테이블 색, 선 = 조금 밝게
T = 256
tex = np.tile(tab.astype(np.uint8), (T, T, 1))
line = np.clip(tab * 0.90 + 255 * 0.10, 0, 255).astype(np.uint8)
w = 2
tex[:w, :] = line; tex[-w:, :] = line; tex[:, :w] = line; tex[:, -w:] = line
tex_path = OUT / f"_grid_{args.set}.png"
Image.fromarray(tex).save(tex_path)

ctx = omni.usd.get_context()
ctx.open_stage(str(TD / "scene.usda"))
for _ in range(10):
    app.update()
stage = ctx.get_stage()
stage.SetEditTarget(stage.GetSessionLayer())

dome = UsdLux.DomeLight.Define(stage, "/World/RenderLights/Dome")
dome.CreateIntensityAttr(320.0)
sun = UsdLux.DistantLight.Define(stage, "/World/RenderLights/Sun")
sun.CreateIntensityAttr(900.0); sun.CreateAngleAttr(25.0)
sun.AddRotateXYZOp().Set(Gf.Vec3f(-35.0, 20.0, 0.0))

# 테이블 윗면 높이 (패키지 Table = 큐브, transform z 중심 + 두께/2)
tab_prim = stage.GetPrimAtPath("/World/Table")
M = UsdGeom.Xformable(tab_prim).ComputeLocalToWorldTransform(0)
z_top = float(M.ExtractTranslation()[2] + 0.5 * M.GetRow3(2).GetLength())
cx, cy = float(M.ExtractTranslation()[0]), float(M.ExtractTranslation()[1])
UsdGeom.Imageable(tab_prim).MakeInvisible()

# 넓은 바닥 (UV 로 격자 반복)
G = args.ground_m / 2
gx, gy = cx - 0.3, cy                       # 로봇 base(원점) 쪽까지 덮도록 약간 이동
ground = UsdGeom.Mesh.Define(stage, "/World/RenderGround")
pts = [(gx - G, gy - G, z_top), (gx + G, gy - G, z_top), (gx + G, gy + G, z_top), (gx - G, gy + G, z_top)]
ground.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
ground.CreateFaceVertexCountsAttr([4]); ground.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
ground.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4); ground.SetNormalsInterpolation("vertex")
n = args.ground_m / args.grid_m
st = UsdGeom.PrimvarsAPI(ground).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
st.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(n, 0), Gf.Vec2f(n, n), Gf.Vec2f(0, n)]))

mat = UsdShade.Material.Define(stage, "/World/RenderLooks/GroundMat")
sh = UsdShade.Shader.Define(stage, "/World/RenderLooks/GroundMat/Surf")
sh.CreateIdAttr("UsdPreviewSurface")
sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95)
sh.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
sh.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
rd = UsdShade.Shader.Define(stage, "/World/RenderLooks/GroundMat/StReader")
rd.CreateIdAttr("UsdPrimvarReader_float2")
rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
tx = UsdShade.Shader.Define(stage, "/World/RenderLooks/GroundMat/Tex")
tx.CreateIdAttr("UsdUVTexture")
tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(tex_path))
tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(mat)
for _ in range(10):
    app.update()
print(f"[fig5] {args.set} table top z {z_top:.4f} m, color sRGB {np.round(tab).astype(int).tolist()}", flush=True)

c = cams[args.cam]
rp = rep.create.render_product(f"/World/Cameras/{args.cam}", (int(c["width"]), int(c["height"])))
ann = rep.AnnotatorRegistry.get_annotator("rgb")
ann.attach([rp])
for _ in range(3):
    rep.orchestrator.step(rt_subframes=args.subframes)
img = np.asarray(ann.get_data())[..., :3]
dst = OUT / f"{args.set}_{args.cam}_isaac.png"
Image.fromarray(img).save(dst)
print(f"[fig5] {img.shape} mean {img.mean():.1f} → {dst}", flush=True)
app.close()
