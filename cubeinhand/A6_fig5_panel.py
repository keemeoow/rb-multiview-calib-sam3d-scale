#!/usr/bin/env python3
"""
A6_fig5_panel.py — 개요 그림 ⑤ Real to sim 의 오른쪽 그림 교체: 2행(peg-hole, 머그+칫솔) × 2열(실제 사진 | Isaac Sim)

행마다 같은 카메라(cam1: 로봇 base 가 보이는 고정캠) · 같은 크롭.
  실제  = trials/<set>/<cam>/rgb.png (왜곡 보정 + 주점 정렬 K_sim, 렌더와 픽셀 일치)
  Isaac = A6_fig5_render.py 결과 (같은 USD 카메라)
두 장 모두 같은 투영으로 표시: 물체 추정 포즈 축 (빨강 x, 초록 y, 파랑 z), 로봇 base 좌표축 {R},
화면 밖 다른 카메라는 크롭 가장자리에 방향 표시 (카메라 아이콘 + 이름).
크롭 = 물체 + 로봇 base 를 모두 담는 최소 상자 (배경 최소화), 칸 비율에 맞춰 넓힘.

출력 (--out, 기본 outputs/fig5_real2sim/)
  panel5_cells.png          칸 4개만 (투명 배경, 원 그림 좌표 365×309 의 --ss 배)
  panel5.png                열 제목 포함 (원 그림 배경색)
  <svg 이름>_panel5.svg     원 SVG 복사본: '4 Additional edits' 층에 옛 그림 가림 + 새 그림 + 열 제목(편집 가능 글자)
  <svg 이름>_panel5.png     원 PNG(2048×1231)에 합성한 래스터 미리보기
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
from pathlib import Path

import cv2
import numpy as np
import trimesh
import yaml
from PIL import Image, ImageDraw, ImageFont

THIS = Path(__file__).resolve().parent
REPO = THIS.parent
FONT_B = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"   # Arial 호환 (SVG 글꼴 = Arial)

# 원 그림(2048×1231) 안 ⑤ 오른쪽 그림 자리
OLD = (1654, 816, 2020, 1126)            # 옛 그림 픽셀 범위 (+1)
BOX = (1642, 806, 2034, 1138)            # 새 그림 자리: 옛 그림 + 주변 빈 여백 (⇒ 끝 x 1628, 노란 띠 y 1152, 패널 테두리 x 2043)
HDR = 0                                  # 열 제목 줄 없음 (위 칸 모서리 라벨)
GAP = 4
LAB = 14                                 # 모서리 라벨 글자 크기 (원 그림 px)
TXT = (0x40, 0x47, 0xA9)                 # ⑤ 글자색 #4047a9
BG = (250, 250, 254)
AX = [(230, 30, 30), (20, 170, 40), (30, 80, 235)]


def font(sz):
    return ImageFont.truetype(FONT_B, sz)


def project(K, W, P):
    P = np.atleast_2d(P)
    Pc = P @ W[:3, :3].T + W[:3, 3]
    uv = Pc @ K.T
    return uv[:, :2] / uv[:, 2:3], Pc[:, 2]


def fit_box(pts, img_wh, aspect, pad):
    x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    w, h = x1 - x0, y1 - y0
    x0 -= pad * w; x1 += pad * w; y0 -= pad * h; y1 += pad * h
    w, h = x1 - x0, y1 - y0
    if w / h < aspect:
        d = (aspect * h - w) / 2; x0 -= d; x1 += d
    else:
        d = (w / aspect - h) / 2; y0 -= d; y1 += d
    W_, H_ = img_wh
    w, h = x1 - x0, y1 - y0
    if w > W_ or h > H_:                       # 영상보다 크면 줄임
        s = min(W_ / w, H_ / h); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        w, h = w * s, h * s; x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
    sx = max(0, -x0) - max(0, x1 - W_); sy = max(0, -y0) - max(0, y1 - H_)
    return np.array([x0 + sx, y0 + sy, x1 + sx, y1 + sy])


def arrow(d, p, q, col, wdt):
    p, q = np.asarray(p, float), np.asarray(q, float)
    v = q - p; n = np.linalg.norm(v)
    if n < 1:
        return
    u = v / n; hl = min(4.2 * wdt, 0.45 * n); hw = 2.0 * wdt
    b = q - hl * u; o = np.array([-u[1], u[0]])
    d.line([tuple(p), tuple(b)], fill=col, width=wdt)
    d.polygon([tuple(q), tuple(b + hw * o), tuple(b - hw * o)], fill=col)


def cam_icon(d, c, size, ang, col=(40, 40, 40)):
    """카메라 아이콘 (몸통 + 렌즈), 렌즈가 ang 방향 (화면 안쪽)을 봄."""
    c = np.asarray(c, float); u = np.array([np.cos(ang), np.sin(ang)]); o = np.array([-u[1], u[0]])
    L, Wd = size, 0.7 * size
    body = [c - 0.5 * L * u - 0.5 * Wd * o, c + 0.2 * L * u - 0.5 * Wd * o, c + 0.2 * L * u + 0.5 * Wd * o, c - 0.5 * L * u + 0.5 * Wd * o]
    lens = [c + 0.2 * L * u - 0.18 * Wd * o, c + 0.55 * L * u - 0.38 * Wd * o, c + 0.55 * L * u + 0.38 * Wd * o, c + 0.2 * L * u + 0.18 * Wd * o]
    d.polygon([tuple(x) for x in body], fill=col, outline=(255, 255, 255), width=max(1, int(size * 0.08)))
    d.polygon([tuple(x) for x in lens], fill=col, outline=(255, 255, 255), width=max(1, int(size * 0.08)))


def robot_icon(d, c, size, col=(40, 40, 40)):
    """로봇 팔 아이콘 (받침 + 두 링크 + 집게), 중심 c, 높이 size."""
    x, y = c; h = size; w_ = max(2, int(h * 0.13))
    o = (255, 255, 255)
    base = [x - 0.32 * h, y + 0.38 * h, x + 0.32 * h, y + 0.5 * h]
    j0 = (x - 0.12 * h, y + 0.38 * h); j1 = (x - 0.22 * h, y - 0.12 * h); j2 = (x + 0.28 * h, y - 0.38 * h); j3 = (x + 0.36 * h, y - 0.08 * h)
    for pa, pb in ((j0, j1), (j1, j2), (j2, j3)):
        d.line([pa, pb], fill=o, width=w_ + 4)
    d.rectangle(base, fill=col, outline=o, width=2)
    for pa, pb in ((j0, j1), (j1, j2), (j2, j3)):
        d.line([pa, pb], fill=col, width=w_)
    for j in (j1, j2):
        r = 0.6 * w_
        d.ellipse([j[0] - r, j[1] - r, j[0] + r, j[1] + r], fill=o)


def label(d, xy, s, sz, anchor="la", fg=(20, 20, 20)):
    d.text(xy, s, font=font(sz), fill=fg, anchor=anchor, stroke_width=max(2, sz // 7), stroke_fill=(255, 255, 255))


def clean_background(cell, obj_masks, row):
    """실사진 칸: 테이블 면(+물체)만 남기고 나머지(테이블 너머 배경)를 단색으로. 테이블 = 물체 주변 색과 비슷하고 아래쪽과 이어진 영역."""
    h, w = cell.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(cell, (0, 0), 3), cv2.COLOR_RGB2LAB).astype(np.float32)
    om = np.zeros((h, w), np.uint8)
    for m in obj_masks:
        om |= m
    ring = (cv2.dilate(om, np.ones((61, 61), np.uint8)) > 0) & (cv2.dilate(om, np.ones((21, 21), np.uint8)) == 0)
    ref = np.median(lab[ring], 0) if ring.any() else np.median(lab[-h // 4:], (0, 1))
    dist = np.linalg.norm((lab - ref) * np.array([0.5, 1.0, 1.0]), axis=2)       # 밝기 차는 덜 봄 (그림자·조명 기울기)
    tab = (dist < row.get("bg_tol", 14)).astype(np.uint8)
    tab = cv2.morphologyEx(tab, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lb = cv2.connectedComponents(tab)
    keep = np.zeros_like(tab)
    for k in set(lb[-3:, :].ravel().tolist()) - {0}:                              # 아래 가장자리에 닿은 성분 = 테이블
        keep |= (lb == k).astype(np.uint8)
    # 위쪽 경계 = 열마다 가장 위 테이블 화소 (아래는 모두 테이블: 그림자·반사 구멍 채움). 물체가 가린 열은 양옆에서 보간
    has = keep.any(0) & ~om.any(0)
    xs = np.arange(w)
    top = np.interp(xs, xs[has], keep.argmax(0)[has]) if has.any() else np.full(w, h, float)
    top = cv2.medianBlur(top.astype(np.float32).reshape(1, -1), 5).ravel() if w > 5 else top
    top = np.convolve(np.pad(top, 15, mode="edge"), np.ones(31) / 31, mode="valid")[:w]   # 경계선 부드럽게
    yy = np.arange(h)[:, None]
    alpha = np.clip((yy - top[None, :]) / 3.0 + 0.5, 0, 1)                         # 3 px 페더
    obj_a = cv2.GaussianBlur(cv2.erode(om, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.0)
    alpha = np.maximum(alpha, obj_a)                                                # 테이블 경계 위로 솟은 물체는 살림
    bg = np.array(row.get("bg_rgb", (238, 238, 240)), np.float32)
    return (cell * alpha[..., None] + bg * (1 - alpha[..., None])).astype(np.uint8)


def make_row(row, cell_wh, ss, out_dir, avoid=None):
    """avoid: 칸별 아이콘 금지 사각형 [(x0,y0,x1,y1) 칸 px] (모서리 라벨 자리)."""
    pkg, S, cam = REPO / row["pkg"], row["set"], row["cam"]
    td = pkg / "trials" / S
    cams = yaml.safe_load(open(td / "cameras.yaml"))["cameras"]
    K = np.array(cams[cam]["K_sim"]); W = np.linalg.inv(np.array(cams[cam]["T_world_cam_opencv"]))
    real = np.asarray(Image.open(td / cam / "rgb.png").convert("RGB"))
    third = row.get("sim_view") == "third"                  # 3인칭 sim (A6_fig5_render_third.py) / 같은 시점 sim (A6_fig5_render.py)
    sp = out_dir / (f"{S}_third_isaac.png" if third else f"{S}_{cam}_isaac.png")
    if sp.is_file():
        sim = np.asarray(Image.open(sp).convert("RGB"))
    else:                                                    # 렌더 전 배치 확인용
        print(f"[WARN] {sp} 없음 → 회색 자리표시")
        sim = np.full_like(np.asarray(Image.open(td / cam / "rgb.png").convert("RGB")), 160)
    if third:
        tc = json.load(open(out_dir / f"{S}_third_cam.json"))
        K3, W3 = np.array(tc["K"]), np.linalg.inv(np.array(tc["T_world_cam_opencv"]))
    H, Wd = real.shape[:2]

    objs, crop_pts = [], []
    for pj in sorted((td / "poses").glob("*.json")):
        o = pj.stem
        T = np.array(json.load(open(pj))["T_world_obj"])
        V = np.asarray(trimesh.load(pkg / "objects" / o / f"{o}.glb", force="mesh").vertices)
        Vw = V @ T[:3, :3].T + T[:3, 3]
        uv, _ = project(K, W, Vw); crop_pts.append(uv)
        c_o = (V.max(0) + V.min(0)) / 2
        objs.append((o, T[:3, :3] @ c_o + T[:3, 3], T[:3, :3]))
    Lb = row.get("base_axis_m", 0.10)
    base_uv, _ = project(K, W, np.vstack([np.zeros(3), Lb * np.eye(3)]))
    if row.get("include_base"):
        crop_pts.append(base_uv)
    box = fit_box(np.vstack(crop_pts), (Wd, H), cell_wh[0] / cell_wh[1], row.get("pad", 0.10))
    if row.get("top_pad") is not None:                     # 위 여백을 줄여 배경(테이블 너머)을 덜 담음: 크롭을 아래로
        ymin = np.vstack(crop_pts[:len(objs)])[:, 1].min()
        h_ = box[3] - box[1]
        y0 = float(np.clip(ymin - row["top_pad"] * h_, 0, H - h_))
        box = np.array([box[0], y0, box[2], y0 + h_])
    if row.get("box"):
        box = np.array(row["box"], float)
    sc = cell_wh[0] * ss / (box[2] - box[0])

    def to_cell(uv):
        return (np.asarray(uv) - box[:2]) * sc

    other = []
    for cid, c in cams.items():
        if cid == cam:
            continue
        uv, z = project(K, W, np.array(c["T_world_cam_opencv"])[:3, 3])
        if z[0] > 0:
            other.append((cid, to_cell(uv[0])))

    out = []
    masks = []
    for mp in sorted((td / cam).glob("mask_*.png")):
        masks.append(np.asarray(Image.open(mp).convert("L")) > 127)
    for idx, img in enumerate((real, sim)):
        cw, ch = int(round(cell_wh[0] * ss)), int(round(cell_wh[1] * ss))
        wdt = max(2, int(round(row.get("axis_w", 1.3) * ss)))
        Lo = row.get("obj_axis_m", 0.04)
        if idx == 1 and third:                               # 3인칭: 전체 영상을 칸에 맞춤 (렌더 비율 = 칸 비율), 로봇·카메라는 장면에 있음
            im = Image.fromarray(cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)); d = ImageDraw.Draw(im)
            s3 = cw / img.shape[1]
            for o, p, R in objs:
                uv = project(K3, W3, np.vstack([p, p + Lo * R.T[0], p + Lo * R.T[1], p + Lo * R.T[2]]))[0] * s3
                for k in range(3):
                    arrow(d, uv[0], uv[k + 1], AX[k], max(2, int(wdt * row.get("third_axis_w", 0.8))))
            out.append(im)
            continue
        x0, y0, x1, y1 = box
        M = np.array([[sc, 0, -x0 * sc], [0, sc, -y0 * sc]])
        cell = cv2.warpAffine(img, M, (cw, ch), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        if idx == 0 and row.get("clean_bg"):
            mk = [cv2.warpAffine(m.astype(np.uint8), M, (cw, ch), flags=cv2.INTER_NEAREST) for m in masks]
            cell = clean_background(cell, mk, row)
        im = Image.fromarray(cell); d = ImageDraw.Draw(im)
        # 로봇 base: 크롭 안이면 좌표축, 밖이면 가장자리에 로봇 아이콘 (방향 표시)
        b = to_cell(base_uv)
        ctr = np.array([cw / 2, ch / 2]); m = row.get("icon", 0.065) * min(cw, ch); placed = []
        av = (avoid or [None, None])[len(out)]
        if 0 <= b[0][0] < cw and 0 <= b[0][1] < ch:
            for k in range(3):
                arrow(d, b[0], b[k + 1], AX[k], wdt + 1)
            d.ellipse([b[0][0] - 1.6 * wdt, b[0][1] - 1.6 * wdt, b[0][0] + 1.6 * wdt, b[0][1] + 1.6 * wdt], fill=(255, 255, 255), outline=(0, 0, 0))
        else:
            v = b[0] - ctr
            t = min((cw / 2 - 1.3 * m) / abs(v[0]) if v[0] else 1e9, (ch / 2 - 1.3 * m) / abs(v[1]) if v[1] else 1e9)
            placed.append(ctr + t * v)
            robot_icon(d, ctr + t * v, 2.0 * m)
        fs = int(round(row.get("font", 8) * ss))
        bl = row.get("base_label_dxy", (-5, 5))                 # 기본: base 원점 왼쪽 아래
        if row.get("text_labels"):                              # 칸이 작아 기본은 글자 없음 (그림 기호만)
            label(d, (b[0][0] + bl[0] * ss, b[0][1] + bl[1] * ss), "Robot base", fs, anchor="rt" if bl[0] < 0 else "lt")
        # 물체 포즈 축
        for o, p, R in objs:
            uv = to_cell(project(K, W, np.vstack([p, p + Lo * R.T[0], p + Lo * R.T[1], p + Lo * R.T[2]]))[0])
            for k in range(3):
                arrow(d, uv[0], uv[k + 1], AX[k], wdt)
        # 화면 밖 카메라: 가장자리에 아이콘 + 이름
        for cid, p in other:
            if row.get("cams") and cid not in row["cams"]:
                continue
            v = p - ctr
            inside = 0 <= p[0] < cw and 0 <= p[1] < ch
            if inside:
                q = p
            else:
                t = min((cw / 2 - m) / abs(v[0]) if v[0] else 1e9, (ch / 2 - m) / abs(v[1]) if v[1] else 1e9)
                q = ctr + t * v
            for _ in range(20):                      # 다른 아이콘과 겹치면 가장자리를 따라 밀기
                in_av = av is not None and av[0] - m < q[0] < av[2] + m and av[1] - m < q[1] < av[3] + m
                if not in_av and all(np.linalg.norm(q - u) > 2.4 * m for u in placed):
                    break
                q = q + (np.array([0, 1.0]) if (q[0] < 1.5 * m or q[0] > cw - 1.5 * m) else np.array([-1.0, 0])) * 0.6 * m
            placed.append(q)
            ang = np.arctan2(-v[1], -v[0])          # 렌즈 = 화면 안쪽
            cam_icon(d, q, 1.25 * m, ang)
            nm = cid.replace("cam", "Cam")
            ax_ = "lm" if q[0] < cw / 2 else "rm"
            off = (0.85 * m if ax_ == "lm" else -0.85 * m)
            ty = q[1] + (0.9 * m if q[1] < 1.5 * m else (-0.9 * m if q[1] > ch - 1.5 * m else 0))
            if row.get("text_labels"):
                label(d, (q[0] + off, ty), nm, fs, anchor=ax_)
        out.append(im)
    print(f"[fig5] {S} {cam} crop {np.round(box).astype(int).tolist()} (영상 {Wd}×{H}), 물체 {[o for o, *_ in objs]}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, default=THIS / "configs_fig5_rows.yaml")
    ap.add_argument("--svg", type=Path, default=Path("/home/jysim/*jiwoo/realtosim_ral_review.svg"))
    ap.add_argument("--out", type=Path, default=REPO / "outputs" / "fig5_real2sim")
    ap.add_argument("--ss", type=int, default=4, help="원 그림 대비 해상도 배수")
    args = ap.parse_args()
    rows = yaml.safe_load(open(args.rows))["rows"]
    ss = args.ss
    bw, bh = BOX[2] - BOX[0], BOX[3] - BOX[1]
    cell = ((bw - GAP) / 2, (bh - HDR - GAP) / 2)
    cells = Image.new("RGBA", (bw * ss, (bh - HDR) * ss), (0, 0, 0, 0))
    heads = ("Real", "Isaac Sim")
    dd = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    lab_wh = []
    for s_ in heads:
        l, t, r_, b = dd.textbbox((0, 0), s_, font=font(LAB * ss), anchor="lt")
        lab_wh.append(((r_ - l) / ss + 0.7 * LAB, (b - t) / ss + 0.45 * LAB))
    for r, row in enumerate(rows):
        avoid = [(0, 0, w * ss, h * ss) for w, h in lab_wh] if r == 0 else None
        pair = make_row(row, cell, ss, args.out, avoid)
        for c, im in enumerate(pair):
            cells.paste(im, (int(round(c * (cell[0] + GAP) * ss)), int(round(r * (cell[1] + GAP) * ss))))
    args.out.mkdir(parents=True, exist_ok=True)
    cells.save(args.out / "panel5_cells.png")

    panel = Image.new("RGB", (bw * ss, bh * ss), BG)
    panel.paste(cells, (0, HDR * ss), cells)
    d = ImageDraw.Draw(panel)
    labs = []                                                # (x, y, w, h, 글자) 원 그림 좌표, 위 칸 왼쪽 위 모서리에 딱 붙임
    for c, (s_, (pw, ph)) in enumerate(zip(heads, lab_wh)):
        x = BOX[0] + c * (cell[0] + GAP); y = BOX[1] + HDR
        labs.append((x, y, pw, ph, s_))
        d.rectangle([(x - BOX[0]) * ss, (y - BOX[1]) * ss, (x - BOX[0] + pw) * ss, (y - BOX[1] + ph) * ss], fill=(255, 255, 255))
        d.text(((x - BOX[0] + pw / 2) * ss, (y - BOX[1] + ph / 2) * ss), s_, font=font(LAB * ss), fill=TXT, anchor="mm")
    panel.save(args.out / "panel5.png")

    # SVG: 원 파일은 그대로, 복사본에 새 층 내용 추가
    svg = args.svg.read_text()
    m = re.search(r'xlink:href="data:image/png;base64,([^"]+)"', svg)
    orig = Image.open(io.BytesIO(base64.b64decode(m.group(1)))).convert("RGBA")
    buf = io.BytesIO(); cells.save(buf, "PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode()
    add = (f'\n    <g id="panel5-real-vs-sim" inkscape:label="Panel 5 real vs Isaac Sim (A6_fig5_panel.py)">\n'
           f'      <rect id="panel5-old-image-cover" x="{OLD[0] - 3}" y="{OLD[1] - 3}" width="{OLD[2] - OLD[0] + 6}" height="{OLD[3] - OLD[1] + 6}" fill="#fafafe" />\n'
           f'      <image id="panel5-real-vs-sim-cells" x="{BOX[0]}" y="{BOX[1] + HDR}" width="{bw}" height="{bh - HDR}" '
           f'preserveAspectRatio="none" xlink:href="data:image/png;base64,{b64}" />\n'
           f'      <g id="panel5-corner-labels" font-family="Arial, Helvetica, sans-serif" font-size="{LAB}" font-weight="700" fill="#4047a9" text-anchor="middle">\n'
           + "".join(f'        <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="#ffffff" />\n'
                     f'        <text x="{x + w / 2:.1f}" y="{y + h / 2 + 0.36 * LAB:.1f}">{t}</text>\n' for x, y, w, h, t in labs)
           + '      </g>\n    </g>\n  ')
    key = '<g id="additional-edits" inkscape:groupmode="layer" inkscape:label="4 Additional edits" />'
    if key in svg:
        svg2 = svg.replace(key, key[:-3] + '>' + add + '</g>')
    else:
        raise SystemExit("SVG 에 '4 Additional edits' 빈 층이 없음 — 원 파일 구조 확인 필요")
    dst_svg = args.out / f"{args.svg.stem}_panel5.svg"
    dst_svg.write_text(svg2)

    # 래스터 미리보기 (원 해상도)
    prev = orig.copy()
    ImageDraw.Draw(prev).rectangle([OLD[0] - 3, OLD[1] - 3, OLD[2] + 2, OLD[3] + 2], fill=(0xFA, 0xFA, 0xFE, 255))
    small = panel.resize((bw, bh), Image.LANCZOS)
    prev.paste(small, (BOX[0], BOX[1]))
    prev.convert("RGB").save(args.out / f"{args.svg.stem}_panel5.png")
    big = orig.resize((orig.width * 2, orig.height * 2), Image.LANCZOS)   # 2배 미리보기 (⑤ 부분만 실제 고해상도)
    ImageDraw.Draw(big).rectangle([2 * (OLD[0] - 3), 2 * (OLD[1] - 3), 2 * (OLD[2] + 2), 2 * (OLD[3] + 2)], fill=(0xFA, 0xFA, 0xFE, 255))
    big.paste(panel.resize((2 * bw, 2 * bh), Image.LANCZOS), (2 * BOX[0], 2 * BOX[1]))
    big.convert("RGB").save(args.out / f"{args.svg.stem}_panel5_2x.png")
    print(f"[OK] {args.out}/panel5.png, {dst_svg.name}, {args.svg.stem}_panel5.png")


if __name__ == "__main__":
    main()
