#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手写签名照片增强工具  (Signature Photo Enhancer)
================================================

专门处理"多人手写签名的拍照件"：
  去纸张明暗不均 / 去阴影 / 去纸纹噪点 / 提黑字迹 / 自动裁边 / 统一尺寸

四种输出模式：
  clean       (默认) 白底黑字，边缘柔和，可直接贴进 Word、打印
  transparent 透明底 PNG，黑色字迹，可直接盖在电子文件上（电子签名）
  gray        灰度增强，保留笔压浓淡层次，用于存档
  bin         纯黑白二值，文件最小、最锐利，适合打印与 OCR

典型用法（命令行或 BAT 拖拽）：
  python enhance_signature.py 张三.jpg 李四.jpg
  python enhance_signature.py "D:/签名原图" --mode transparent
  python enhance_signature.py 张三.jpg --mode clean --size 1200 --color

依赖：numpy, opencv-python, pillow
"""

from __future__ import annotations

import os
import sys
import time
import argparse
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageOps, ImageDraw, ImageFont

# ----------------------------------------------------------------------------
# 常量
# ----------------------------------------------------------------------------

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".jfif"}
HEIF_SUPPORT = False
try:                                    # iPhone 的 HEIC 需要额外的一个小包，装了就能读
    import pillow_heif
    pillow_heif.register_heif_opener()
    IMG_EXTS |= {".heic", ".heif"}
    HEIF_SUPPORT = True
except Exception:
    pass
OUT_DIR_NAME = "_enhanced"

MODES = ("clean", "transparent", "gray", "bin")

MAX_SIDE = 2800        # 超过此边长的照片先缩放，签名不需要更高分辨率
DENOISE_H = 6          # 非局部均值降噪强度
ALPHA_FLOOR = 0.10     # 墨迹透明度下限，低于此值视为纸张噪声直接清零
BIN_THRESHOLD = 0.45   # bin 模式的二值化阈值

# 各模式的中文说明，用于报告
MODE_DESC = {
    "clean": "白底黑字（柔和边缘）",
    "transparent": "透明底黑字（电子签名）",
    "gray": "灰度增强（保留笔压）",
    "bin": "纯黑白二值",
}


# ----------------------------------------------------------------------------
# 输出编码：cmd 里中文不乱码
# ----------------------------------------------------------------------------

def _init_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


# ----------------------------------------------------------------------------
# 读图
# ----------------------------------------------------------------------------

def load_rgb(path: Path) -> np.ndarray:
    """读入任意图片，统一转成 RGB 的 numpy 数组（已按 EXIF 摆正、透明底铺白）。"""
    im = Image.open(path)
    try:
        im = ImageOps.exif_transpose(im)   # 手机竖拍方向修正
    except Exception:
        pass

    if im.mode == "CMYK":
        im = im.convert("RGB")
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        canvas = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(canvas, im)
    im = im.convert("RGB")
    return np.array(im)


def limit_size(rgb: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    h, w = rgb.shape[:2]
    long_side = max(h, w)
    if long_side <= max_side:
        return rgb
    scale = max_side / float(long_side)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return cv2.resize(rgb, new_size, interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------
# 核心：光照均一化（去阴影/去明暗渐变）
# ----------------------------------------------------------------------------

def _paper_map(gray: np.ndarray, blocks: int = 60, pct: float = 72.0) -> np.ndarray:
    """
    估计每个位置"纸张本该有多亮"。
    做法：切成小方块，每块取偏高的分位数当纸张亮度（字迹是暗的，占不满一块），
    再在块网格上取 3×3 局部最大值 + 平滑插值回原尺寸。
    这是纯统计估计，周围是暗的也不会把纸张算暗，因此四角、纸边都不会出现假墨斑；
    代价是遇到极硬的光影边界时，边界附近约一格宽会略微"过白"，字迹略淡（可接受）。
    """
    h, w = gray.shape[:2]
    bs = max(8, int(round(max(h, w) / float(max(blocks, 8)))))
    ph = (-h) % bs
    pw = (-w) % bs
    padded = cv2.copyMakeBorder(gray, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
    gh, gw = padded.shape[0] // bs, padded.shape[1] // bs

    tiles = (padded.reshape(gh, bs, gw, bs)
                   .transpose(0, 2, 1, 3)
                   .reshape(gh, gw, bs * bs))
    grid = np.percentile(tiles, pct, axis=2).astype(np.float32)

    grid = cv2.dilate(grid, np.ones((3, 3), np.uint8))    # 吃住密集笔画区，别把墨算成纸
    grid = cv2.GaussianBlur(grid, (0, 0), 1.0)

    paper = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.maximum(paper, 8.0)


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """
    光照均一化：连续两遍"除以纸张亮度图"。
    第一遍吃掉整体暗角/渐变，第二遍吃掉残余的局部阴影（手影、书脊、台灯亮斑）。
    结果是：不管原照片多灰多黄多暗，纸张一律变成 255，字迹保持相对浓淡。
    """
    g = gray.astype(np.float32)
    n1 = np.clip(g / _paper_map(gray) * 255.0, 0, 255)
    n2 = np.clip(n1 / _paper_map(n1.astype(np.uint8)) * 255.0, 0, 255)
    return n2.astype(np.uint8)


# ----------------------------------------------------------------------------
# 核心：墨迹透明度图（软边缘，不是硬二值）
# ----------------------------------------------------------------------------

def build_alpha(gray: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """
    由灰度图生成 0-1 的墨迹遮罩：
    纸=0，浓墨=1，笔锋边缘是中间值，所以放大后依然平滑、不像二值化那样锯齿。
    基准取"纸张残余暗度"的中位数而非固定阈值，照片整体偏灰也不会误判出灰雾。
    """
    g = gray.astype(np.float32)
    dark = 1.0 - g / 255.0              # 纸≈0，墨≈0.7+

    base = float(np.percentile(dark, 45))     # 纸张那一片的基准暗度
    deep = float(np.percentile(dark, 99.5))   # 最深的那批像素
    span = max(deep - base, 0.10)
    if span < 0.18:                           # 字迹很淡时给个最小动态范围，避免噪声被放大
        span = 0.18

    alpha = np.clip((dark - base) / span, 0.0, 1.0)
    # 去掉纸张本身的灰色噪声底，再把剩余部分拉回 0-1
    alpha = np.clip((alpha - ALPHA_FLOOR) / (1.0 - ALPHA_FLOOR), 0.0, 1.0)
    alpha = np.power(alpha, 0.9) * strength      # 0.9 让细笔更实，strength 调浓淡
    return np.clip(alpha, 0.0, 1.0)


def despeckle(alpha: np.ndarray) -> np.ndarray:
    """清掉孤立的小黑点（纸张纤维、灰尘、JPEG 噪点），保留笔画本身。"""
    mask = (alpha > 0.30).astype(np.uint8)
    if mask.sum() == 0:
        return alpha

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    h, w = alpha.shape[:2]
    min_area = max(5, int(h * w * 5e-6))
    keep = np.ones(n, dtype=bool)
    keep[0] = False
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            keep[i] = False
    if keep.all():
        return alpha
    drop = ~keep[labels]
    out = alpha.copy()
    out[drop] = 0.0
    return out


# ----------------------------------------------------------------------------
# 裁边
# ----------------------------------------------------------------------------

def strip_frame_lines(alpha: np.ndarray) -> np.ndarray:
    """
    去掉"贯穿画面的细长直线"——纸张边缘、桌边、硬阴影分界线常见这种结构。
    判据：单个连通块又长又薄（长度 >= 0.35 画幅、厚度 <= 2% 画幅）。
    手写笔画做不到这种细长比，所以不会被误删。
    """
    h, w = alpha.shape[:2]
    mask = (alpha > 0.5).astype(np.uint8)
    if int(mask.sum()) == 0:
        return alpha

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return alpha

    long_lim, thin_lim = 0.35 * max(h, w), 0.02 * max(h, w)
    drop = np.zeros(n, dtype=bool)
    for i in range(1, n):
        bw = float(stats[i, cv2.CC_STAT_WIDTH])
        bh = float(stats[i, cv2.CC_STAT_HEIGHT])
        if max(bw, bh) >= long_lim and min(bw, bh) <= thin_lim:
            drop[i] = True

    if not drop.any():
        return alpha
    dropped = float(alpha[drop[labels]].sum())
    if dropped > float(alpha.sum()) * 0.6:      # 要擦掉的超过六成，宁可不动
        return alpha
    band = cv2.dilate(drop[labels].astype(np.uint8), np.ones((5, 5), np.uint8))
    out = alpha.copy()
    out[band > 0] = 0.0          # 连抗锯齿的虚边一起去掉，否则投影时仍会留一条灰痕
    return out


def detect_paper_region(gray: np.ndarray, alpha: np.ndarray):
    """
    找出"纸"的范围。手机拍照常常把桌面/手/衣服一起拍进去，那些深色区域会被
    当成墨，最后变成一大块黑框。这里用 Otsu 把最亮的大块区域认作纸张，
    并做三重否决（面积太小、与周边亮度差不够、把字迹切在外面）——任一条不满足就放弃，
    所以"整张都是纸"的正常照片完全不受影响。
    """
    h, w = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(1.0, 0.004 * max(h, w)))
    try:
        thr, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    except Exception:
        return None
    thr = max(float(thr), 90.0)

    bright = (blur > thr).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    if n <= 1:
        return None

    idx = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    area = int(stats[idx, cv2.CC_STAT_AREA])
    if area < 0.25 * h * w:                      # 亮区太小，不像"纸占主体"的照片
        return None

    mask = (labels == idx).astype(np.uint8)

    # 补齐纸张内部的孔洞（字迹本身是暗的，会被挖出洞）
    inv = (1 - mask).astype(np.uint8)
    flood = inv.copy()
    pad = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, pad, (0, 0), 0)
    mask = cv2.bitwise_or(mask, (flood > 0).astype(np.uint8))

    outside = mask == 0
    if outside.any():
        contrast = float(gray[mask > 0].mean()) - float(gray[outside].mean())
        if contrast < 22.0:                      # 内外亮度差不明显，说明不是"纸+背景"
            return None

    # 否决项三：纸内必须真的有一块"像笔画"的实墨，否则说明纸认错了
    strong = (alpha > 0.5).astype(np.uint8)
    if int(strong.sum()) == 0:
        return None
    sn, slab, sstat, _ = cv2.connectedComponentsWithStats(strong, connectivity=8)
    min_ink = max(20.0, 0.0003 * area)
    has_stroke = False
    for i in range(1, sn):
        if sstat[i, cv2.CC_STAT_AREA] < min_ink:
            continue
        bx, by = int(sstat[i, cv2.CC_STAT_LEFT]), int(sstat[i, cv2.CC_STAT_TOP])
        bw, bh = int(sstat[i, cv2.CC_STAT_WIDTH]), int(sstat[i, cv2.CC_STAT_HEIGHT])
        sub = mask[by:min(h, by + bh), bx:min(w, bx + bw)]
        if sub.size and float(sub.mean()) > 0.80:   # mask 是 0/1，>0.8 表示这块笔画基本在纸内
            has_stroke = True
            break
    if not has_stroke:
        return None

    k = max(3, int(0.004 * max(h, w))) | 1
    mask = cv2.erode(mask, np.ones((k, k), np.uint8))    # 内缩，避开纸边阴影
    return mask


def _median1d(x: np.ndarray, k: int) -> np.ndarray:
    k = max(1, int(k) | 1)
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(xp, k)
    return np.median(win, axis=-1)


def _ink_span(profile: np.ndarray, k: int) -> tuple:
    """由墨迹投影曲线求有效区间：先中值滤波压掉单列噪声（光影分界线、桌边），再取阈值。"""
    peak = float(profile.max())
    if peak <= 0:
        return 0, len(profile)
    smooth = _median1d(profile, k)
    thr = max(peak * 0.02, 1e-6)
    idx = np.where(smooth > thr)[0]
    if idx.size == 0:
        return 0, len(profile)
    return int(idx[0]), int(idx[-1]) + 1


def crop_to_ink(img: np.ndarray, alpha: np.ndarray, pad_pct: float) -> tuple:
    """
    按墨迹外框裁掉四周空白，并留出 pad_pct% 的边距。
    做法：把遮罩按行/列投影成两条曲线，中值滤波压掉"一整条光影分界线"这类尖峰，
    再取超过 2% 峰值的区间。比按连通域判断更稳——即使墨迹和桌边连在一起也不会被带偏。
    """
    h, w = alpha.shape[:2]
    # 只让"实墨"参与投影：淡雾、阴影边界的一圈过渡灰都不该把画框撑大
    weight = np.power(np.clip(alpha - 0.30, 0.0, 1.0), 1.5)
    if float(weight.sum()) <= 0:
        return img, alpha, (0, 0, w, h)

    x0, x1 = _ink_span(weight.sum(axis=0), max(3, int(w * 0.02)))
    y0, y1 = _ink_span(weight.sum(axis=1), max(3, int(h * 0.02)))

    if x1 - x0 < 8 or y1 - y0 < 8:
        return img, alpha, (0, 0, w, h)

    pad = int(round(max(y1 - y0, x1 - x0) * max(pad_pct, 0.0) / 100.0))
    x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
    x1 = min(w, x1 + pad); y1 = min(h, y1 + pad)

    return img[y0:y1, x0:x1], alpha[y0:y1, x0:x1], (x0, y0, x1, y1)


# ----------------------------------------------------------------------------
# 输出渲染
# ----------------------------------------------------------------------------

def render(mode: str, rgb: np.ndarray, alpha: np.ndarray,
           keep_color: bool) -> Image.Image:
    """把 RGB + 遮罩渲染成目标模式的可保存图像。"""
    ink_rgb = rgb.astype(np.float32)

    if mode == "gray":
        # 保留纸张底色与笔压层次：直接用 alpha 反算灰度
        gray = np.clip(255.0 - alpha * 235.0, 0, 255).astype(np.uint8)
        return Image.fromarray(gray, mode="L")

    if mode == "bin":
        hard = alpha > BIN_THRESHOLD
        out = np.where(hard, 0, 255).astype(np.uint8)
        return Image.fromarray(np.repeat(out[..., None], 3, axis=2), mode="RGB")

    body = (ink_rgb * 0.92 + 8.0) if keep_color else np.full_like(ink_rgb, 20.0)

    if mode == "transparent":
        # 透明底绝不能把白色混进颜色通道，否则贴到深色/彩色文件上会变成"空心描边"
        rgba = np.dstack([np.clip(body, 0, 255).astype(np.uint8),
                          (alpha * 255.0).astype(np.uint8)])
        return Image.fromarray(rgba, mode="RGBA")

    white = np.full_like(body, 255.0)
    blended = white * (1.0 - alpha[..., None]) + body * alpha[..., None]
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")


# ----------------------------------------------------------------------------
# 单张处理
# ----------------------------------------------------------------------------

def process_one(src: Path, out_dir: Path, opts) -> dict:
    t0 = time.time()
    rgb = load_rgb(src)
    orig_size = (rgb.shape[1], rgb.shape[0])
    rgb = limit_size(rgb)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # 照片先降噪，避免后面提对比时把噪点一起放大
    if opts.denoise:
        gray = cv2.fastNlMeansDenoising(gray, None, DENOISE_H, 7, 21)

    gray = normalize_illumination(gray)
    alpha = build_alpha(gray, strength=opts.strength)

    # 照片里带进了桌面/手/衣服等深色背景时，先把处理范围收回到纸上
    if opts.paper:
        paper = detect_paper_region(gray, alpha)
        if paper is not None:
            alpha = alpha * (paper > 0)
            bbox_note = "已识别纸张范围"
        else:
            bbox_note = ""
    else:
        bbox_note = ""

    alpha = strip_frame_lines(alpha)
    alpha = despeckle(alpha)

    if opts.crop:
        rgb, alpha, bbox = crop_to_ink(rgb, alpha, opts.pad)
    else:
        bbox = (0, 0, rgb.shape[1], rgb.shape[0])

    out_img = render(opts.mode, rgb, alpha, opts.color)

    if opts.size:
        w, h = out_img.size
        scale = opts.size / float(max(w, h))
        if scale < 1.0 or scale > 1.0:
            out_img = out_img.resize(
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                Image.LANCZOS)

    out_path = out_dir / (src.stem + opts.suffix + ".png")
    try:
        if out_path.resolve() == src.resolve():      # 输出会盖掉原件时自动加后缀
            out_path = out_dir / (src.stem + (opts.suffix or "_enh") + ".png")
    except Exception:
        pass
    save_kw = {"optimize": True}
    if opts.mode == "bin":
        save_kw = {"optimize": True, "bits": 1}      # 1 位深度，文件极小
    out_img.save(out_path, **save_kw)

    ink_ratio = float((alpha > 0.3).mean() * 100.0)
    return {
        "ok": True,
        "src": src,
        "out": out_path,
        "orig_size": orig_size,
        "work_size": (rgb.shape[1], rgb.shape[0]),
        "out_size": out_img.size,
        "bbox": bbox,
        "ink": ink_ratio,
        "note": bbox_note,
        "secs": time.time() - t0,
        "kb": out_path.stat().st_size / 1024.0,
    }


# ----------------------------------------------------------------------------
# 输入收集
# ----------------------------------------------------------------------------

def collect_inputs(raw_args: list, recursive: bool) -> tuple:
    """把命令行里的文件/目录展开成图片清单。返回 (文件列表, 出问题的路径列表)。"""
    files, bad = [], []
    for a in raw_args:
        p = Path(a).expanduser()
        if p.is_dir():
            pattern = "**/*" if recursive else "*"
            for f in sorted(p.glob(pattern)):
                if (f.is_file() and f.suffix.lower() in IMG_EXTS
                        and OUT_DIR_NAME not in f.parts):
                    files.append(f)
        elif p.is_file() and p.suffix.lower() in IMG_EXTS:
            files.append(p)
        else:
            bad.append(p)

    seen, uniq = set(), []
    for f in files:
        key = str(f.resolve()).lower()
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    return uniq, bad


def default_out_dir(files: list) -> Path:
    """默认输出目录：输入所在目录下的 _enhanced（多目录则取公共父目录）。"""
    parents = [str(f.resolve().parent) for f in files]
    try:
        common = Path(os.path.commonpath(parents)) if parents else Path.cwd()
    except Exception:
        common = Path.cwd()
    return common / OUT_DIR_NAME


# ----------------------------------------------------------------------------
# 对比预览图（批量验收用，一张图看完所有人）
# ----------------------------------------------------------------------------

def _load_font(size: int):
    for name in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc"):
        p = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / name
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_contact_sheet(results: list, out_path: Path) -> bool:
    """左原图、右增强后，逐行排开，方便一眼挑出没处理好的那几张。"""
    ok = [r for r in results if r.get("ok")]
    if not ok:
        return False

    thumb_h, gap, label_h = 200, 16, 30
    rows = []
    for r in ok:
        try:
            before = Image.open(r["src"]).convert("RGB")
            before.thumbnail((560, thumb_h), Image.LANCZOS)
            after = Image.open(r["out"]).convert("RGBA")
            after.thumbnail((560, thumb_h), Image.LANCZOS)
            bgc = Image.new("RGBA", after.size, (245, 245, 245, 255))
            after = Image.alpha_composite(bgc, after).convert("RGB")
        except Exception:
            continue
        rows.append((r["src"].name, before, after))

    if not rows:
        return False

    col_w = max(160, max(max(b.width, a.width) for _, b, a in rows))
    row_w = col_w * 2 + gap * 3
    row_hs = [max(b.height, a.height) + label_h + gap for _, b, a in rows]
    sheet = Image.new("RGB", (row_w, sum(row_hs) + gap), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    font = _load_font(18)

    y = gap
    for (name, before, after), rh in zip(rows, row_hs):
        draw.text((gap, y), name, font=font, fill=(30, 30, 30))
        ty = y + label_h
        for i, im in enumerate((before, after)):
            x = gap + i * (col_w + gap)
            sheet.paste(im, (x, ty))
            draw.rectangle([x - 1, ty - 1, x + im.width, ty + im.height],
                           outline=(180, 180, 180))
        y += rh

    sheet.save(out_path, optimize=True)
    return True


# ----------------------------------------------------------------------------
# 无参数时的文件选择框
# ----------------------------------------------------------------------------

def gui_pick() -> list:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
    except Exception:
        return []

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    ans = messagebox.askyesnocancel(
        "签名增强",
        "要处理整个文件夹吗？\n\n"
        "「是」= 选择文件夹（把里面所有图片一次处理完）\n"
        "「否」= 自己挑选若干张图片\n"
        "「取消」= 退出")
    if ans is None:
        root.destroy()
        return []

    if ans:
        d = filedialog.askdirectory(title="选择存放签名照片的文件夹")
        picked = [d] if d else []
    else:
        picked = list(filedialog.askopenfilenames(
            title="选择签名图片（可按住 Ctrl 多选）",
            filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"),
                       ("全部文件", "*.*")]))
    root.destroy()
    return picked


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="enhance_signature.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="手写签名照片增强：去阴影、拔白纸底、提黑字迹、自动裁边。",
        epilog="""
示例：
  python enhance_signature.py 张三.jpg 李四.jpg
  python enhance_signature.py "D:/签名原图"           处理整个文件夹
  python enhance_signature.py 张三.jpg --mode transparent   生成透明底电子签名
  python enhance_signature.py "D:/签名原图" --size 1200    统一裁到同一尺寸
  python enhance_signature.py 张三.jpg --color             保留蓝笔颜色
        """)
    ap.add_argument("inputs", nargs="*", help="图片文件或文件夹（可多个，支持拖拽）")
    ap.add_argument("--mode", default="clean", choices=MODES,
                    help="输出模式（默认 clean）")
    ap.add_argument("--out", default=None, help="输出目录（默认 输入目录/_enhanced）")
    ap.add_argument("--suffix", default="", help="输出文件名后缀，如 _enh")
    ap.add_argument("--size", type=int, default=0,
                    help="把长边统一到指定像素（0=不缩放）")
    ap.add_argument("--pad", type=float, default=3.0, help="裁边后留白百分比（默认 3）")
    ap.add_argument("--strength", type=float, default=1.15,
                    help="字迹浓淡，0.8 细淡 / 1.15 标准 / 1.4 加粗（笔迹很淡时调大）")
    ap.add_argument("--color", action="store_true", help="保留笔迹原色（蓝笔、红笔）")
    ap.add_argument("--no-crop", dest="crop", action="store_false", help="不自动裁边")
    ap.add_argument("--no-denoise", dest="denoise", action="store_false",
                    help="跳过降噪（更快，噪点较多时不建议）")
    ap.add_argument("--no-paper", dest="paper", action="store_false",
                    help="不自动识别纸张范围（背景是桌面/手时建议保持默认开启）")
    ap.add_argument("-r", "--recursive", action="store_true", help="文件夹内递归查找子目录")
    ap.add_argument("--sheet", action="store_true", help="额外生成一张前后对比总览图")
    ap.add_argument("--open", action="store_true", help="处理完打开输出目录")
    ap.add_argument("--workers", type=int, default=0, help="并行线程数（默认自动）")
    ap.add_argument("--dry-run", action="store_true", help="只列出将要处理的文件")
    ap.set_defaults(crop=True, denoise=True, paper=True)
    return ap


def main(argv: list) -> int:
    _init_stdio()
    opts = build_parser().parse_args(argv)

    t_start = time.time()
    raw = list(opts.inputs)
    if not raw:
        raw = gui_pick()
        if not raw:
            print("没有选择文件。\n")
            build_parser().print_help()
            return 2

    files, bad = collect_inputs(raw, opts.recursive)
    if bad:
        print("⚠ 已跳过（不是图片或不存在）：")
        for b in bad:
            print(f"   · {b}")
        if not HEIF_SUPPORT and any(p.suffix.lower() in (".heic", ".heif") for p in bad):
            print("  提示：这是 iPhone 的 HEIC 格式，需要先装一个小包才能读：")
            print("        pip install pillow-heif    （或把照片导出成 JPG 再处理）")

    if not files:
        print("✗ 没有找到可处理的图片。支持格式：" + " ".join(sorted(IMG_EXTS)))
        return 1

    # 不同模式默认加不同后缀，避免 clean / transparent 的结果互相覆盖
    if not opts.suffix:
        opts.suffix = {"clean": "", "transparent": "_透明",
                       "gray": "_灰度", "bin": "_二值"}[opts.mode]

    out_dir = Path(opts.out) if opts.out else default_out_dir(files)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 已经在输出目录里的图片不再重复处理（比如把 _enhanced 又拖进来一次）
    od = out_dir.resolve()
    keep = [f for f in files if od not in f.resolve().parents]
    if keep:
        files = keep

    print("─" * 62)
    print(f"签名增强  模式={opts.mode}（{MODE_DESC[opts.mode]}）  共 {len(files)} 张")
    print(f"输出目录  {out_dir}")
    print("─" * 62)

    if opts.dry_run:
        for f in files:
            print(f"   · {f}")
        return 0

    workers = opts.workers or min(4, (os.cpu_count() or 2))
    results, failed = [], []

    def job(f: Path) -> dict:
        try:
            return process_one(f, out_dir, opts)
        except Exception as e:
            return {"ok": False, "src": f, "err": f"{type(e).__name__}: {e}",
                    "trace": traceback.format_exc()}

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for i, res in enumerate(pool.map(job, files), 1):
            if res.get("ok"):
                results.append(res)
                ow, oh = res["orig_size"]
                nw, nh = res["out_size"]
                print(f"[{i}/{len(files)}] ✓ {res['src'].name}")
                note = f"  {res['note']}" if res.get("note") else ""
                print(f"         {ow}×{oh} → 裁边/增强 → {nw}×{nh}  "
                      f"墨迹占比 {res['ink']:.1f}%  {res['kb']:.0f}KB  "
                      f"{res['secs']:.1f}s{note}")
            else:
                failed.append(res)
                print(f"[{i}/{len(files)}] ✗ {res['src'].name}  →  {res['err']}")

    if opts.sheet and results:
        sheet_path = out_dir / f"_对比总览_{opts.mode}.jpg"
        try:
            if build_contact_sheet(results, sheet_path):
                print(f"\n对比总览  {sheet_path}")
        except Exception as e:
            print(f"\n（对比总览生成失败：{e}）")

    print("\n" + "═" * 62)
    print(f"完成 {len(results)} 张，失败 {len(failed)} 张，"
          f"用时 {time.time() - t_start:.1f}s")
    print(f"文件在：{out_dir}")

    if failed:
        print("\n失败明细：")
        for r in failed:
            print(f"  · {r['src'].name}: {r['err']}")
        if os.environ.get("SIG_DEBUG"):
            for r in failed:
                print(r.get("trace", ""))

    if opts.open or os.environ.get("SIG_OPEN") == "1":
        try:
            os.startfile(str(out_dir))     # noqa: S606  Windows 专用
        except Exception:
            pass

    return 0 if not failed else 3


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
