#!/usr/bin/env python3
"""Package existing Phase 1 figures without modifying or regenerating them.

Usage: python build_phase1_figure_atlas.py --root /path/to/SPUR-MPM \
           --content /path/to/figure_manifest.json --out /path/to/new/output
Requires python-pptx and Pillow. PDF is exported separately with LibreOffice.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

FONT = "Noto Sans CJK SC"
INK = "182433"
SECONDARY = "49576A"
MUTED = "657286"
BORDER = "DCE2E8"
SURFACE = "F4F6F8"
WHITE = "FFFFFF"
WIDTH, HEIGHT = 16.0, 10.0


def rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def rectangle(slide, x, y, w, h, *, fill, line=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    if line:
        shape.line.color.rgb = rgb(line)
        shape.line.width = Pt(0.7)
    else:
        shape.line.fill.background()
    return shape


def textbox(slide, x, y, w, h, text, *, size=18, color=INK, bold=False,
            align=PP_ALIGN.LEFT, line_spacing=1.18):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_after = Pt(0)
        run = p.add_run()
        run.text = line
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = rgb(color)
        rpr = run._r.get_or_add_rPr()
        rpr.set("lang", "zh-CN")
        ea = OxmlElement("a:ea")
        ea.set("typeface", FONT)
        rpr.append(ea)
    return shape


def picture_contain(slide, path, x, y, w, h):
    with Image.open(path) as image:
        iw, ih = image.size
    factor = min(w / iw, h / ih)
    pw, ph = iw * factor, ih * factor
    pic = slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2),
                                   Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    # Keep the source pixels intact, including the original labels and colorbars.
    pic.name = path.name
    return pic


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def path_link(root, relative, label=None):
    path = root / relative
    return f"[{label or relative}]({path.as_posix()})"


def make_readme(root, out, content):
    lines = [
        "# Phase 1 图册与原图索引", "",
        f"整理日期：{content['snapshot_date']}。{content['scope']}", "",
        "## 成品", "",
        f"- {path_link(out, 'Phase1_Figure_Atlas_ZH.pptx', '可编辑 PPT：8 页，每页 1 张完整原图')}",
        f"- {path_link(out, 'Phase1_Figure_Atlas_ZH.pdf', 'PDF：同版式，便于浏览和分享')}",
        f"- {path_link(out, 'figure_manifest.json', '图源、图注、文件哈希及版本清单')}", "",
        "PPT 保留原图像素，标题和说明可编辑；原图内部英文标签未改写。没有新增封面或无图页，页码与下方清单一一对应。复杂多面板图可放大查看。", "",
        "## 原图在哪里", "",
        f"- {path_link(root, 'figures/v2/phase1_dryad_3p', 'Dryad 3P：4 张主图')}",
        f"- {path_link(root, 'figures/v2/phase1_minivess', 'MiniVess：3 张主图')}",
        f"- {path_link(root, 'figures/v2/phase1_cnr_r2', 'CNR / R2 闭环：规范汇总图与诊断图')}", "",
        "## 按页查看", "",
    ]
    for page in content["pages"]:
        lines += [f"### {page['number']:02d} · {page['title']}", "",
                  f"**一句话：** {page['takeaway']}", "",
                  f"**解读限制：** {page['note']}", "",
                  f"原图：{path_link(root, page['image'])}", "",
                  f"结果依据：{path_link(root, page['report'])}", ""]
        if page.get("latest_report"):
            lines += [f"最终分层数值：{path_link(root, page['latest_report'])}", ""]
    lines += [
        "## 统计与版本：阅读时必须区分", "",
        "- 本册是既有结果的整理，不是重新评估或新一轮科学复审；不改原图、不改训练、评估或作图代码。",
        "- Dryad 的参考为稠密 3P 观测栈，不是无噪声真值；MiniVess 的拓扑对照采用专家血管标注和冻结分割评估。",
        "- 两张不确定性主图来自较早主评估版本，图内旧数值与 R2 闭环不完全一致。页内中文补注明确以闭环报告为准，不把原图内的 Gate 字样作为最终通过声明。",
        "- R2 闭环 AD 集成 PICP@90%：Dryad 全体 0.8774、前景 0.7945、背景 0.8912；MiniVess 全体 0.8975、前景 0.8506、背景 0.8538。前景均未达到原计划的 0.86 下限。分层定义与校准分组仍应在正式复审中核查。",
        "- CNR 汇总图先在体积内对有效切片取中位数，再对测试体积取中位数；闭环 Markdown 则报告逐体积均值 ± SD。两者不能混用。",
        "- CNR 提升可能来自平滑或背景方差下降，不能独立证明结构、生物保真或拓扑改善。MiniVess pooled CNR 均值：Gaussian 1.9441，高于 AD 1.8133；Dryad background-σ CNR 均值：UNet 2.7705，略高于 AD 2.7559。负结果保留。",
        "- 图内均值 ± SD 不代表做过统计显著性检验；未在本次整理中新增任何显著性声明。", "",
        "## 未收进正文的图", "",
        "为避免同一信息重复、或把单例诊断误当总体结果，以下图仅在索引中登记。原文件均保留，没有删除。", "",
    ]
    supplement = root / "figures/v2/phase1_cnr_r2"
    diagnostics = sorted(p for p in supplement.glob("*.png") if p.name != "fig_phase1_vessel_cnr.png")
    lines += ["### 8 张末折 / 单样本诊断图", "",
              "单臂 CNR 文件在每折以同名覆盖，另一个模型栏位为空；coverage 图还只取该折首个测试样本。它们不是跨折总体统计，正文使用完整合并 CNR 图替代。", ""]
    for p in diagnostics:
        lines.append(f"- [{p.name}]({p.as_posix()})")
    lines += ["", "### 10 张历史版本 / 旧命名空间图", "",
              "以下子目录内版本早于根目录规范输出，部分 coverage 文件与根目录字节相同；不重复收录。", ""]
    for subdir in ("dryad", "minivess"):
        for p in sorted((supplement / subdir).glob("*.png")):
            lines.append(f"- [{subdir}/{p.name}]({p.as_posix()})")
    lines += ["", "## 主要结果报告", "",
              f"- {path_link(root, 'reports/v2/phase1_dryad_3p_results.md', 'Dryad 3P 主结果')}",
              f"- {path_link(root, 'reports/v2/phase1_minivess_results.md', 'MiniVess 主结果')}",
              f"- {path_link(root, 'reports/v2/phase1_cnr_r2_closure.md', 'CNR / R2 最终闭环')}", "",
              "## 可复现性", "",
              "清单登记每张源 PNG 的大小、尺寸、修改时间和 SHA-256。PPT 内嵌全部图像，可脱离原始目录打开。PDF 用 LibreOffice 从同一 PPT 导出。", "",
              f"生成脚本：{path_link(out, 'build_phase1_figure_atlas.py')}。依赖：python-pptx、Pillow；PDF 导出依赖 LibreOffice。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--content", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    targets = (out / "Phase1_Figure_Atlas_ZH.pptx", out / "README.md", out / "figure_manifest.json")
    if any(p.exists() for p in targets):
        raise FileExistsError("Refusing to overwrite existing atlas files; choose a fresh output directory.")
    content = json.loads(args.content.read_text(encoding="utf-8"))
    presentation = Presentation()
    presentation.slide_width = Inches(WIDTH)
    presentation.slide_height = Inches(HEIGHT)
    presentation.core_properties.title = content["title"]
    presentation.core_properties.subject = "Phase 1: Dryad 3P, MiniVess, CNR / R2 closure"
    presentation.core_properties.author = "SPUR-MPM v2"
    presentation.core_properties.keywords = "Phase 1, one figure per page, source-verified captions"
    for page in content["pages"]:
        source = root / page["image"]
        if not source.is_file():
            raise FileNotFoundError(source)
        with Image.open(source) as image:
            dimensions = image.size
        page["source_sha256"] = sha256(source)
        page["source_bytes"] = source.stat().st_size
        page["source_dimensions_px"] = list(dimensions)
        page["source_mtime_utc"] = datetime.fromtimestamp(source.stat().st_mtime, timezone.utc).isoformat()
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = rgb(WHITE)
        textbox(slide, 0.58, 0.28, 12.5, 0.28, f"PHASE 1   /   {page['section']}", size=11, color=SECONDARY, bold=True)
        textbox(slide, 14.4, 0.28, 1.0, 0.28, f"{page['number']:02d} / {len(content['pages']):02d}", size=11, color=MUTED, align=PP_ALIGN.RIGHT)
        textbox(slide, 0.58, 0.73, 14.8, 0.58, page["title"], size=28, bold=True)
        rectangle(slide, 0.58, 1.43, 14.8, 0.013, fill=BORDER)
        if page["layout"] == "portrait":
            picture_contain(slide, source, 0.58, 1.67, 9.2, 7.77)
            rectangle(slide, 10.08, 1.84, 5.3, 7.33, fill=SURFACE)
            textbox(slide, 10.4, 2.17, 4.65, 0.3, "一句话解读", size=12, bold=True, color=SECONDARY)
            textbox(slide, 10.4, 2.7, 4.65, 2.1, page["takeaway"], size=22, bold=True, line_spacing=1.3)
            textbox(slide, 10.4, 5.05, 4.65, 0.3, "读图边界", size=12, bold=True, color=SECONDARY)
            textbox(slide, 10.4, 5.55, 4.65, 1.8, page["note"], size=16, color=SECONDARY, line_spacing=1.3)
            textbox(slide, 10.4, 8.14, 4.65, 0.63, page["scope"], size=12, color=MUTED, line_spacing=1.25)
        else:
            textbox(slide, 0.58, 1.69, 14.8, 0.73, page["takeaway"], size=19, color=INK, line_spacing=1.2)
            picture_contain(slide, source, 0.58, 2.55, 14.8, 5.65)
            rectangle(slide, 0.58, 8.4, 14.8, 0.89, fill=SURFACE)
            textbox(slide, 0.79, 8.57, 1.1, 0.28, "读图边界", size=11, color=SECONDARY, bold=True)
            textbox(slide, 2.0, 8.52, 13.1, 0.66, page["note"], size=13, color=SECONDARY, line_spacing=1.2)
        # The footer is an identifier, not a remapped figure title.
        textbox(slide, 0.58, 9.56, 13.9, 0.2, "原图：" + page["image"], size=8.2, color=MUTED)
        textbox(slide, 14.2, 9.56, 1.19, 0.2, content["snapshot_date"], size=8.2, color=MUTED, align=PP_ALIGN.RIGHT)
        slide.notes_slide.notes_text_frame.text = (
            f"第 {page['number']} 页 | {page['title']}\n"
            f"一句话：{page['takeaway']}\n解读限制：{page['note']}\n"
            f"原图（未重绘）：{source}\n结果依据：{root / page['report']}\n"
            + (f"最终分层数值：{root / page['latest_report']}\n" if page.get("latest_report") else "")
            + f"SHA-256: {page['source_sha256']}\n"
        )
    presentation.save(targets[0])
    content["outputs"] = ["Phase1_Figure_Atlas_ZH.pptx", "Phase1_Figure_Atlas_ZH.pdf", "README.md"]
    content["excluded_diagnostics"] = [str(p.relative_to(root)) for p in sorted((root / "figures/v2/phase1_cnr_r2").glob("*.png")) if p.name != "fig_phase1_vessel_cnr.png"]
    content["excluded_historical"] = [str(p.relative_to(root)) for subdir in ("dryad", "minivess") for p in sorted((root / "figures/v2/phase1_cnr_r2" / subdir).glob("*.png"))]
    targets[2].write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    targets[1].write_text(make_readme(root, out, content), encoding="utf-8")
    print(f"Created {len(content['pages'])} slides: {targets[0]}")
    print(f"Original images are embedded at full resolution; source files are unchanged.")


if __name__ == "__main__":
    main()
