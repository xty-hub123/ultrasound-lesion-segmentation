# -*- coding: utf-8 -*-
"""Merge native SVG-converted slides into the NMU template deck."""
import os
import sys
from copy import deepcopy

from pptx import Presentation

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(os.path.dirname(HERE), "南医大PPT模板.pptx")


def delete_all_slides(prs):
    sldIdLst = prs.slides._sldIdLst
    for sldId in list(sldIdLst):
        rId = sldId.rId
        prs.part.drop_rel(rId)
        sldIdLst.remove(sldId)


def merge(src_path, out_path, template=TEMPLATE):
    prs = Presentation(template)
    delete_all_slides(prs)
    layout = prs.slide_layouts[1]  # "空白"

    src = Presentation(src_path)
    for src_slide in src.slides:
        dest = prs.slides.add_slide(layout)
        for shp in list(dest.shapes):
            if shp.is_placeholder:
                shp._element.getparent().remove(shp._element)
        spTree = dest.shapes._spTree
        for shp in src_slide.shapes:
            spTree.append(deepcopy(shp._element))

    prs.core_properties.title = "Transformer 瓶颈能否改善超声病灶分割？"
    prs.core_properties.subject = "《深度学习与医学应用》课程后续任务 · 单元 C"
    prs.core_properties.author = "南京医科大学"
    prs.save(out_path)
    print("saved", out_path, "slides:", len(prs.slides))


if __name__ == "__main__":
    src = sys.argv[1]
    out = sys.argv[2]
    merge(src, out)
