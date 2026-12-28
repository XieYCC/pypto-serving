# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Generate the deterministic synthetic image set for V4.1 visual validation.

Images are drawn with PIL from fixed geometry and colours, so no binary file has to live in the
repository: run this script to recreate them. ``expected_answers.json`` holds hand-written answers
with the keywords an automated check looks for. ``manifest.json`` records size, SHA-256 and the
planned V4.1 token grid of every image.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import PIL
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from pypto_serving.model.deepseek_v41.image_preprocess import plan_image  # noqa: E402

STANDARD = 546
CASES = {
    "three_red_circles": {
        "size": (STANDARD, STANDARD),
        "draw": "circles", "count": 3, "color": (220, 30, 30), "background": (255, 255, 255),
        "questions": [
            {"question": "How many circles are in the image?", "answer": "There are three circles.",
             "keywords": ["three", "3"]},
            {"question": "What color are the circles?", "answer": "The circles are red.", "keywords": ["red"]},
        ],
    },
    "blue_square_on_yellow": {
        "size": (STANDARD, STANDARD),
        "draw": "square", "count": 1, "color": (20, 60, 220), "background": (240, 210, 40),
        "questions": [
            {"question": "What shape is in the center of the image?", "answer": "A blue square.",
             "keywords": ["square"]},
            {"question": "What color is the background?", "answer": "The background is yellow.",
             "keywords": ["yellow"]},
        ],
    },
    "digit_seven": {
        "size": (STANDARD, STANDARD), "draw": "text", "text": "7", "color": (0, 0, 0),
        "background": (255, 255, 255),
        "questions": [{"question": "Which digit is shown in the image?", "answer": "The digit 7.",
                       "keywords": ["7", "seven"]}],
    },
    "word_cat": {
        "size": (STANDARD, STANDARD), "draw": "text", "text": "CAT", "color": (0, 0, 0),
        "background": (255, 255, 255),
        "questions": [{"question": "What word is written in the image?", "answer": "The word CAT.",
                       "keywords": ["cat"]}],
    },
    "five_green_triangles": {
        "size": (STANDARD, STANDARD),
        "draw": "triangles", "count": 5, "color": (30, 160, 60), "background": (255, 255, 255),
        "questions": [{"question": "How many triangles are in the image?", "answer": "There are five triangles.",
                       "keywords": ["five", "5"]},
                      {"question": "What color are the triangles?", "answer": "The triangles are green.",
                       "keywords": ["green"]}],
    },
    "pair_two_circles": {
        "size": (STANDARD, STANDARD),
        "draw": "circles", "count": 2, "color": (120, 40, 180), "background": (255, 255, 255),
        "questions": [],
    },
    "pair_four_circles": {
        "size": (STANDARD, STANDARD),
        "draw": "circles", "count": 4, "color": (120, 40, 180), "background": (255, 255, 255),
        "questions": [],
    },
    "max_resolution_corner_mark": {
        "size": (1288, 1288), "draw": "corner_mark", "color": (230, 40, 40), "background": (255, 255, 255),
        "questions": [{"question": "In which corner of the image is the red block?",
                       "answer": "The red block is in the top-left corner.", "keywords": ["top-left", "top left", "upper left", "upper-left"]}],
    },
    "wide_banner": {
        "size": (1568, 392), "draw": "circles", "count": 2, "color": (0, 120, 200), "background": (250, 250, 250),
        "questions": [{"question": "How many circles are in the image?", "answer": "There are two circles.",
                       "keywords": ["two", "2"]}],
    },
}

COMPARISONS = [
    {"name": "pair_two_vs_four", "images": ["pair_two_circles", "pair_four_circles"],
     "question": "The first image is followed by a second image. Which image shows more circles?",
     "answer": "The second image shows more circles.", "keywords": ["second", "2nd", "right", "four", "4"]},
    {"name": "pair_four_vs_two", "images": ["pair_four_circles", "pair_two_circles"],
     "question": "The first image is followed by a second image. Which image shows fewer circles?",
     "answer": "The second image shows fewer circles.", "keywords": ["second", "2nd", "right", "two", "2"]},
]

FOLLOW_UP = {
    "image": "three_red_circles",
    "turns": [
        {"question": "How many circles are in the image?", "answer": "There are three circles.",
         "keywords": ["three", "3"]},
        {"question": "What color are they?", "answer": "They are red.", "keywords": ["red"]},
    ],
}


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _positions(count, width, height, margin):
    if count == 1:
        return [(width // 2, height // 2)]
    columns = min(count, 3)
    rows = (count + columns - 1) // columns
    step_x = (width - 2 * margin) / max(columns - 1, 1) if columns > 1 else 0
    step_y = (height - 2 * margin) / max(rows - 1, 1) if rows > 1 else 0
    return [(int(margin + (i % columns) * step_x), int(margin + (i // columns) * step_y)) for i in range(count)]


def draw_case(spec):
    width, height = spec["size"]
    image = Image.new("RGB", (width, height), spec["background"])
    draw = ImageDraw.Draw(image)
    kind, color = spec["draw"], spec["color"]
    if kind == "circles":
        radius = min(width, height) // (4 * max(spec["count"] ** 0.5, 1))
        for x, y in _positions(spec["count"], width, height, min(width, height) // 4):
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    elif kind == "square":
        half = min(width, height) // 4
        draw.rectangle((width // 2 - half, height // 2 - half, width // 2 + half, height // 2 + half), fill=color)
    elif kind == "triangles":
        size = min(width, height) // 5
        for x, y in _positions(spec["count"], width, height, min(width, height) // 4):
            draw.polygon([(x, y - size // 2), (x - size // 2, y + size // 2), (x + size // 2, y + size // 2)], fill=color)
    elif kind == "text":
        font = _font(96)
        probe = ImageDraw.Draw(Image.new("RGB", (8, 8), spec["background"]))
        left, top, right, bottom = probe.textbbox((0, 0), spec["text"], font=font, anchor="lt")
        small = Image.new("RGB", (right - left + 32, bottom - top + 32), spec["background"])
        ImageDraw.Draw(small).text((16 - left, 16 - top), spec["text"], fill=color, font=font, anchor="lt")
        side = max(small.width, small.height)
        square = Image.new("RGB", (side, side), spec["background"])
        square.paste(small, ((side - small.width) // 2, (side - small.height) // 2))
        image = square.resize((width, height), Image.Resampling.NEAREST)
    elif kind == "corner_mark":
        block = min(width, height) // 4
        for y in range(0, height, 56):
            for x in range(0, width, 56):
                if (x // 56 + y // 56) % 2:
                    draw.rectangle((x, y, x + 55, y + 55), fill=(200, 200, 200))
        draw.rectangle((0, 0, block, block), fill=color)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--check", action="store_true",
                        help="Compare regenerated images with manifest.json instead of writing files")
    opts = parser.parse_args()
    out = Path(opts.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if opts.check and manifest_path.is_file() else {}
    manifest = {"pillow": PIL.__version__, "images": {}}
    mismatches = []
    for name, spec in CASES.items():
        image = draw_case(spec)
        data = image.tobytes()
        digest = hashlib.sha256(data).hexdigest()
        plan = plan_image(image.width, image.height)
        entry = {"file": f"{name}.png", "size": list(spec["size"]), "pixel_sha256": digest,
                 "planned_pixels": [plan.pixel_height, plan.pixel_width],
                 "grid": [plan.grid.height, plan.grid.width], "image_tokens": plan.grid.token_count,
                 "questions": spec["questions"]}
        manifest["images"][name] = entry
        if opts.check:
            old = previous.get("images", {}).get(name, {}).get("pixel_sha256")
            if old != digest:
                mismatches.append(name)
        else:
            image.save(out / f"{name}.png")
    manifest["comparisons"] = COMPARISONS
    manifest["follow_up"] = FOLLOW_UP
    if opts.check:
        print(json.dumps({"checked": len(CASES), "mismatches": mismatches,
                          "pillow": PIL.__version__, "manifest_pillow": previous.get("pillow")}))
        return 1 if mismatches else 0
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    answers = {
        "note": "Hand-written expected answers. A generated answer passes when it contains any keyword of "
                "its question, case-insensitively. Keyword matching is a smoke check, not an accuracy score.",
        "single_image": {name: [dict(q, image=name) for q in spec["questions"]] for name, spec in CASES.items()
                         if spec["questions"]},
        "comparisons": COMPARISONS,
        "follow_up": FOLLOW_UP,
    }
    (out / "expected_answers.json").write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"written": sorted(manifest["images"]), "out_dir": str(out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
