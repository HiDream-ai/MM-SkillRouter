from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .schema import SkillSchema, VisualCardPlan

CANVAS_W = 1344
CANVAS_H = 768


# -------------------------
# Font and text utilities
# -------------------------

def find_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates: List[str] = []
    if bold:
        candidates += [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        ]

    candidates += [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]

    for font_path in candidates:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, size=size)

    return ImageFont.load_default()


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


def normalize_label(text: str, max_chars: int = 64) -> str:
    text = str(text).strip()
    text = text.replace("from_token_address", "src token")
    text = text.replace("to_token_address", "dst token")
    text = text.replace("from_address", "from address")
    text = text.replace("toTokenAmount", "to token amount")
    text = text.replace("fromTokenAmount", "from token amount")
    text = text.replace("estimatedGas", "estimated gas")
    text = text.replace("approval_tx_data", "approval tx data")
    text = text.replace("swap_tx_data", "swap tx data")
    text = text.replace("quote_data", "quote data")
    text = text.replace("_", " ")
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return text


def unique_keep_order(items: Sequence[str], max_items: int = 999) -> List[str]:
    seen = set()
    output: List[str] = []
    for item in items:
        item = str(item).strip()
        if not item:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        output.append(item)
        if len(output) >= max_items:
            break
    return output


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> List[str]:
    text = str(text).strip()
    if not text:
        return []

    words = text.split(" ")
    if len(words) <= 1:
        lines: List[str] = []
        cur = ""
        for ch in text:
            trial = cur + ch
            if text_size(draw, trial, font)[0] <= max_width:
                cur = trial
            else:
                if cur:
                    lines.append(cur)
                cur = ch
        if cur:
            lines.append(cur)
        return lines

    lines: List[str] = []
    cur = ""
    for word in words:
        trial = word if not cur else cur + " " + word
        if text_size(draw, trial, font)[0] <= max_width:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def draw_text_block(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill=(30, 30, 30),
    max_width: int = 300,
    line_gap: int = 6,
    max_lines: Optional[int] = None,
) -> int:
    x, y = xy
    lines = wrap_text(draw, text, font, max_width)
    if max_lines is not None:
        lines = lines[:max_lines]

    for line in lines:
        draw.text((x, y), line, font=font, fill=fill)
        _, h = text_size(draw, line, font)
        y += h + line_gap
    return y


def draw_round_box(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int, int, int],
    fill,
    outline=(206, 215, 228),
    radius: int = 24,
    width: int = 2,
):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def add_shadow(
    base: Image.Image,
    box: Tuple[int, int, int, int],
    radius: int = 20,
    offset: Tuple[int, int] = (0, 8),
    opacity: int = 55,
    blur: int = 10,
) -> Image.Image:
    shadow = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(shadow)
    x1, y1, x2, y2 = box
    ox, oy = offset
    draw.rounded_rectangle(
        (x1 + ox, y1 + oy, x2 + ox, y2 + oy),
        radius=radius,
        fill=(30, 40, 60, opacity),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=blur))
    return Image.alpha_composite(base.convert("RGBA"), shadow)


def draw_pills(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    items: Sequence[str],
    font: ImageFont.ImageFont,
    fill=(238, 243, 249),
    outline=(191, 205, 226),
    text_fill=(47, 76, 122),
    gap: int = 10,
    max_width: int = 1220,
    max_items: int = 8,
) -> int:
    cur_x = x
    cur_y = y
    for item in list(items)[:max_items]:
        item = normalize_label(item, 34)
        tw, th = text_size(draw, item, font)
        w = tw + 28
        if cur_x + w > max_width:
            cur_x = x
            cur_y += th + 16
        draw.rounded_rectangle(
            (cur_x, cur_y, cur_x + w, cur_y + th + 14),
            radius=15,
            fill=fill,
            outline=outline,
        )
        draw.text((cur_x + 14, cur_y + 7), item, font=font, fill=text_fill)
        cur_x += w + gap
    return cur_y


def draw_bullets(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    items: Sequence[str],
    font: ImageFont.ImageFont,
    max_width: int,
    fill=(42, 50, 66),
    bullet_fill=(40, 84, 160),
    line_gap: int = 9,
    max_items: int = 5,
) -> int:
    for item in list(items)[:max_items]:
        item = normalize_label(item, 62)
        radius = 4
        draw.ellipse(
            (x, y + 9, x + 2 * radius, y + 9 + 2 * radius),
            fill=bullet_fill,
        )
        y2 = draw_text_block(
            draw,
            (x + 18, y),
            item,
            font,
            fill=fill,
            max_width=max_width - 18,
            line_gap=5,
            max_lines=2,
        )
        y = max(y + 24, y2) + line_gap
    return y


def make_base(background_path: Optional[str | Path], w: int = CANVAS_W, h: int = CANVAS_H) -> Image.Image:
    if background_path and Path(background_path).exists():
        bg = Image.open(background_path).convert("RGB").resize((w, h))
        # Keep Qwen-Image as a visual prior, not as foreground text.
        bg = bg.filter(ImageFilter.GaussianBlur(radius=0.6))
        overlay = Image.new("RGBA", (w, h), (250, 252, 255, 168))
        return Image.alpha_composite(bg.convert("RGBA"), overlay).convert("RGB")

    return Image.new("RGB", (w, h), (248, 250, 252))


def header(draw: ImageDraw.ImageDraw, schema: SkillSchema, card: VisualCardPlan):
    title_font = find_font(42, bold=True)
    sub_font = find_font(24)
    tag_font = find_font(16, bold=True)

    title = card.title or schema.skill_name
    if card.card_type == "overview":
        # For overview, prefer the public skill name over internal class/function names.
        title = schema.skill_name or card.title

    subtitle = card.subtitle or schema.visual_core
    if card.card_type == "overview" and len(subtitle) > 70:
        subtitle = "Retrieval-oriented skill summary"

    draw.text((52, 38), title, font=title_font, fill=(23, 39, 63))
    draw.text((54, 92), subtitle[:110], font=sub_font, fill=(84, 98, 118))

    tags = unique_keep_order((schema.domain + schema.task_type)[:8], max_items=6)
    draw_pills(draw, 54, 124, tags, tag_font, max_width=760, max_items=6)


# -------------------------
# Improved overview renderer
# -------------------------

def _overview_retrieve_for(schema: SkillSchema, card: VisualCardPlan) -> List[str]:
    candidates = []
    candidates.extend(card.retrieval_targets or [])
    candidates.extend(schema.main_intents or [])
    candidates.extend(schema.trigger_queries or [])
    return unique_keep_order(candidates, max_items=5)


def _overview_returns(schema: SkillSchema) -> List[str]:
    candidates: List[str] = []
    # Prefer compact output concepts.
    for name in [
        "quote_data",
        "price_impact",
        "swap_tx_data",
        "approval_tx_data",
        "token_list",
        "chain_list",
        "spender_address",
        "estimated_gas",
        "to_token_amount",
    ]:
        for out in schema.outputs:
            if name.lower().replace("_", "") in str(out).lower().replace("_", ""):
                candidates.append(name)
    candidates.extend(schema.outputs or [])
    return unique_keep_order(candidates, max_items=5)


def _overview_steps(schema: SkillSchema, card: VisualCardPlan) -> List[str]:
    joined_api = " ".join(schema.api_endpoints + schema.tools_or_classes).lower()
    if "quote" in joined_api and "swap" in joined_api:
        return ["User input", "GET /quote", "Best route", "GET /swap", "External sign"]

    # Generic fallback.
    api = [x for x in schema.api_endpoints if x][:2]
    if len(api) >= 2:
        return ["User input", normalize_label(api[0], 24), "Process", normalize_label(api[1], 24), "Return result"]
    if schema.tools_or_classes:
        return ["User input", normalize_label(schema.tools_or_classes[0], 24), "Process", "Build output", "Return result"]
    return ["User input", "Parse intent", "Run skill", "Build output", "Return result"]


def _overview_requirements(schema: SkillSchema) -> List[str]:
    req = []
    req.extend(schema.inputs or [])
    req.extend(schema.preconditions or [])
    # Keep short labels only.
    req = [normalize_label(x, 28) for x in req if len(normalize_label(x, 40)) <= 34]
    return unique_keep_order(req, max_items=8)


def _overview_caution(schema: SkillSchema) -> str:
    text = " ".join(schema.constraints + schema.error_modes).lower()
    if "sign" in text or "broadcast" in text or "web3" in text or "private" in text:
        return "This skill prepares quote and transaction data. Final signing and broadcasting require an external Web3 wallet or RPC provider."

    if schema.constraints:
        return normalize_label(schema.constraints[0], 150)
    if schema.error_modes:
        return normalize_label(schema.error_modes[0], 150)
    return "Use this skill when the query matches the listed intent, inputs, and output contract."


def _overview_center_label(schema: SkillSchema) -> str:
    text = schema.visual_core or schema.skill_name
    text = text.replace("wallet sends token swap intent to", "routes through")
    if len(text) > 130:
        text = text[:129].rstrip() + "…"
    return text


def _candidate_variant(card: VisualCardPlan) -> int:
    marker = str(card.card_id)
    for i in range(1, 6):
        if f"candidate_{i}" in marker:
            return i
    return 1


def _candidate_cues(schema: SkillSchema, card: VisualCardPlan) -> List[str]:
    cues: List[str] = []
    cues.extend(card.exact_text_overlays or [])
    cues.extend(card.must_show or [])
    cues.extend(schema.api_endpoints[:3])
    cues.extend(schema.tools_or_classes[:3])
    cues.extend(schema.inputs[:3])
    cues.extend(schema.outputs[:3])
    return unique_keep_order([normalize_label(x, 30) for x in cues], max_items=9)


def _candidate_query_items(schema: SkillSchema, card: VisualCardPlan) -> List[str]:
    items: List[str] = []
    items.extend(card.retrieval_targets or [])
    items.extend(schema.main_intents or [])
    items.extend(schema.trigger_queries or [])
    return unique_keep_order(items, max_items=4)


def _candidate_output_items(schema: SkillSchema) -> List[str]:
    items: List[str] = []
    items.extend(schema.outputs or [])
    items.extend(schema.api_endpoints[:2])
    return unique_keep_order(items, max_items=4)


def render_candidate_summary(draw: ImageDraw.ImageDraw, schema: SkillSchema, card: VisualCardPlan, base: Image.Image):
    """Concise candidate summary card.

    This renderer is intentionally lighter than the old overview card:
    fewer bullets, shorter labels, and a stronger central retrieval concept.
    """
    variant = _candidate_variant(card)

    sec_font = find_font(22, bold=True)
    body_font = find_font(17)
    small_font = find_font(15)
    small_bold = find_font(16, bold=True)
    label_font = find_font(15, bold=True)

    if variant == 3:
        left_title, right_title, center_title = "Inputs", "Outputs", "Skill contract"
    elif variant == 4:
        left_title, right_title, center_title = "Start", "Result", "Execution path"
    elif variant == 5:
        left_title, right_title, center_title = "Matches", "Avoid", "Boundary cues"
    elif variant == 2:
        left_title, right_title, center_title = "User queries", "Returns", "Query match"
    else:
        left_title, right_title, center_title = "Retrieve for", "Returns", "Core summary"

    left_box = (58, 190, 386, 500)
    center_box = (422, 214, 922, 476)
    right_box = (958, 190, 1286, 500)
    cue_box = (94, 560, 1250, 696)

    composed = base.convert("RGBA")
    for box in [left_box, center_box, right_box, cue_box]:
        composed = add_shadow(composed, box, radius=24, opacity=42)
    base.paste(composed.convert("RGB"))
    draw = ImageDraw.Draw(base)

    for box in [left_box, center_box, right_box, cue_box]:
        draw_round_box(draw, box, fill=(255, 255, 255, 232), outline=(192, 207, 230), radius=24)

    draw.text((left_box[0] + 26, left_box[1] + 24), left_title, font=sec_font, fill=(23, 39, 63))
    if variant == 3:
        left_items = schema.inputs[:4]
    elif variant == 4:
        left_items = _candidate_query_items(schema, card)[:2] + schema.inputs[:2]
    else:
        left_items = _candidate_query_items(schema, card)
    draw_bullets(draw, left_box[0] + 28, left_box[1] + 68, left_items, body_font, max_width=left_box[2] - left_box[0] - 58, max_items=4)

    draw.text((center_box[0] + 28, center_box[1] + 24), center_title, font=sec_font, fill=(23, 39, 63))
    central = card.purpose if variant in {2, 5} else (schema.visual_core or card.purpose or schema.skill_name)
    draw_text_block(
        draw,
        (center_box[0] + 28, center_box[1] + 66),
        normalize_label(central, 150),
        small_bold,
        fill=(31, 55, 94),
        max_width=center_box[2] - center_box[0] - 56,
        line_gap=5,
        max_lines=4,
    )

    path_labels = _candidate_cues(schema, card)[:5]
    px = center_box[0] + 34
    py = center_box[1] + 166
    node_w = 78
    for i, label in enumerate(path_labels[:5]):
        x = px + i * 88
        draw.rounded_rectangle((x, py, x + node_w, py + 40), radius=16, fill=(238, 244, 252), outline=(179, 199, 228))
        draw_text_block(draw, (x + 8, py + 10), normalize_label(label, 12), small_font, fill=(45, 65, 95), max_width=node_w - 16, max_lines=1)
        if i < len(path_labels[:5]) - 1:
            draw.line((x + node_w + 4, py + 20, x + 84, py + 20), fill=(92, 120, 160), width=3)

    draw.text((right_box[0] + 26, right_box[1] + 24), right_title, font=sec_font, fill=(23, 39, 63))
    if variant == 5:
        right_items = schema.negative_intents[:4] or card.avoid_showing[:4]
    elif variant == 4:
        right_items = _candidate_output_items(schema)[:4]
    else:
        right_items = _candidate_output_items(schema)
    draw_bullets(draw, right_box[0] + 28, right_box[1] + 68, right_items, body_font, max_width=right_box[2] - right_box[0] - 58, max_items=4)

    draw.text((cue_box[0] + 28, cue_box[1] + 22), "Retrieval cues", font=sec_font, fill=(23, 39, 63))
    cues = _candidate_cues(schema, card)
    draw_pills(
        draw,
        cue_box[0] + 28,
        cue_box[1] + 68,
        cues,
        label_font,
        fill=(241, 245, 249),
        outline=(207, 216, 229),
        text_fill=(58, 68, 84),
        max_width=cue_box[2] - 32,
        max_items=9,
    )

    badge = f"candidate {variant}/5"
    bw, bh = text_size(draw, badge, small_font)
    draw.rounded_rectangle((CANVAS_W - 54 - bw, 132, CANVAS_W - 30, 132 + bh + 12), radius=14, fill=(235, 242, 252), outline=(190, 205, 228))
    draw.text((CANVAS_W - 42 - bw, 138), badge, font=small_font, fill=(65, 85, 118))

    footer_font = find_font(14)
    footer = "candidate summary image for retrieval-aware selection"
    fw, _ = text_size(draw, footer, footer_font)
    draw.text((CANVAS_W - 24 - fw, CANVAS_H - 24), footer, font=footer_font, fill=(110, 122, 139))


def render_overview(draw: ImageDraw.ImageDraw, schema: SkillSchema, card: VisualCardPlan, base: Image.Image):
    sec_font = find_font(23, bold=True)
    body_font = find_font(17)
    body_small = find_font(16)
    body_small_bold = find_font(16, bold=True)
    pill_font = find_font(15)
    number_font = find_font(16, bold=True)

    left_box = (48, 182, 360, 484)
    right_box = (984, 182, 1296, 484)
    center_tag = (462, 338, 882, 432)
    process_box = (188, 514, 1156, 692)
    caution_box = (244, 698, 1100, 742)

    # Shadows are drawn on a local image and pasted back.
    composed = base.convert("RGBA")
    for box in [left_box, right_box, center_tag, process_box, caution_box]:
        composed = add_shadow(composed, box, radius=22)
    base.paste(composed.convert("RGB"))

    # Rebind draw after paste.
    draw = ImageDraw.Draw(base)

    for box in [left_box, right_box, center_tag, process_box, caution_box]:
        draw_round_box(draw, box, fill=(255, 255, 255, 232), outline=(192, 207, 230), radius=24)

    # Left: retrieval triggers.
    draw.text((left_box[0] + 28, left_box[1] + 24), "Retrieve for", font=sec_font, fill=(23, 39, 63))
    draw_bullets(
        draw,
        left_box[0] + 30,
        left_box[1] + 66,
        _overview_retrieve_for(schema, card),
        body_font,
        max_width=left_box[2] - left_box[0] - 60,
        max_items=4,
    )

    # Right: outputs.
    draw.text((right_box[0] + 28, right_box[1] + 24), "Returns", font=sec_font, fill=(23, 39, 63))
    draw_bullets(
        draw,
        right_box[0] + 30,
        right_box[1] + 66,
        _overview_returns(schema),
        body_font,
        max_width=right_box[2] - right_box[0] - 60,
        max_items=5,
    )

    # Center: one-sentence capability.
    cx = center_tag[0] + 20
    cy = center_tag[1] + 14
    draw.text((cx, cy), "What this skill does", font=body_small, fill=(83, 100, 121))
    draw_text_block(
        draw,
        (cx, cy + 24),
        _overview_center_label(schema),
        body_small_bold,
        fill=(31, 55, 94),
        max_width=center_tag[2] - center_tag[0] - 40,
        line_gap=4,
        max_lines=3,
    )

    # Bottom: compact execution path.
    draw.text((process_box[0] + 28, process_box[1] + 22), "Execution path", font=sec_font, fill=(23, 39, 63))

    steps = _overview_steps(schema, card)
    step_y = process_box[1] + 78
    step_w = 150
    step_h = 56
    gap = 18
    sx = process_box[0] + 38

    for idx, step in enumerate(steps[:5]):
        x1 = sx + idx * (step_w + gap)
        x2 = x1 + step_w
        y1 = step_y
        y2 = y1 + step_h

        draw_round_box(draw, (x1, y1, x2, y2), fill=(245, 249, 255), outline=(188, 203, 225), radius=18)
        draw.ellipse((x1 + 12, y1 + 12, x1 + 36, y1 + 36), fill=(226, 236, 251), outline=(132, 164, 214))
        draw.text((x1 + 24, y1 + 24), str(idx + 1), font=number_font, fill=(55, 92, 145), anchor="mm")
        draw_text_block(
            draw,
            (x1 + 44, y1 + 14),
            normalize_label(step, 22),
            body_small,
            fill=(43, 53, 69),
            max_width=step_w - 54,
            line_gap=3,
            max_lines=2,
        )

        if idx < min(len(steps), 5) - 1:
            ax1 = x2 + 4
            ax2 = x2 + gap - 4
            ay = y1 + step_h // 2
            draw.line((ax1, ay, ax2, ay), fill=(91, 118, 159), width=4)
            draw.polygon([(ax2, ay), (ax2 - 10, ay - 7), (ax2 - 10, ay + 7)], fill=(91, 118, 159))

    # Requirements.
    draw.text((process_box[0] + 28, process_box[1] + 148), "Requirements", font=body_small, fill=(78, 95, 120))
    draw_pills(
        draw,
        process_box[0] + 28,
        process_box[1] + 172,
        _overview_requirements(schema),
        pill_font,
        fill=(241, 245, 249),
        outline=(207, 216, 229),
        text_fill=(58, 68, 84),
        max_width=process_box[2] - 28,
        max_items=8,
    )

    # Caution.
    draw.text((caution_box[0] + 20, caution_box[1] + 12), "Note", font=body_small, fill=(57, 78, 112))
    draw_text_block(
        draw,
        (caution_box[0] + 72, caution_box[1] + 10),
        _overview_caution(schema),
        body_small,
        fill=(52, 64, 82),
        max_width=caution_box[2] - caution_box[0] - 92,
        max_lines=2,
    )

    footer_font = find_font(14)
    footer = "overview summary card for multimodal skill retrieval"
    fw, _ = text_size(draw, footer, footer_font)
    draw.text((CANVAS_W - 24 - fw, CANVAS_H - 24), footer, font=footer_font, fill=(110, 122, 139))


# -------------------------
# Flow and API renderers
# -------------------------

def render_flow(draw: ImageDraw.ImageDraw, schema: SkillSchema, card: VisualCardPlan):
    title_f = find_font(23, bold=True)
    text_f = find_font(18)
    step_f = find_font(20, bold=True)

    steps = card.exact_text_overlays or []
    if len(steps) < 4:
        steps = unique_keep_order((schema.inputs[:2] + schema.api_endpoints[:3] + schema.outputs[:3]), max_items=8)
    if len(steps) < 4:
        steps = ["Parse user query", "Fill required inputs", "Call skill function/API", "Return structured result"]

    x0, y0 = 80, 210
    box_w, box_h = 255, 120
    gap_x, gap_y = 70, 80
    positions = []

    for idx in range(min(8, len(steps))):
        row, col = divmod(idx, 4)
        x = x0 + col * (box_w + gap_x)
        y = y0 + row * (box_h + gap_y)
        positions.append((x, y))
        draw_round_box(draw, (x, y, x + box_w, y + box_h), fill=(255, 255, 255, 232), outline=(193, 206, 224), radius=22)
        draw.ellipse((x + 18, y + 18, x + 54, y + 54), fill=(232, 238, 247), outline=(142, 168, 210), width=2)
        draw.text((x + 36, y + 36), str(idx + 1), font=step_f, fill=(38, 70, 120), anchor="mm")
        draw_text_block(draw, (x + 68, y + 20), normalize_label(steps[idx], 45), text_f, max_width=165, max_lines=3)

    for i in range(len(positions) - 1):
        x, y = positions[i]
        nx, ny = positions[i + 1]
        if ny == y:
            start = (x + box_w, y + box_h // 2)
            end = (nx, ny + box_h // 2)
        else:
            start = (x + box_w // 2, y + box_h)
            end = (nx + box_w // 2, ny)
        draw.line((start[0], start[1], end[0], end[1]), fill=(85, 105, 135), width=3)
        draw.ellipse((end[0] - 5, end[1] - 5, end[0] + 5, end[1] + 5), fill=(85, 105, 135))

    cue_box = (78, 610, 1266, 716)
    draw_round_box(draw, cue_box, fill=(255, 255, 255, 232), outline=(203, 213, 225), radius=22)
    draw.text((108, 632), "Good query matches", font=title_f, fill=(20, 40, 70))
    draw_bullets(draw, 108, 670, schema.main_intents[:4], text_f, 520, max_items=4)
    draw.text((720, 632), "Do not match", font=title_f, fill=(20, 40, 70))
    draw_bullets(draw, 720, 670, schema.negative_intents[:3], text_f, 500, max_items=3)


def render_api_contract(draw: ImageDraw.ImageDraw, schema: SkillSchema, card: VisualCardPlan):
    title_f = find_font(23, bold=True)
    text_f = find_font(18)

    sections = [
        ("Inputs", schema.inputs),
        ("Functions / API", unique_keep_order(schema.tools_or_classes[:5] + schema.api_endpoints[:5], max_items=8)),
        ("Outputs", schema.outputs),
        ("Errors / Limits", unique_keep_order(schema.error_modes[:4] + schema.constraints[:4], max_items=8)),
    ]

    x0, y0 = 54, 195
    col_w = 295
    gap = 28
    h = 470

    for idx, (name, items) in enumerate(sections):
        x = x0 + idx * (col_w + gap)
        draw_round_box(draw, (x, y0, x + col_w, y0 + h), fill=(255, 255, 255, 232), outline=(203, 213, 225), radius=24)
        draw.text((x + 24, y0 + 26), name, font=title_f, fill=(20, 40, 70))
        draw_bullets(draw, x + 24, y0 + 76, items[:8], text_f, col_w - 48, max_items=8)

    bottom = (54, 690, 1290, 736)
    draw.rounded_rectangle(bottom, radius=18, fill=(241, 245, 249), outline=(203, 213, 225))
    caption = "Retrieval keys: " + ", ".join(unique_keep_order((schema.domain + schema.task_type + schema.main_intents)[:8]))
    draw_text_block(draw, (80, 702), caption, find_font(18), max_width=1160, max_lines=1)


# -------------------------
# Public entry point
# -------------------------

def render_card(
    schema: SkillSchema,
    card: VisualCardPlan,
    out_path: str | Path,
    background_path: Optional[str | Path] = None,
    w: int = CANVAS_W,
    h: int = CANVAS_H,
) -> Path:
    img = make_base(background_path, w, h)
    draw = ImageDraw.Draw(img)
    header(draw, schema, card)

    if str(card.card_id).startswith("candidate_"):
        render_candidate_summary(draw, schema, card, img)
    elif card.card_type == "flow":
        render_flow(draw, schema, card)
    elif card.card_type == "api_contract":
        render_api_contract(draw, schema, card)
    else:
        render_overview(draw, schema, card, img)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out
