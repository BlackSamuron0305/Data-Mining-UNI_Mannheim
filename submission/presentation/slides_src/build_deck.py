"""Build the final presentation from the WIM template.

Run make_plots.py first. Writes submission/presentation/final_presentation.pptx.
"""

import copy
import io
import zipfile
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
IMG = HERE / "img"
ROOT = HERE.parents[2]
TEMPLATE = HERE / "template_en.potx"
EVAL_FIG = ROOT / "data" / "05_evaluation" / "stratified_balanced" / "figures"
OUT = HERE.parent / "final_presentation.pptx"

NAVY = RGBColor(0x00, 0x30, 0x56)
BLUE = RGBColor(0x5B, 0x84, 0xB1)
LIGHT = RGBColor(0xC9, 0xD6, 0xE3)
PALE = RGBColor(0xEE, 0xF2, 0xF6)
RED = RGBColor(0xC0, 0x39, 0x2B)
PALE_RED = RGBColor(0xF8, 0xE5, 0xE3)
GREY = RGBColor(0x7A, 0x86, 0x91)
DARK = RGBColor(0x33, 0x3F, 0x48)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

L = 1.51
R = 11.82
W = R - L
FOOTER = "IE500 Data Mining, Team 5"
STEPS = ["Selection", "Preprocessing", "Transformation", "Data Mining", "Evaluation"]

LAYOUT_TITLE = 0
LAYOUT_CONTENT = 1
LAYOUT_PLAIN_TITLE = 3


def open_template():
    """Open the .potx as a presentation (python-pptx only reads .pptx)."""
    src = zipfile.ZipFile(TEMPLATE)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename == "[Content_Types].xml":
                data = data.replace(b"presentationml.template.main+xml", b"presentationml.presentation.main+xml")
            dst.writestr(item, data)
    buffer.seek(0)
    prs = Presentation(buffer)
    slide_ids = prs.slides._sldIdLst
    for slide_id in list(slide_ids):
        prs.part.drop_rel(slide_id.rId)
        slide_ids.remove(slide_id)
    return prs


def new_slide(prs, title, layout=LAYOUT_CONTENT, step=None):
    """Add a slide with title, footer, slide number and an optional step strip."""
    slide = prs.slides.add_slide(prs.slide_layouts[layout])
    for ph in list(slide.placeholders):
        kind = ph.placeholder_format.type
        if ph.placeholder_format.idx == 0:
            ph.text = title
            if layout == LAYOUT_CONTENT:
                ph.left, ph.top = 1378800, 612001
                ph.width = Inches(7.9)
                ph.height = Inches(0.62)
        elif layout == LAYOUT_CONTENT or kind not in (2, 4):
            ph._element.getparent().remove(ph._element)
    for ph in slide.slide_layout.placeholders:
        kind = ph.placeholder_format.type
        if kind in (15, 13):
            element = copy.deepcopy(ph._element)
            slide.shapes._spTree.append(element)
    for ph in slide.placeholders:
        if ph.placeholder_format.type == 15:
            ph.text = FOOTER
    if step is not None:
        step_strip(slide, step)
    return slide


def step_strip(slide, active):
    """Draw the five steps as chevrons and highlight the current one."""
    width, top, height = 1.6, 1.42, 0.36
    for i, name in enumerate(STEPS):
        kind = MSO_SHAPE.PENTAGON if i == 0 else MSO_SHAPE.CHEVRON
        shape = slide.shapes.add_shape(kind, Inches(L + i * (width - 0.02)), Inches(top),
                                       Inches(width), Inches(height))
        if i == active:
            fill, color = NAVY, WHITE
        elif i < active:
            fill, color = LIGHT, NAVY
        else:
            fill, color = PALE, GREY
        shape.adjustments[0] = 0.35
        style(shape, fill)
        write(shape.text_frame, f"{i + 1} {name}", 11, color, bold=(i == active), align="c", margin=0)


def style(shape, fill=None, line=None, line_width=1.25):
    """Set fill and outline of a shape, without shadow."""
    if fill is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(line_width)
    shape.shadow.inherit = False


def write(frame, lines, size=16, color=DARK, bold=False, align="l", anchor="m", margin=0.06):
    """Write one line or a list of lines into a text frame.

    A line can be a string or a tuple (text, size, color, bold).
    """
    if isinstance(lines, str):
        lines = [lines]
    frame.word_wrap = True
    frame.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    for side in ("left", "right", "top", "bottom"):
        setattr(frame, f"margin_{side}", Inches(margin))
    for i, line in enumerate(lines):
        text, s, c, b = (line, size, color, bold) if isinstance(line, str) else line
        para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        para.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        run = para.add_run()
        run.text = text
        run.font.size = Pt(s)
        run.font.color.rgb = c
        run.font.bold = b
        run.font.name = "Calibri"


def text(slide, x, y, w, h, lines, size=16, color=DARK, bold=False, align="l", anchor="t"):
    """Add a text box."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    write(box.text_frame, lines, size, color, bold, align, anchor, margin=0)
    return box


def box(slide, x, y, w, h, lines, fill=PALE, size=15, color=DARK, bold=False, align="c",
        anchor="m", line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    """Add a filled box with text."""
    item = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        item.adjustments[0] = 0.08
    style(item, fill, line)
    write(item.text_frame, lines, size, color, bold, align, anchor, margin=0.1)
    return item


def picture(slide, name, x, y, w=None, h=None, folder=IMG):
    """Add a picture by width or height in inches."""
    return slide.shapes.add_picture(str(folder / name), Inches(x), Inches(y),
                                    Inches(w) if w else None, Inches(h) if h else None)


def line(slide, x1, y1, x2, y2, color=GREY, width=1.5, dashed=False):
    """Add a straight line."""
    item = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    item.line.color.rgb = color
    item.line.width = Pt(width)
    if dashed:
        item.line.dash_style = 4
    return item


def notes(slide, words):
    """Set the speaker notes."""
    slide.notes_slide.notes_text_frame.text = words


def table(slide, x, y, w, rows, widths, size=12, row_height=0.36):
    """Add a table: first row is the header."""
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                                   Inches(row_height * len(rows)))
    grid = shape.table
    grid.first_row = True
    for j, width in enumerate(widths):
        grid.columns[j].width = Inches(width)
    for i, row in enumerate(rows):
        grid.rows[i].height = Inches(row_height)
        for j, value in enumerate(row):
            cell = grid.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if i == 0 else (PALE if i % 2 == 0 else WHITE)
            bold = i == 0 or (isinstance(value, str) and value.startswith("*"))
            value = value.lstrip("*") if isinstance(value, str) else value
            write(cell.text_frame, value, size, WHITE if i == 0 else DARK, bold, "l" if j == 0 else "c",
                  margin=0.05)
    return shape


def slide_title(prs):
    slide = new_slide(prs, "Predicting Blunders in Online Chess", LAYOUT_TITLE)
    for ph in slide.placeholders:
        if ph.placeholder_format.idx == 1:
            ph.text = "IE500 Data Mining · Team 5 · University of Mannheim"
    text(slide, L, 1.62, 8.0, 0.5,
         "Omar Ahmed Mohamed Taha Radwan · Yeuk Yu Lam · Laith Philipp Sandouk · "
         "Arhan Erdogan · Jonas Stammer · Jaden Tan Eden", 12, GREY)
    notes(slide, "Hello, we are Team 5. Our project asks whether a model can see a chess blunder coming before "
                 "the move is played. We follow the five steps of the data mining process, one step at a time.")


def slide_problem(prs):
    slide = new_slide(prs, "One move can decide a game")
    picture(slide, "board.png", L, 2.0, h=4.3)
    text(slide, 6.3, 2.0, 5.5, 0.3, "lichess.org/Eh02O2q8 · 10-minute game · ratings 1413 vs 1452", 13, GREY)
    text(slide, 6.3, 2.35, 5.5, 0.6, [("29. Qc3??", 32, RED, True)])
    text(slide, 8.6, 2.5, 3.2, 0.4, "clock 0:40 against 6:22", 16, GREY)
    text(slide, 6.3, 3.05, 5.5, 0.8, [("47 %  →  3 %", 44, NAVY, True)])
    text(slide, 6.3, 3.85, 5.5, 0.4, "White's chance to win, one move later", 16, DARK)
    box(slide, 6.3, 4.5, 5.52, 1.15, "Can a model tell, before the move, that a blunder is coming?",
        NAVY, 22, WHITE, True)
    text(slide, 6.3, 5.85, 5.5, 0.5, "Blunder: the mover's chance to win drops by 15 points or more "
                                     "(Lichess marks it ??)", 13, GREY)
    notes(slide, "Here White has 40 seconds left against more than six minutes and puts the queen on c3, "
                 "where it is simply taken. The chance to win falls from 47 to 3 percent. Lichess calls a move a "
                 "blunder when the win chance drops by at least 15 points. Engines tell how good a position is, "
                 "but not how likely a human with this rating and this clock is to go wrong. That is our "
                 "question: can we predict a blunder before it is played?")


def slide_data(prs):
    slide = new_slide(prs, "Data: one month of Lichess games")
    picture(slide, "lichess.png", L, 2.05, h=0.85)
    stats = [("89.6 M", "games in September 2026 (29 GB)", NAVY),
             ("582 M", "moves in the 8.8 M complete games", NAVY),
             ("5.5 %", "of the moves are blunders", RED)]
    for i, (number, caption, color) in enumerate(stats):
        x = 2.65 + i * 3.1
        text(slide, x, 1.95, 3.0, 0.65, [(number, 36, color, True)])
        text(slide, x, 2.6, 3.0, 0.4, caption, 14, GREY)
    text(slide, L, 3.25, 6.5, 0.35, "Blunder rate by situation", 16, NAVY, True)
    picture(slide, "when_blunder.png", L, 3.6, h=2.85)
    box(slide, 8.0, 3.7, 3.82, 2.5,
        [("94.5 %", 36, NAVY, True),
         ("right by always guessing \"no blunder\"", 15, DARK, False),
         ("", 8, DARK, False),
         ("So accuracy is useless: we score with PR-AUC and log loss", 15, NAVY, True)],
        PALE)
    notes(slide, "We use the Lichess open database, September 2026: almost 90 million games. Only games that "
                 "someone had analysed carry the blunder marks, which leaves 8.8 million complete games with "
                 "582 million moves. 5.5 percent of the moves are blunders. The rate depends on the situation: "
                 "weaker players and players short on time blunder more, and right after the opponent's own big "
                 "error the rate jumps to 28 percent. Because blunders are rare, always saying 'no blunder' is "
                 "94.5 percent accurate, so we judge models by PR-AUC, how well they rank the risky moves, and "
                 "by log loss, how good their probabilities are.")


def slide_roadmap(prs):
    slide = new_slide(prs, "Our path: the five steps of the KDD process")
    details = ["350,000 of the 8.8 M games", "53 features known before the move",
               "one pipeline per learner", "8 learners × 2 feature sets", "70,000 unseen games"]
    width = 2.1
    for i, (name, detail) in enumerate(zip(STEPS, details)):
        x = L + i * (width - 0.05)
        kind = MSO_SHAPE.PENTAGON if i == 0 else MSO_SHAPE.CHEVRON
        shape = slide.shapes.add_shape(kind, Inches(x), Inches(2.6), Inches(width), Inches(1.0))
        shape.adjustments[0] = 0.3
        style(shape, NAVY if i % 2 == 0 else BLUE)
        write(shape.text_frame, [(str(i + 1), 22, WHITE, True), (name, 15, WHITE, True)], align="c", margin=0)
        text(slide, x + 0.25, 3.8, width - 0.4, 0.9, detail, 15, DARK, align="c")
    text(slide, L, 2.05, 4.0, 0.4, "Lichess games (PGN)", 15, GREY)
    text(slide, R - 4.0, 2.05, 4.0, 0.4, "Can a blunder be foreseen?", 15, GREY, align="r")
    line(slide, L, 5.0, R, 5.0, LIGHT, 2)
    text(slide, L, 5.2, W, 0.5, "Fayyad et al. (1996). Our report and our code follow the same five steps.",
         13, GREY)
    notes(slide, "We follow the knowledge discovery process by Fayyad: selection, preprocessing, "
                 "transformation, data mining and evaluation. Our report and our code folders follow these "
                 "five steps, and so does this talk. The bar at the top of the next slides shows where we are.")


SLATE = RGBColor(0x4A, 0x55, 0x60)
CARD = RGBColor(0xF2, 0xF5, 0xF8)
CARD_MAIN = RGBColor(0xE3, 0xEB, 0xF3)
BAR_GREY = RGBColor(0xB8, 0xC4, 0xD0)

# Entrance animations, noted while the slides are drawn and applied in PowerPoint (python-pptx cannot animate):
# slide title -> [(shape name, effect, trigger)]; effect "fade" or "wipe" (from the left), trigger "click", "with"
# (with the previous) or "after" (after the previous)
ANIMATIONS: dict[str, list[tuple[str, str, str]]] = {}


def animate(slide, shape, label, effect="fade", trigger="with"):
    """Name a shape and note its entrance animation."""
    shape.name = label
    ANIMATIONS.setdefault(slide.shapes.title.text, []).append((label, effect, trigger))
    return shape


def arrow_down(slide, x_center, y):
    item = slide.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(x_center - 0.11), Inches(y), Inches(0.22),
                                  Inches(0.25))
    style(item, RED)
    return item


def slide_selection(prs):
    """The way from the month to our games, step by step, then the three designs we tried (bottom to top)."""
    slide = new_slide(prs, "Selection: from 89.6 M games to 350,000")
    center = L + 2.55
    levels = [("89.6 M games in the file", 5.1, BLUE), ("8.8 M analyzed games", 4.6, NAVY),
              ("350,000 drawn as whole games", 4.1, NAVY)]
    for i, (label, width, color) in enumerate(levels):
        y = 1.85 + i * 0.92
        if i:
            animate(slide, arrow_down(slide, center, y - 0.265), f"Flow arrow {i}", trigger="click")
        animate(slide, box(slide, center - width / 2, y, width, 0.64, [(label, 16, WHITE, True)], color,
                           shape=MSO_SHAPE.RECTANGLE), f"Flow {i + 1}", trigger="with" if i else "click")
    y = 1.85 + 3 * 0.92
    animate(slide, arrow_down(slide, center - 0.45, y - 0.265), "Flow arrow 3", trigger="click")
    animate(slide, arrow_down(slide, center + 1.375, y - 0.265), "Flow arrow 4")
    animate(slide, box(slide, center - 1.8, y, 2.7, 0.64, [("280,000 training", 15, WHITE, True)], NAVY,
                       shape=MSO_SHAPE.RECTANGLE), "Flow training")
    animate(slide, box(slide, center + 0.95, y, 0.85, 0.64, [("70,000", 13, WHITE, True), ("test", 12, WHITE, False)],
                       RED, shape=MSO_SHAPE.RECTANGLE), "Flow test")
    animate(slide, text(slide, L, 5.45, 5.1, 0.35, "Split by game: no game gives moves to both parts.", 14, SLATE,
                        align="c"), "Flow split")
    # the three designs, from the one we only checked up to our main run
    cards = [("Random", "Chance decides: group shares are off by ±3.8 %", "checked, not used", SLATE, GREY, CARD,
              4.95),
             ("Stratified", "Every group gets exactly its share", "comparison run", NAVY, BLUE, CARD, 3.35),
             ("Stratified Balanced", "Swap games until every bucket matches the month's blunder rate", "main run",
              NAVY, NAVY, CARD_MAIN, 1.75)]
    x, h = 7.3, 1.5
    for i, (name, what, tag, color, tag_color, fill, y) in enumerate(cards):
        animate(slide, box(slide, x, y, R - x, h, [(name, 20, color, True), (what, 16, SLATE, False)], fill,
                           align="l", anchor="t"), f"Method card {i + 1}", trigger="click")
        animate(slide, box(slide, x + 0.2, y + h - 0.45, 2.08, 0.33, [(tag, 14, WHITE, True)], tag_color),
                f"Method tag {i + 1}")
    notes(slide, "Click 1: the file has 89.6 million games. "
                 "Click 2: we keep the 8.8 million complete games: the four speeds from bullet to classical, "
                 "analysed, no computer players, finished normally. "
                 "Click 3: running Stockfish on every move of the month would take 6,500 core-hours, so we draw "
                 "350,000 whole games. "
                 "Click 4: and split them by game, 280,000 for training and 70,000 for testing, so that no game is "
                 "in both. "
                 "Clicks 5 to 7: three ways to draw them. Random: every group gets its share only on average; the "
                 "group shares were off by 3.8 percent, and the rarest group got 8 games instead of 4. Stratified: "
                 "every group of speed and the players' mean rating gets exactly its share, at random inside; that "
                 "is our comparison run. Stratified balanced: on top of that we swap games until every bucket has "
                 "the month's blunder rate; that is our main run. How the last two work is the next slide.")


def formula(slide, x, y, factors, result, prefix):
    """Chips 'a × b = result' in one row, appearing with the previous shape."""
    k = 0
    for i, factor in enumerate(factors):
        if i:
            animate(slide, text(slide, x, y + 0.02, 0.24, 0.34, "×", 15, SLATE, True, align="c"), f"{prefix} {k}")
            k, x = k + 1, x + 0.24
        width = 0.3 + 0.075 * len(factor)
        animate(slide, box(slide, x, y, width, 0.36, [(factor, 12, NAVY, True)], LIGHT), f"{prefix} {k}")
        k, x = k + 1, x + width
    animate(slide, text(slide, x + 0.06, y + 0.01, 1.7, 0.36, f"= {result}", 15, NAVY, True), f"{prefix} {k}")


def slide_designs(prs):
    """How the stratified and the balanced draw work: groups get their share, then games are swapped until the
    buckets have the month's blunder rates; one bucket as an example."""
    slide = new_slide(prs, "Selection: how stratified and balanced draw")
    top, height, w = 1.75, 2.15, 5.03
    # 1 stratified: 28 groups, each gets its share
    x = L
    animate(slide, box(slide, x, top, w, height, [], CARD), "Stratified panel", trigger="click")
    animate(slide, text(slide, x + 0.2, top + 0.1, w - 0.4, 0.4, "Stratified: every group gets its share", 16, NAVY,
                        True), "Stratified head")
    formula(slide, x + 0.2, top + 0.58, ["speed", "players' mean rating"], "28 groups", "Stratified formula")
    grid = slide.shapes.add_group_shape()
    for r, speed in enumerate(["bullet", "blitz", "rapid", "classical"]):
        label = grid.shapes.add_textbox(Inches(x + 0.2), Inches(top + 1.1 + r * 0.25), Inches(0.8), Inches(0.22))
        write(label.text_frame, speed, 10, SLATE, align="r", margin=0)
        for c in range(7):
            cell = grid.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 1.1 + c * 0.25),
                                         Inches(top + 1.11 + r * 0.25), Inches(0.21), Inches(0.21))
            style(cell, LIGHT)
    animate(slide, grid, "Stratified grid")
    animate(slide, text(slide, x + 3.0, top + 1.08, w - 3.15, 0.95,
                        "exactly its share of the month, games drawn at random inside", 13, SLATE),
            "Stratified rule")
    # 2 balanced: swap games inside a group, judged on 756 buckets
    x = R - w
    animate(slide, box(slide, x, top, w, height, [], CARD_MAIN), "Balanced panel", trigger="click")
    animate(slide, text(slide, x + 0.2, top + 0.1, w - 0.4, 0.4, "Balanced: then swap games", 16, NAVY, True),
            "Balanced head")
    formula(slide, x + 0.2, top + 0.58, ["speed", "mover's rating", "time left"], "756 buckets", "Balanced formula")
    swap = slide.shapes.add_shape(MSO_SHAPE.UP_DOWN_ARROW, Inches(x + 0.25), Inches(top + 1.1), Inches(0.26),
                                  Inches(0.85))
    style(swap, GREY)
    animate(slide, swap, "Balanced swap")
    animate(slide, box(slide, x + 0.65, top + 1.08, 2.45, 0.38, [("out: many blunders in the bucket", 11, RED, True)],
                       PALE_RED), "Balanced out")
    animate(slide, box(slide, x + 0.65, top + 1.56, 2.45, 0.38, [("in: same group, fewer blunders", 11, NAVY, True)],
                       LIGHT), "Balanced in")
    animate(slide, text(slide, x + 3.25, top + 1.08, w - 3.4, 0.95,
                        "kept only if all buckets together get closer to the month", 12, SLATE), "Balanced rule")
    # 3 one bucket, before and after (the distance over all buckets is a backup slide)
    x, y = L + (W - w) / 2, 4.15
    animate(slide, text(slide, x, y, w, 0.3, "One bucket: bullet · 1750–2000 · 1:30–2:00 left", 14, NAVY, True),
            "Bucket label", trigger="click")
    animate(slide, box(slide, x, y + 0.4, 1.67, 1.06, [("4.16 %", 28, RED, True), ("drawn", 14, SLATE, False)],
                       PALE_RED), "Bucket drawn")
    right = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 1.91), Inches(y + 0.73), Inches(1.06),
                                   Inches(0.39))
    style(right, RED)
    animate(slide, right, "Bucket swap arrow", effect="wipe", trigger="after")
    animate(slide, box(slide, x + w - 1.67, y + 0.4, 1.67, 1.06,
                       [("3.79 %", 28, NAVY, True), ("= the month", 14, SLATE, False)], LIGHT),
            "Bucket month", trigger="after")
    animate(slide, text(slide, x, y + 1.6, w, 0.33, "Swap a blunder-heavy game for a spare one", 16, SLATE),
            "Bucket note")
    notes(slide, "Click 1: stratified. A group is a speed times the players' mean rating, 28 groups. Every group gets "
                 "exactly its share of the month, and inside a group the games are drawn at random. "
                 "Click 2: balanced goes finer. A bucket is a speed times the mover's rating times the time left in "
                 "30-second steps, 756 buckets. We take a drawn game and a spare game of the same group, so every "
                 "group keeps its size, and swap them only if all buckets together get closer to the month's "
                 "blunder rates. "
                 "Click 3: one bucket: bullet, mover rated 1750 to 2000, 1:30 to 2:00 on the clock. The stratified "
                 "draw had 4.16 percent blunders, 1,935 of 46,485 moves; after the swaps 3.79 percent, 1,788 of "
                 "47,201 moves, exactly the month. We trained every model on both draws; which one is better "
                 "comes in the evaluation. (How close each draw is over all buckets: backup slide.)")


LEAKS = [
    ("after the move", ["?? mark", "loss", "eval after", "clock after", "time spent"]),
    ("after the game", ["result", "rating change", "termination", "game length"]),
    ("later / names", ["opening name", "early opening code", "2 player names"]),
]

KEEP, DERIVED, REDUNDANT, WEAK = "keep", "derived", "redundant", "weak"

FEATURES = [
    ("Game", 0, [("speed", KEEP), ("start time", DERIVED), ("increment", DERIVED), ("colour", WEAK),
                 ("move number", KEEP), ("hour", WEAK), ("kind of event", WEAK), ("opening (ECO)", KEEP)]),
    ("Rating", 1, [("mover's rating", KEEP), ("opponent's rating", DERIVED), ("rating gap", WEAK)]),
    ("Evaluation", 1, [("win chance", KEEP), ("eval in pawns", DERIVED)]),
    ("Clock", 2, [("clock", KEEP), ("opponent's clock", DERIVED), ("share of time left", KEEP),
                  ("clock gap", KEEP), ("own time, last", KEEP), ("own time, recent", KEEP),
                  ("opp. time, last", KEEP)]),
    ("History", 3, [("own last loss", KEEP), ("own mean loss", KEEP), ("own recent loss", KEEP),
                    ("own largest loss", KEEP), ("own inaccuracies", KEEP), ("own mistakes", KEEP),
                    ("own blunders", KEEP), ("moves since error", KEEP), ("opp. last loss", KEEP),
                    ("opp. recent loss", KEEP), ("opp. mistakes", KEEP), ("opp. blunders", KEEP)]),
    ("Board", 4, [("legal moves", KEEP), ("in check", WEAK), ("own material", DERIVED),
                  ("opp. material", DERIVED), ("material gap", KEEP), ("total material", KEEP)]),
    ("Stockfish", 5, [("close to best", KEEP), ("gap to 2nd best", KEEP), ("gap to 3rd best", REDUNDANT),
                      ("gap to 4th best", REDUNDANT), ("gap to 5th best", KEEP), ("win chance, best", REDUNDANT),
                      ("moves scored", DERIVED), ("share: inaccuracy", KEEP)]),
    ("", 6, [("share: mistake", REDUNDANT), ("share: blunder", KEEP), ("worst move", KEEP),
             ("2nd worst", REDUNDANT), ("3rd worst", REDUNDANT), ("4th worst", REDUNDANT), ("5th worst", KEEP)]),
]

AMBER = RGBColor(0xF6, 0xE3, 0xC3)
BROWN = RGBColor(0x8A, 0x5A, 0x00)
SOFT_GREY = RGBColor(0xDD, 0xE2, 0xE7)
CHIP_STYLE = {KEEP: (NAVY, WHITE), DERIVED: (SOFT_GREY, GREY), REDUNDANT: (AMBER, BROWN), WEAK: (PALE_RED, RED)}


def chip(slide, x, y, w, h, label, fill, color, size=11, strike=False):
    """Add a small labelled chip; struck through when the feature was removed."""
    item = box(slide, x, y, w, h, [(label, size, color, False)], fill)
    if strike:
        for para in item.text_frame.paragraphs:
            for run in para.runs:
                run.font._element.set("strike", "sngStrike")
    return item


def slide_known_before(prs):
    slide = new_slide(prs, "Preprocessing: only what came before", step=1)
    size, gap, top = 0.42, 0.07, 2.05
    for i in range(16):
        x = L + i * (size + gap)
        if i < 9:
            fill, label, color, edge = LIGHT, str(i + 1), NAVY, None
        elif i == 9:
            fill, label, color, edge = RED, "N", WHITE, None
        else:
            fill, label, color, edge = None, "", GREY, LIGHT
        box(slide, x, top, size, size, [(label, 13, color, True)], fill, line=edge,
            shape=MSO_SHAPE.RECTANGLE)
    text(slide, L, top + 0.5, 4.4, 0.4, "known: moves, clocks, evaluations, errors", 13, NAVY)
    text(slide, L + 9 * (size + gap) - 0.2, top + 0.5, 0.82, 0.4, "blunder?", 14, RED, True, align="c")
    text(slide, L + 10 * (size + gap) + 0.25, top + 0.5, 3.0, 0.4, "rest of the game: never used", 13, GREY)
    text(slide, L, 3.2, 7.2, 0.4, "13 columns removed: they give the answer away", 16, RED, True)
    for row, (when, columns) in enumerate(LEAKS):
        y = 3.7 + row * 0.82
        text(slide, L, y + 0.1, 1.45, 0.4, when, 13, DARK, True)
        x = L + 1.5
        for name in columns:
            width = 0.4 + 0.08 * len(name)
            chip(slide, x, y, width, 0.5, name, PALE_RED, RED, 12, strike=True)
            x += width + 0.1
    box(slide, 8.95, 3.2, 2.87, 3.1,
        [("Leakage check", 17, RED, True),
         ("2,000 games cut at a random move; that move and all later ones changed", 13, DARK, False),
         ("0", 40, NAVY, True),
         ("features changed", 14, NAVY, True),
         ("(684 labels did)", 13, GREY, False)],
        PALE_RED)
    notes(slide, "Each row is one move, and it may only know what happened before that move. The label comes "
                 "from the evaluation after the move, so anything that sees the move or later gives the answer "
                 "away. We removed 13 such columns: the move's own mark, loss, evaluation, clock and time spent; "
                 "the result, rating change, termination and length of the game; the opening name and early "
                 "opening code, which Lichess derives from later moves; and the player names, so that a model "
                 "learns situations, not players. To prove there is no leak, we cut 2,000 games at a random move "
                 "and changed that move and everything after it: no feature changed, while 684 labels did.")


def slide_features(prs):
    slide = new_slide(prs, "Preprocessing: every feature, kept or cut", step=1)
    legend = [("kept", KEEP), ("follows from others", DERIVED), ("redundant (ρ ≥ 0.9)", REDUNDANT),
              ("weak (little information)", WEAK)]
    x = L
    for label, kind in legend:
        fill, color = CHIP_STYLE[kind]
        width = 0.35 + 0.08 * len(label)
        chip(slide, x, 1.95, width, 0.3, label, fill, color, 12, strike=(kind != KEEP))
        x += width + 0.12
    text(slide, 9.6, 1.93, R - 9.6, 0.35, "53 → 33 features", 16, NAVY, True, align="r")
    width, gap, pitch, chip_h = 1.39, 0.098, 0.3, 0.26
    tops = {}
    for name, column, features in FEATURES:
        x = L + column * (width + gap)
        y = tops.get(column, 2.45)
        if name:
            kept = sum(kind == KEEP for _, kind in features)
            if name == "Stockfish":
                kept, total = 7, 15
                head_w = 2 * width + gap
                text(slide, x, y, head_w, 0.3, f"+ added: Stockfish  {kept} of {total}", 13, BLUE, True, align="c")
            else:
                text(slide, x, y, width, 0.3, f"{name}  {kept} of {len(features)}", 13, NAVY, True, align="c")
            y += 0.34
        elif column == 6:
            y += 0.34
        for label, kind in features:
            fill, color = CHIP_STYLE[kind]
            if kind == KEEP and column >= 5:
                fill = BLUE
            chip(slide, x, y, width, chip_h, label, fill, color, 11, strike=(kind != KEEP))
            y += pitch
        tops[column] = y + 0.12
    notes(slide, "Here is every feature. We built 38 features in six groups by replaying every game, and "
                 "Stockfish added 15 more, in blue. Three fixed rules then cut them down. Grey ones follow from "
                 "others, for example the opponent's rating from the mover's rating and the gap. Amber ones are "
                 "redundant: of two features with a rank correlation of 0.9 or more we keep the more informative "
                 "one, which removes seven Stockfish features. Red ones tell almost nothing about blunders, such "
                 "as colour, hour and the kind of event. Speed, rating and clock always stay, because the "
                 "baseline is built on them. 26 context features and 7 Stockfish features remain, 33 in all.")


STOCKFISH_LOGO = "stockfish_logo.png"   # stockfishchess.org/images/logo/icon_512x512.png


def named(shape, label):
    """Name a shape, so that the animations (added in PowerPoint) can find it."""
    shape.name = label
    return shape


def stockfish_logo(slide):
    named(picture(slide, STOCKFISH_LOGO, 8.6, 0.55, h=0.9), "Stockfish logo")


# The two Stockfish slides click through (animations added in PowerPoint, see the speaker notes):
# question first, then position A, position B and the answer; then the reasons one card at a time. No scores here:
# what Stockfish adds to the models comes in the evaluation.
def slide_stockfish_move(prs):
    """A free pawn taken with the rook: it looks harmless, but Black mates in two (make_plots.EXAMPLE_FEN)."""
    slide = new_slide(prs, "Would you play this move?")
    size = 4.2
    for state in ("before", "after", "reply"):
        named(picture(slide, f"stockfish_move_{state}.png", L, 1.75, w=size), f"Board {state}")
    text(slide, L, 1.75 + size + 0.07, size, 0.3, "Example position, White to move", 12, GREY)
    x, w = 6.2, R - 6.2
    named(box(slide, x, 1.75, w, 0.75, [("White takes the pawn on e5 with the rook", 19, NAVY, True)], PALE,
              align="l"), "Move")
    named(box(slide, x, 2.7, w, 1.0, [("A free pawn. Good move or blunder?", 22, WHITE, True)], NAVY, align="l"),
          "Question")
    named(box(slide, x, 3.9, w, 1.65, [], PALE), "Help box")
    named(picture(slide, STOCKFISH_LOGO, x + 0.2, 4.12, h=1.2), "Help logo")
    named(text(slide, x + 1.6, 4.02, w - 1.8, 1.45,
               [("Here Stockfish can help", 22, NAVY, True),
                ("It looks ahead: rook to d1 is check, White can only block, and the rook takes: checkmate.",
                 14, DARK, False),
                ("Taking with the bishop was safe.", 14, RED, True)], anchor="t"), "Help text")
    notes(slide, "White to move, and Black's pawn on e5 is free. "
                 "Click 1: White takes it with the rook. "
                 "Click 2: ask the audience: a free pawn, good move or blunder? Let them answer. "
                 "Click 3: here Stockfish can help. It looks a few half-moves ahead and sees what the rook left "
                 "behind: Black's rook goes to d1 with check, White can only block with the rook, and Black takes it: "
                 "checkmate. Taking with the bishop would have been safe. The same pawn, two ways to take it, and one "
                 "of them loses the game. That is what we wanted the model to know: how dangerous the choice is.")


def slide_stockfish_question(prs):
    slide = new_slide(prs, "Stockfish: how hard is the choice?")
    stockfish_logo(slide)
    panels = [("A", L, "stockfish_quiet.png", "1 of 30 moves loses", NAVY),
              ("B", 5.21, "stockfish_trap.png", "29 of 30 moves lose", RED)]
    for key, x, image, verdict, color in panels:
        named(box(slide, x, 1.75, 3.55, 4.1, [], PALE), f"Panel {key}")
        text(slide, x + 0.2, 1.85, 3.2, 0.4, f"Position {key}", 18, NAVY, True)
        text(slide, x + 0.2, 2.24, 3.2, 0.35, "the file says: equal", 14, GREY)
        named(text(slide, x, 3.05, 3.55, 1.3, "?", 80, LIGHT, True, align="c"), f"Unknown {key}")
        named(picture(slide, image, x + 0.1, 2.62, w=3.35), f"Chart {key}")
        named(text(slide, x, 5.38, 3.55, 0.4, verdict, 17, color, True, align="c"), f"Verdict {key}")
    named(text(slide, L, 5.98, 7.25, 0.35, "Illustration: Stockfish scores every legal move; red ones lose 15 points "
                                         "or more against the best", 12, GREY), "Chart note")
    named(box(slide, 9.0, 1.75, R - 9.0, 1.9,
              [("Both positions are equal. In which one is a blunder more likely?", 20, WHITE, True)],
              NAVY, align="l"), "Question")
    named(box(slide, 9.0, 3.85, R - 9.0, 2.0,
              [("The file: who is better", 17, DARK, False),
               ("Stockfish: how hard the choice is", 17, NAVY, True),
               ("", 8, DARK, False),
               ("In B only one move holds", 14, RED, False)],
              PALE, align="l"), "Answer")
    notes(slide, "Start with a question to the audience: both positions are equal by the evaluation in the file. In "
                 "which one would you expect a blunder? From the evaluation alone nobody can tell. "
                 "Click 1: Stockfish scores every legal move of position A: almost every move keeps the win chance, "
                 "only one loses 15 points or more. "
                 "Click 2: position B is a trap: only the best move holds, 29 of 30 lose, so a blunder is far more "
                 "likely. "
                 "Click 3: the file tells us who is better; Stockfish tells us how hard the choice is, and that is "
                 "what we wanted our model to know.")


def slide_stockfish_why(prs):
    slide = new_slide(prs, "Stockfish: why we used it")
    stockfish_logo(slide)
    text(slide, L, 1.72, W, 0.4, "Stockfish 19: free and open source, the strongest chess engine, and the engine "
                                 "behind Lichess's own analysis", 14, GREY)
    width, gap, top, height = (W - 0.4) / 3, 0.2, 2.25, 3.2
    cards = [
        ("It looks ahead",
         ["A move can look harmless while the opponent has a crushing reply.",
          "Stockfish plays the best replies of both sides ahead, so it sees that reply."]),
        ("Two passes per position",
         ["Best 5 moves, 10 half-moves ahead: how close are the good moves?",
          "Every legal move, 4 half-moves ahead: how many lose?"]),
        ("What the model gets",
         ["• share of moves that blunder", "• gap to the next best moves", "• moves close to the best",
          "• how much the worst moves lose"]),
    ]
    for i, (head, lines) in enumerate(cards):
        x = L + i * (width + gap)
        body = [(f"{i + 1}  {head}", 18, NAVY, True), ("", 6, DARK, False)]
        for line in lines:
            body += [(line, 14, DARK, False), ("", 5, DARK, False)]
        named(box(slide, x, top, width, height, body, PALE, anchor="t", align="l"), f"Card {i + 1}")
    # depth 4 in the first card: four half-moves, the opponent's reply in red
    for k, (who, fill) in enumerate([("me", NAVY), ("you", RED), ("me", NAVY), ("you", NAVY)]):
        named(box(slide, L + 0.2 + k * 0.72, 4.55, 0.62, 0.36, [(who, 12, WHITE, True)], fill), f"Card 1 move {k + 1}")
    named(text(slide, L + 0.2, 4.98, width - 0.4, 0.3, "depth 4 = four half-moves ahead", 12, GREY), "Card 1 depth")
    # the two passes in the second card: one column per move, one row per half-move ahead
    named(picture(slide, "stockfish_depth.png", L + width + gap + 0.25, 4.22, w=width - 0.5), "Card 2 depth")
    named(box(slide, L, 5.65, W, 0.62,
              [("Only the position before the move, as the player sees it: Stockfish never sees the move played",
                17, WHITE, True)], NAVY), "No leak")
    notes(slide, "Why Stockfish: it is free and open source, the strongest chess engine, and Lichess's own analysis "
                 "runs on it. "
                 "Click 1: it looks ahead. It plays the best replies of both sides a few half-moves deep, so a move "
                 "that looks harmless but walks into a crushing reply is scored as bad. "
                 "Click 2: we ran it twice on every position: the best five moves ten half-moves deep, to see how "
                 "close the good moves are, and every legal move four half-moves deep, which is cheap but enough to "
                 "see a hanging queen. In the picture each column is a move and each row a half-move ahead: deep "
                 "and narrow for the best five, wide and shallow for all of them. "
                 "Click 3: from that the model gets how many moves would be a blunder, how far the next best moves "
                 "are behind the best, how many moves stay close to the best, and how much the worst moves lose. "
                 "Click 4: Stockfish only sees the position before the move, as the player does, never the move "
                 "played, so it gives nothing away. The feature overview shows which of these features we kept.")


def slide_engine_pca(prs):
    slide = new_slide(prs, "Preprocessing: Stockfish helped, PCA did not", step=1)
    text(slide, L, 2.0, 5.4, 0.4, "Added: Stockfish 19, how hard is the choice?", 16, NAVY, True)
    picture(slide, "stockfish.png", L, 2.45, w=5.2)
    text(slide, L, 5.5, 5.2, 0.9, ["Illustration. Best 5 moves at depth 10, every legal move at depth 4.",
                                   ("Stockfish adds 0.045 PR-AUC to XGBoost", 14, NAVY, True)], 13, GREY)
    text(slide, 7.0, 2.0, 4.8, 0.4, "Tried: PCA on the kept features", 16, NAVY, True)
    picture(slide, "pca.png", 7.0, 2.45, w=4.82)
    text(slide, 7.0, 5.5, 4.82, 0.9, ["Fewer components lose signal; naive Bayes stays below its tuned version.",
                                      ("So we kept the features", 14, NAVY, True)], 13, GREY)
    notes(slide, "Two things we tried in preprocessing. Stockfish helped: the evaluation in the file says how "
                 "good a position is, but not how hard the choice is. Where one move holds and thirty lose, a "
                 "blunder is likely. So we ran Stockfish on the position before every move, never looking at "
                 "the move played; this adds 0.045 PR-AUC to XGBoost. PCA did not help: with 5 to 20 components "
                 "logistic regression fell from 0.235 to between 0.200 and 0.229, and plain naive Bayes rose "
                 "only to 0.178, still below our tuned naive Bayes at 0.200. So we kept the features themselves, "
                 "which also keeps them readable.")


# What each learner gets per kind of feature (src/03_transformation/encoding.py; the scalers chosen in the final
# balanced run: Naive Bayes quantile, every other scaled learner standard). A cell spanning both tree columns is
# written once, with None in the second column.
TRANSFORM_ROWS = [
    (("31 numbers", "clock, rating, earlier losses, Stockfish"),
     ("Scaled", "mean 0, SD 1; Naive Bayes: quantiles to a bell curve"),
     ("Raw values, no scaling", "a split only asks: above or below a threshold?"),
     None),
    (("2 categories", "speed (4 kinds), opening family A–E"),
     ("One-hot", "one 0/1 column per value"),
     ("Place in a fixed list", "bullet 0, blitz 1, rapid 2, classical 3"),
     ("Categories as they are", "the booster splits on them itself")),
    (("Gaps in numbers", "no earlier move yet, fewer than 5 legal moves"),
     ("Median + flag", "gap filled, plus a 0/1 \"was missing\" column"),
     ("Kept as gaps", "each split learns which side they go"),
     None),
]


def slide_transformation(prs):
    slide = new_slide(prs, "Transformation: what each learner gets")
    gap, label_w, top, head_h, row_h = 0.08, 2.35, 1.8, 0.62, 0.86
    col_w = (W - label_w - 3 * gap) / 3
    xs = [L + label_w + gap + j * (col_w + gap) for j in range(3)]
    heads = [("Logistic regression, SVM,", "neural network, Naive Bayes"),
             ("Decision tree,", "random forest"),
             ("XGBoost,", "gradient boosting")]
    for j, (a, b_) in enumerate(heads):
        animate(slide, box(slide, xs[j], top, col_w, head_h, [(a, 13, WHITE, True), (b_, 13, WHITE, True)],
                           NAVY if j == 0 else BLUE), f"Head {j + 1}", trigger="with")
    animate(slide, text(slide, L, top + 0.05, label_w - 0.1, head_h - 0.1,
                        [("Feature", 13, GREY, True), ("kind", 13, GREY, True)], anchor="m"), "Head 0")
    for i, (label, *cells) in enumerate(TRANSFORM_ROWS):
        y = top + head_h + gap + i * (row_h + gap)
        animate(slide, box(slide, L, y, label_w, row_h, [(label[0], 15, NAVY, True), (label[1], 11, GREY, False)],
                           CARD_MAIN, align="l"), f"Row {i + 1} label", trigger="click")
        for j, cell in enumerate(cells):
            if cell is None:
                continue
            width = col_w * 2 + gap if j == 1 and cells[2] is None else col_w
            fill = LIGHT if j == 0 and i == 0 else CARD
            animate(slide, box(slide, xs[j], y, width, row_h, [(cell[0], 14, NAVY, True), (cell[1], 11, DARK, False)],
                               fill), f"Row {i + 1} cell {j + 1}", trigger="with")
    y = top + head_h + gap + 3 * (row_h + gap)
    animate(slide, text(slide, L, y + 0.02, W, 0.3,
                        "Median, mean and SD are learned inside each learner's pipeline, on the training games only.",
                        12, GREY), "Fitted note", trigger="with")
    y += 0.45
    for k, (head, rest, label) in enumerate([("No binning: ", "trees find their own thresholds", "No binning"),
                                             ("No class resampling: ", "keeps the true blunder risk",
                                              "No resampling")]):
        item = box(slide, L + k * (W / 2 + 0.1), y, W / 2 - 0.1, 0.62, [(head, 15, RED, True)], WHITE, line=RED)
        run = item.text_frame.paragraphs[0].add_run()
        run.text = rest
        run.font.size, run.font.color.rgb, run.font.name = Pt(14), DARK, "Calibri"
        animate(slide, item, label, trigger="click" if k == 0 else "with")
    notes(slide, "Step 3 brings the 33 features into the form each learner needs. Thirty-one are numbers: the "
                 "clock, the rating, earlier losses, the Stockfish features. Logistic regression, the SVM and the "
                 "network compare features through their weights, so we scale them to mean zero and standard "
                 "deviation one. Naive Bayes assumes bell curves, so its tuning picked a quantile transform that "
                 "turns each feature into one. Trees need no scaling: a split only asks whether a value is above "
                 "or below a threshold. The two categories, speed and opening family, become one 0/1 column per "
                 "value for the numeric learners, a fixed position in a list for tree and forest, and the "
                 "boosters take them directly. Gaps, like 'no earlier move yet', are filled with the median and "
                 "flagged, so the model still sees them; trees keep them and learn where to send them. All of "
                 "this is learned on the training games only. We do not bin, because trees find their own "
                 "thresholds, and we do not resample the classes, because that would shift every probability, "
                 "and we want a true risk.")


def slide_mining(prs):
    slide = new_slide(prs, "Data Mining: 8 learners, tuned, twice", step=3)
    box(slide, L, 2.05, 2.4, 1.95,
        [("Baseline", 17, RED, True), ("month's blunder rate per bucket: speed × rating × time left", 13, DARK, False),
         ("PR-AUC 0.083", 14, RED, True)], PALE_RED)
    box(slide, L, 4.15, 2.4, 1.0,
        [("+ 5 simple rules", 15, DARK, True), ("best: \"opponent erred\" 0.107", 13, DARK, False)], PALE)
    learners = [("Naive Bayes", 25, ""), ("Logistic regression", 10, ""), ("Linear SVM", 20, ""),
                ("Decision tree", 20, "symbolic"), ("Random forest", 16, ""), ("Gradient boosting", 25, ""),
                ("XGBoost", 30, ""), ("Neural network", 20, "non-symbolic")]
    for i, (name, trials, tag) in enumerate(learners):
        x = 4.2 + (i % 4) * 1.92
        y = 2.05 + (i // 4) * 1.2
        lines = [(name, 15, NAVY, True), (f"{trials} trials", 12, GREY, False)]
        if tag:
            lines.append((tag, 12, RED, True))
        box(slide, x, y, 1.8, 1.08, lines, PALE)
    box(slide, 4.2, 4.6, 3.7, 0.6, [("context: 26 features", 15, NAVY, True)], LIGHT)
    box(slide, 8.08, 4.6, 3.74, 0.6, [("engine: + 7 Stockfish = 33", 15, WHITE, True)], NAVY)
    text(slide, 4.2, 5.35, 7.6, 1.0,
         ["Tuning: Optuna, 10–30 trials each, best validation log loss",
          "Stack: XGBoost + gradient boosting + forest + network"], 14, DARK)
    notes(slide, "Every model has to beat our baseline: the month's blunder rate in the move's bucket of "
                 "speed, rating and time left. Five simple rules show what single variables are worth; the "
                 "best one only looks at whether the opponent just erred. We trained eight learners, from naive "
                 "Bayes to XGBoost, including a decision tree as the symbolic method and a neural network as "
                 "the non-symbolic one. Each is trained twice: on the 26 context features, and with the 7 "
                 "Stockfish features added, to show what the engine adds. Optuna tunes each learner on the "
                 "validation games, and a stack combines the four best.")


def slide_mining_curves(prs):
    slide = new_slide(prs, "Data Mining: more data, or richer inputs?", step=3)
    text(slide, L, 2.0, 5.4, 0.4, "Learning curves: more data helps only the trees", 16, NAVY, True)
    picture(slide, "learning_curves.png", L, 2.4, w=5.3)
    text(slide, 7.2, 2.0, 4.6, 0.4, "So we gave the simple models richer inputs", 16, NAVY, True)
    picture(slide, "variants.png", 7.2, 2.4, h=3.4)
    text(slide, L, 5.95, W, 0.4, "A variant was kept only if it was clearly better on the validation games "
                                 "(bootstrap over whole games).", 13, GREY)
    notes(slide, "Learning curves told us where to push. Logistic regression, the SVM and naive Bayes are flat "
                 "from a quarter of a million to five million moves: more data does not help them. The trees "
                 "keep rising. So instead of more data we gave the simple models richer inputs: splines and "
                 "products of the strongest features lift logistic regression from 0.235 to 0.269, and random "
                 "features that imitate an RBF kernel lift the linear SVM from 0.232 to 0.249, since a real kernel "
                 "SVM is far too slow for millions of rows. A wider search helped the forest, and a learning rate "
                 "that drops when the network gets stuck helped it more than averaging five seeds.")


def slide_mining_tuning(prs):
    slide = new_slide(prs, "Data Mining: smart tuning and a stack", step=3)
    text(slide, L, 2.0, 5.2, 0.4, "Optuna: Bayesian search, 30 trials for XGBoost", 16, NAVY, True)
    picture(slide, "tuning.png", L, 2.4, w=4.9)
    text(slide, L, 5.6, 4.9, 0.8, "Each trial is placed where earlier ones scored well. "
                                  "100 trials found nothing better than these 30.", 13, GREY)
    text(slide, 7.0, 2.0, 4.8, 0.4, "Stack: 4 models weighed by a logistic regression", 16, NAVY, True)
    picture(slide, "stack.png", 7.0, 2.45, w=4.5)
    box(slide, 7.0, 4.75, 2.25, 1.2, [("0.3125", 26, NAVY, True), ("stack", 13, DARK, False)], PALE)
    box(slide, 9.55, 4.75, 2.27, 1.2, [("0.3124", 26, GREY, True), ("XGBoost alone", 13, DARK, False)], PALE)
    text(slide, 7.0, 6.05, 4.82, 0.4, "XGBoost carries almost all the weight.", 13, GREY)
    notes(slide, "Every learner is tuned by Bayesian optimisation with Optuna: unlike a grid, it places each "
                 "new trial where earlier trials scored well, and it minimises the validation log loss. For "
                 "XGBoost the best setting came within 30 trials; 100 trials found nothing better. Finally we "
                 "stacked the four best models with a logistic regression on the validation games. It gives "
                 "XGBoost almost all of the weight, so the stack only ties with XGBoost alone: 0.3125 against "
                 "0.3124.")


def slide_scores(prs):
    slide = new_slide(prs, "Evaluation: boosted trees rank best", step=4)
    picture(slide, "learners.png", L - 0.15, 1.95, h=4.45)
    box(slide, 9.0, 2.05, 2.82, 1.45,
        [("3.8 ×", 36, NAVY, True), ("the baseline's PR-AUC (0.312 vs. 0.083)", 13, DARK, False)], PALE)
    box(slide, 9.0, 3.65, 2.82, 1.6,
        [("52 %", 36, RED, True), ("of the 1 % riskiest moves are blunders (9.5 × the average)", 13, DARK, False)],
        PALE)
    box(slide, 9.0, 5.4, 2.82, 0.95,
        [("+0.045", 20, NAVY, True), ("PR-AUC from Stockfish", 13, DARK, False)], PALE)
    notes(slide, "All models are scored once on the same 70,000 test games. Every learner beats the baseline "
                 "and the best simple rule. Boosted trees with Stockfish features are best: XGBoost reaches a "
                 "PR-AUC of 0.312 against 0.083 for the baseline, nearly four times as much. The stack ties "
                 "with it. The light bars are the same learners without Stockfish: the engine adds 0.045. In "
                 "practice: of the one percent of moves the model finds most dangerous, 52 percent are blunders.")


def slide_signal(prs):
    slide = new_slide(prs, "Evaluation: what carries the signal?", step=4)
    picture(slide, "ablation.png", L - 0.1, 2.05, h=3.85)
    text(slide, L, 6.0, 5.0, 0.4, "XGBoost refitted without each group", 13, GREY)
    root_x, root_w = 7.2, 4.62
    box(slide, root_x, 2.05, root_w, 0.7, [("Did the opponent's last move lose > 19 points?", 15, WHITE, True)], NAVY)
    box(slide, 7.0, 3.2, 2.2, 0.85, [("no · 94.5 % of moves", 13, DARK, True), ("4.2 % blunders", 13, DARK, False)],
        PALE)
    box(slide, 9.62, 3.2, 2.2, 0.85, [("yes · 5.5 % of moves", 13, DARK, True), ("27 % blunders", 13, RED, True)],
        PALE_RED)
    box(slide, 7.0, 4.45, 2.2, 1.45, [("calm: few losing moves, no own error", 13, DARK, False),
                                      ("0.32 %", 28, NAVY, True)], LIGHT)
    box(slide, 9.62, 4.45, 2.2, 1.45, [("steep drop after the best move, opponent erred before", 13, DARK, False),
                                       ("35.6 %", 28, RED, True)], PALE_RED)
    line(slide, 9.0, 2.75, 8.1, 3.2)
    line(slide, 10.6, 2.75, 10.72, 3.2)
    line(slide, 8.1, 4.05, 8.1, 4.45, dashed=True)
    line(slide, 10.72, 4.05, 10.72, 4.45, dashed=True)
    text(slide, 7.0, 6.0, 4.82, 0.4, "Readable depth-4 tree: no clock, no rating", 13, GREY)
    notes(slide, "Which information carries the signal? Leaving out the Stockfish features costs most, then the "
                 "history of both players. Clock, rating and game type add little once we know how many moves "
                 "lose and who erred recently. A readable tree of depth 4 agrees: its first question is whether "
                 "the opponent's last move lost more than 19 points of win chance. On the risky side, with a "
                 "steep drop after the best move, 35.6 percent of moves are blunders; in calm play only 0.32 "
                 "percent. Time pressure matters less than we expected.")


def slide_subgroups(prs):
    slide = new_slide(prs, "Evaluation: better in every subgroup", step=4)
    picture(slide, "subgroups.png", L - 0.1, 2.0, w=W + 0.1)
    text(slide, L, 5.95, W, 0.45, "In all 26 subgroups the log loss is 16–56 % lower than the baseline's",
         16, NAVY, True)
    notes(slide, "Our third goal was robustness. We split the test moves into 26 subgroups by speed, rating, "
                 "move number, time left and win chance. Our best model, in blue, is far above the baseline, "
                 "in red, in every one of them, and lowers the log loss by 16 to 56 percent. Relative to the "
                 "blunder rate, no speed is clearly easier to predict.")


def slide_balanced_vs_stratified(prs):
    slide = new_slide(prs, "Evaluation: balanced vs. stratified training", step=4)
    picture(slide, "balanced_vs_stratified.png", L, 1.95, h=4.4)
    tiles = [("18 of 32", "models gained in PR-AUC", NAVY),
             ("11 of 32", "gained in log loss", NAVY),
             ("≤ 0.005", "largest change with the same settings", GREY)]
    for i, (number, caption, color) in enumerate(tiles):
        box(slide, 7.25, 2.0 + i * 1.08, 4.57, 0.95, [(number, 24, color, True), (caption, 13, DARK, False)], PALE)
    box(slide, 7.25, 5.3, 4.57, 1.05,
        [("We report the balanced run: as good or slightly better, and closest to the month", 14, WHITE, True)],
        NAVY)
    notes(slide, "Goal four: does balancing the training games help? Every model was trained twice, on the "
                 "stratified and on the balanced games, and scored on the same balanced test games. Each dot is "
                 "one model; on the dashed line both versions score the same, and all 32 sit on it. 18 of 32 "
                 "gained a little in PR-AUC, 11 in log loss, by at most 0.005 with the same settings. Only the "
                 "network's new search, repeated on the balanced games, moved more, by 0.013. So balancing did "
                 "not hurt and helped a little; we report the balanced run.")


def slide_results(prs):
    slide = new_slide(prs, "Results: blunders are partly foreseeable")
    goals = [("1", "Prediction", "XGBoost 0.312 vs. baseline 0.083 PR-AUC", NAVY),
             ("2", "Explanation", "position and the last moves of both players; clock adds little", NAVY),
             ("3", "Robustness", "better than the baseline in all 26 subgroups", NAVY),
             ("4", "Sample design", "balanced training games: almost no difference", GREY)]
    for i, (number, name, result, color) in enumerate(goals):
        y = 2.05 + i * 0.92
        circle = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(L), Inches(y + 0.05), Inches(0.62), Inches(0.62))
        style(circle, color)
        write(circle.text_frame, [("✓" if i < 3 else "≈", 20, WHITE, True)], align="c", margin=0)
        text(slide, L + 0.85, y, 5.0, 0.4, f"Goal {number}: {name}", 17, NAVY, True)
        text(slide, L + 0.85, y + 0.38, 5.4, 0.45, result, 14, DARK)
    text(slide, 7.2, 2.0, 4.6, 0.35, "Goal 4: balanced vs. stratified training", 14, NAVY, True)
    picture(slide, "goal4.png", 7.2, 2.35, w=4.62)
    box(slide, L, 5.85, W, 0.55,
        [("Use: ranks risky moments well (top 5 %: 6.7 × the blunder rate), but no reliable alarm: "
          "two of three flags are fine", 14, NAVY, True)], PALE)
    notes(slide, "So, can a model see a blunder coming? In part, yes. Goal one: every learner beats the "
                 "baseline, and XGBoost with Stockfish reaches nearly four times its PR-AUC. Goal two: the "
                 "signal lies in the position and the last moves of both players, much less in the clock. "
                 "Goal three: the lead holds in all 26 subgroups. Goal four: balancing the training games made "
                 "almost no difference, the dots lie on top of each other. The model ranks dangerous moments "
                 "well enough for a training tool or a broadcast, but it is no reliable warning: at the best F1 "
                 "it catches 45 percent of blunders, and two of three flagged moves are fine.")


def slide_thanks(prs):
    slide = new_slide(prs, "Thank you! Questions?", LAYOUT_PLAIN_TITLE)
    for ph in slide.placeholders:
        if ph.placeholder_format.idx == 1:
            ph.text = "Team 5 · IE500 Data Mining · University of Mannheim"
    notes(slide, "Thank you. We are happy to take questions. Backup slides: how close each draw is to the month, "
                 "how we found weak and redundant features, search ranges, all scores, curves and calibration, "
                 "errors, state of the art and limitations.")


def shade(shape, row, fill, color=None, columns=None):
    """Recolour the cells of one table row (all columns, or only the given ones)."""
    grid = shape.table
    for j in columns if columns is not None else range(len(grid.columns)):
        cell = grid.cell(row, j)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
        if color is not None:
            for para in cell.text_frame.paragraphs:
                for run in para.runs:
                    run.font.color.rgb = color


def method_panel(slide, lines, top=1.8, width=4.35, height=3.7):
    """The left panel of a backup slide: how a rule measures, step by step."""
    box(slide, L, top, width, height, lines, PALE, anchor="t", align="l")


# The numbers below come from data/02_preprocessing/stratified/inspection/columns.csv and pairs.csv:
# 4,625,731 moves of 70,000 training games of the stratified run
# The distance of each draw's training part to the month (data/01_selection/comparison/: comparison.json and
# buckets.csv): chi2 = sum over the buckets with blunders of z^2, z = (blunders - p * moves) / sqrt(p (1 - p) moves).
# The floor puts every balanced bucket at its nearest whole number of blunders, with its moves as drawn.
CHI = {"stratified": 1034.4, "balanced": 31.6, "floor": 15.5, "buckets": 736, "at_floor": 670, "off_more": 66,
       "off_max": 1.3, "draws": "918–1,044"}
# A small balanced bucket: classical, mover under 750, 28:00-28:30 left; 17 moves at the month's 14.6 %
EXAMPLE_BUCKET = {"label": "classical · under 750 · 28:00–28:30 left", "moves": 17, "rate": 14.6, "expected": 2.48,
                  "drawn": 2}


def slide_backup_chi(prs):
    slide = new_slide(prs, "Backup: how close each draw is to the month")
    # left: the distance of the two runs' training games
    x, w = L, W / 2 - 0.25
    text(slide, x, 1.75, w, 0.3, "Distance to the month (χ², lower is closer)", 14, NAVY, True)
    text(slide, x, 2.07, w, 0.3, "each bucket's miss in standard errors, squared and added up", 12, SLATE)
    longest = 2.9
    for i, (name, value, shown, fill) in enumerate([("Stratified", CHI["stratified"], "1,034", BAR_GREY),
                                                     ("Balanced", CHI["balanced"], "31.6", NAVY)]):
        row = 2.55 + i * 0.62
        text(slide, x, row + 0.08, 1.05, 0.35, name, 14, SLATE)
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 1.2), Inches(row),
                                     Inches(max(longest * value / CHI["stratified"], 0.06)), Inches(0.45))
        style(bar, fill)
        text(slide, x + 1.3 + longest * value / CHI["stratified"], row + 0.08, 1.0, 0.35, shown, 14, DARK, True)
    text(slide, x, 3.8, w, 0.3, f"1,034 is chance: 20 fresh stratified draws give {CHI['draws']}", 12, GREY)
    # bottom left: the balanced 31.6, zoomed in
    text(slide, x, 4.4, w, 0.3, "Balanced, zoomed in: where 31.6 comes from", 14, NAVY, True)
    floor_w = w * CHI["floor"] / CHI["balanced"]
    box(slide, x, 4.8, floor_w, 0.55, [(f"{CHI['floor']}", 16, RED, True)], PALE_RED, shape=MSO_SHAPE.RECTANGLE)
    box(slide, x + floor_w, 4.8, w - floor_w, 0.55, [(f"{CHI['balanced'] - CHI['floor']:.1f}", 16, NAVY, True)],
        LIGHT, shape=MSO_SHAPE.RECTANGLE)
    text(slide, x, 5.45, floor_w - 0.1, 0.85,
         "whole blunders: left even if every bucket hit its nearest whole number", 11, RED)
    text(slide, x + floor_w + 0.1, 5.45, w - floor_w - 0.1, 0.85,
         f"{CHI['off_more']} buckets off by 0.5–{CHI['off_max']} blunders: whole games and kept move shares "
         "limit the swaps", 11, SLATE)
    # right: one bucket on a number line
    x = L + W / 2 + 0.25
    w = R - x
    b_ = EXAMPLE_BUCKET
    text(slide, x, 1.75, w, 0.3, "Why balanced cannot reach 0", 14, NAVY, True)
    text(slide, x, 2.07, w, 0.55, [f"One bucket: {b_['label']}",
                                   f"{b_['moves']} moves × {b_['rate']} % (the month) = {b_['expected']} blunders expected"],
         12, SLATE)
    y, left, unit = 3.45, x + 0.3, (w - 0.6) / 4

    def at(v):
        return left + v * unit

    line(slide, at(0), y, at(4), y, GREY, 2)
    line(slide, at(2), y, at(b_["expected"]), y, RED, 5)
    line(slide, at(b_["expected"]), y, at(3), y, BAR_GREY, 5)
    for v in range(5):
        line(slide, at(v), y - 0.07, at(v), y + 0.07, GREY, 1.5)
        text(slide, at(v) - 0.15, y + 0.12, 0.3, 0.25, str(v), 12, SLATE, v in (2, 3), align="c")
    for v in (2, 3):
        dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(at(v) - 0.11), Inches(y - 0.11), Inches(0.22),
                                     Inches(0.22))
        style(dot, NAVY if v == b_["drawn"] else BLUE)
    mark = slide.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE, Inches(at(b_["expected"]) - 0.11), Inches(y - 0.38),
                                  Inches(0.22), Inches(0.2))
    mark.rotation = 180.0
    style(mark, RED)
    text(slide, at(b_["expected"]) - 0.9, y - 0.72, 1.8, 0.3, f"expected {b_['expected']}", 12, RED, True, align="c")
    gap_low, gap_high = b_["expected"] - 2, 3 - b_["expected"]
    text(slide, at(2 + gap_low / 2) - 0.3, y + 0.4, 0.6, 0.25, f"{gap_low:.2f}", 12, RED, True, align="c")
    text(slide, at(3 - gap_high / 2) - 0.3, y + 0.4, 0.6, 0.25, f"{gap_high:.2f}", 12, SLATE, True, align="c")
    text(slide, x, y + 0.8, w, 0.3, f"A draw holds whole blunders: {b_['drawn']} is as close as it gets.", 13, DARK)
    # bottom right: how many buckets are already that close
    box(slide, x, 4.8, w, 1.5, [(f"{CHI['at_floor']} of {CHI['buckets']}", 30, NAVY, True),
                                ("buckets miss the month by less than half a blunder: as close as whole blunders allow", 13,
                                 DARK, False)], CARD_MAIN)
    notes(slide, "Chi-squared adds up, over all buckets, how far each bucket's blunders are from what the month's "
                 "rate expects, in standard errors, squared. The stratified training games are at 1,034, which is "
                 "chance: twenty fresh stratified draws give 918 to 1,044. Balancing brings it to 31.6. Why not "
                 "zero? Blunders come whole. This classical bucket has 17 moves; at the month's 14.6 percent it "
                 "should have 2.48 blunders. A draw can only have 2 or 3, so it always misses by about half a "
                 "blunder. 670 of the 736 buckets are already off by less than half a blunder, as close as possible. "
                 "If every bucket hit its nearest whole number, chi-squared would still be 15.5. The other 16.1 come "
                 "from 66 buckets that are off by 0.5 to 1.3 blunders: a swap moves whole games, whose moves fall "
                 "into many buckets at once, and it must also keep each bucket's share of the moves.")


def slide_backup_weak(prs):
    slide = new_slide(prs, "Backup: how we found weak features")
    gap = ("", 8, DARK, False)
    method_panel(slide, [
        ("How much does a feature tell about blunders?", 15, NAVY, True), gap,
        ("1  All 4.6 M moves of 70,000 training games", 13, DARK, False), gap,
        ("2  Count the moves by feature value and blunder yes/no (numbers in 20 bins of equal size)",
         13, DARK, False), gap,
        ("3  Mutual information: how far these counts are from the counts if feature and blunder "
         "were unrelated", 13, DARK, False),
        ("Σ p(x,y) · log₂ [ p(x,y) / p(x) p(y) ]", 13, NAVY, False), gap,
        ("4  Below 1 % of the best feature: cut", 13, DARK, False), gap,
        ("In millibits: a perfect predictor would reach 309", 12, GREY, False)])
    rows = [["Feature", "Millibits", "Why so little"],
            ["opp. recent loss", "31.35", "the best without Stockfish"],
            ["*cut-off: 1 % of best", "*0.31", "*below it, a feature is cut"],
            ["in check", "0.10", "93 % of moves are not in check"],
            ["rating gap", "0.05", "same gap at 1500 and at 2300"],
            ["hour", "0.007", "UTC, not the player's own time"],
            ["colour", "0.006", "White and Black blunder alike"],
            ["kind of event", "0.003", "lobby, arena, swiss: 5.4–5.5 %"],
            ["speed (always kept)", "0.14", "kept: the buckets rest on it"]]
    grid = table(slide, 6.05, 1.8, R - 6.05, rows, [2.1, 0.85, R - 6.05 - 2.95], size=12,
                 row_height=3.7 / len(rows))
    shade(grid, 0, NAVY)
    for i in range(1, len(rows)):
        shade(grid, i, WHITE)
    shade(grid, 2, LIGHT)
    for i in range(3, 8):
        shade(grid, i, PALE_RED)
    text(slide, L, 5.72, W, 0.35, "Not a close call: any cut-off between 0.33 % and 11.9 % of the best "
                                 "cuts exactly these five", 14, NAVY, True)
    text(slide, L, 6.12, W, 0.35, "Grey ones are not measured: they follow from kept features, e.g. "
                                 "opponent's rating = mover's rating − rating gap", 12, GREY)
    notes(slide, "How we found the red ones. For every feature we measured its mutual information with the "
                 "blunder label, on all 4.6 million moves of 70,000 training games: we count the moves by feature "
                 "value and blunder yes or no, and compare these counts with the counts we would expect if the "
                 "feature had nothing to do with blunders. The best feature without Stockfish, the opponent's "
                 "recent loss, gives 31 millibits, so the cut-off is 0.31. These five lie far below it: only 7 "
                 "percent of moves are in check, and lobby, arena and swiss games blunder at almost the same rate. "
                 "Speed is below as well, but it always stays because the buckets rest on it. It is not a close "
                 "call: any cut-off between 0.33 and 11.9 percent of the best cuts exactly these five, because the "
                 "weakest feature that may go and stays, legal moves, has 3.75. The grey ones were never measured: "
                 "they follow from kept features by arithmetic.")


def slide_backup_redundant(prs):
    slide = new_slide(prs, "Backup: how we found redundant features")
    gap = ("", 8, DARK, False)
    method_panel(slide, [
        ("Do two features repeat each other?", 15, NAVY, True), gap,
        ("1  Spearman ρ for every pair of number features, on the same 4.6 M moves: "
         "do both sort the moves in the same order?", 13, DARK, False), gap,
        ("2  |ρ| ≥ 0.9: one of the two is enough", 13, DARK, False), gap,
        ("3  From the strongest pair down, cut the one with less mutual information", 13, DARK, False), gap,
        ("4  The Stockfish round may cut only Stockfish features", 13, DARK, False), gap,
        ("E.g. when a position's 4th-worst move loses a lot, so does its 5th-worst: ρ = 0.97",
         12, GREY, False)])
    rows = [["Cut", "ρ", "Repeats", "Millibits"],
            ["win chance, best", "0.99", "win chance", "15.5 vs 18.2"],
            ["4th worst", "0.97", "5th worst", "13.8 vs 14.3"],
            ["3rd worst", "0.97", "2nd worst", "14.2 vs 14.9"],
            ["gap to 4th best", "0.96", "gap to 5th best", "33.4 vs 33.9"],
            ["share: mistake", "0.95", "share: blunder", "34.8 vs 35.6"],
            ["2nd worst", "0.95", "worst move", "14.9 vs 16.3"],
            ["gap to 3rd best", "0.90", "gap to 5th best", "31.7 vs 33.9"]]
    grid = table(slide, 6.05, 1.8, R - 6.05, rows, [1.75, 0.65, 1.75, R - 6.05 - 4.15], size=12,
                 row_height=3.7 / len(rows))
    shade(grid, 0, NAVY)
    for i in range(1, len(rows)):
        shade(grid, i, WHITE)
        shade(grid, i, AMBER, BROWN, columns=[0])
    text(slide, L, 5.72, W, 0.35, "Without Stockfish none was cut: every pair with |ρ| ≥ 0.9 was already grey "
                                 "or kept on purpose", 14, NAVY, True)
    text(slide, L, 6.12, W, 0.35, "e.g. own vs total material 0.99 (grey); move number vs total material −0.92 "
                                 "(both kept: time in the game vs how simple the position is)", 12, GREY)
    notes(slide, "How we found the amber ones. For every pair of number features we computed Spearman's rank "
                 "correlation on the same moves. Two features with 0.9 or more sort the moves almost the same way, "
                 "so one of them is enough. Going from the strongest pair down, we cut the one that tells less "
                 "about blunders, by the mutual information of the previous slide. All seven are Stockfish "
                 "features, because the Stockfish round may cut only Stockfish features: the best move's win "
                 "chance repeats the win chance from the file, the 3rd and 4th worst moves repeat their "
                 "neighbours, and so on. The 2nd worst move first beat the 3rd worst and then lost to the worst "
                 "move. Without Stockfish no pair was left: own and opponent's material were already grey, and "
                 "move number and total material are both kept on purpose.")


def slide_backup_ranges(prs):
    slide = new_slide(prs, "Backup: learners and search ranges")
    rows = [["Learner (trials)", "Hyperparameters and ranges"],
            ["Naive Bayes (25)", "quantile or standard scaling; variance smoothing 10⁻⁴–10 (log)"],
            ["Logistic regression (10)", "C: 10⁻³–10² (log)"],
            ["Linear SVM (20)", "L2 penalty α: 10⁻⁸–10⁻¹ (log); up to 50 epochs; RBF variant: γ 10⁻⁴–10, "
                                "256–2,048 features (both log)"],
            ["Decision tree (20)", "depth 2–24; moves per leaf 100–10,000 (log)"],
            ["Random forest (16)", "moves per leaf 5–2,000 (log); features per split √p, 0.3p, 0.5p"],
            ["Gradient boosting (25)", "learning rate 0.02–0.3, leaves 15–255, leaf size 20–5,000, "
                                       "L2 10⁻³–30 (all log)"],
            ["XGBoost (30)", "learning rate 0.02–0.3, child weight 1–1,000, L2 10⁻³–30 (log); depth 3–10; "
                             "rows 0.5–1, columns 0.4–1"],
            ["Neural network (20)", "layers (32), (64, 32), (128, 64), (256, 128); L2 10⁻⁶–10⁻¹, "
                                    "learning rate 3·10⁻⁴–10⁻² (log); batch 256, 1,024 or 4,096; up to 100 epochs"]]
    table(slide, L, 1.75, W, rows, [2.6, W - 2.6], size=12, row_height=0.43)
    text(slide, L, 6.15, W, 0.4, "Optuna (tree-structured Parzen estimator), minimising validation log loss. "
                                "A trial fits on about 1 M moves; the best settings are refitted on 16.7 M.", 12, GREY)
    notes(slide, "The search ranges of the first tuning round. Wider searches gave the variants: splines and "
                 "products for logistic regression, RBF features for the SVM, a dropping learning rate for "
                 "the network. A variant was kept only if it was clearly better on the validation games.")


def slide_backup_scores(prs):
    slide = new_slide(prs, "Backup: all test scores (balanced run)")
    rows = [["Method", "PR-AUC\ncontext", "PR-AUC\nengine", "PR-AUC\nstratified", "Log loss\ncontext",
             "Log loss\nengine", "ROC-AUC", "F1", "Lift\ntop 5 %"],
            ["Baseline: bucket rate", "0.083", "0.083", "0.083", "0.2063", "0.2063", "0.637", "0.140", "1.84"],
            ["Best simple rule", "0.107", "0.107", "", "0.1983", "0.1983", "0.643", "0.255", "3.49"],
            ["Naive Bayes", "0.151", "0.200", "0.200", "0.1938", "0.1830", "0.803", "0.278", "4.77"],
            ["Logistic regression", "0.197", "0.235", "0.235", "0.1836", "0.1724", "0.830", "0.312", "5.52"],
            ["Linear SVM", "0.196", "0.232", "0.232", "0.1849", "0.1729", "0.828", "0.308", "5.46"],
            ["Decision tree", "0.238", "0.268", "0.268", "0.1711", "0.1638", "0.856", "0.338", "5.99"],
            ["Random forest", "0.252", "0.288", "0.288", "0.1687", "0.1606", "0.865", "0.354", "6.33"],
            ["Gradient boosting", "0.264", "0.307", "0.307", "0.1660", "0.1570", "0.873", "0.367", "6.60"],
            ["*XGBoost", "*0.267", "*0.312", "*0.312", "*0.1655", "*0.1561", "*0.875", "*0.370", "*6.67"],
            ["Neural network", "0.240", "0.284", "0.279", "0.1707", "0.1609", "0.864", "0.352", "6.30"]]
    table(slide, L, 1.75, W, rows, [2.47] + [0.98] * 8, size=12, row_height=0.37)
    text(slide, L, 6.2, W, 0.4, "Stack: PR-AUC 0.3125, ECE 0.0006. XGBoost 95 % interval [0.310, 0.315]. "
                                 "Stratified: trained on the stratified run's games.", 12, GREY)
    notes(slide, "All test scores. ROC-AUC, F1 and lift are for the engine feature set. The stratified column "
                 "is the same learner trained on stratified instead of balanced games: the same within 0.005.")


def slide_backup_curves(prs):
    slide = new_slide(prs, "Backup: curves and calibration")
    picture(slide, "roc_pr.png", L - 0.2, 1.8, w=6.3, folder=EVAL_FIG)
    text(slide, 8.2, 1.95, 3.6, 0.35, "Calibration (log scale)", 14, NAVY, True, align="c")
    picture(slide, "calibration_left.png", 8.2, 2.35, w=3.4)
    text(slide, L, 5.85, W, 0.6,
         ["Expected calibration error: XGBoost 0.0009 · stack 0.0006 · logistic regression 0.0019 · "
          "naive Bayes 0.0137",
          "ROC curves look alike; precision–recall separates the models"], 13, GREY)
    notes(slide, "Left: ROC and precision-recall curves on the test games. ROC curves all look good because "
                 "blunders are rare; the precision-recall curves show the real gap to the baseline. Right: "
                 "the boosted models are well calibrated, a predicted 10 percent means about 10 percent.")


def slide_backup_errors(prs):
    slide = new_slide(prs, "Backup: where the model fails")
    cells = [("caught", "114,534", NAVY, WHITE), ("missed", "140,291", RED, WHITE),
             ("false alarms", "249,040", GREY, WHITE), ("quiet", "4,121,792", LIGHT, NAVY)]
    for i, (name, number, fill, color) in enumerate(cells):
        box(slide, L + i * 2.62, 1.8, 2.45, 0.95, [(number, 22, color, True), (name, 13, color, False)], fill)
    text(slide, L, 2.85, W, 0.35, "Stack at the best F1: 7.9 % of moves flagged, 44.9 % of blunders caught, "
                                  "31.5 % precision", 13, GREY)
    picture(slide, "errors.png", L, 3.3, w=W)
    notes(slide, "At the cut-off with the best F1 the stack flags 7.9 percent of the moves. Missed blunders come "
                 "out of calm play: a sound opponent, more time left, stronger players, level positions. False "
                 "alarms look like caught blunders, but the mover finds the right reply. Recall is lowest, "
                 "about 35 percent, in openings, when the mover is behind, and from a rating of 2,000.")


def slide_backup_related(prs):
    slide = new_slide(prs, "Backup: state of the art and limitations")
    gap = ("", 10, DARK, False)
    box(slide, L, 1.85, 4.95, 4.2,
        [("State of the art", 20, NAVY, True), gap,
         ("Anderson et al. (2016): endgames with ≤ 6 pieces, test set half blunders. Decision tree: 75 % "
          "accuracy; skill alone 55 %, time alone 53 %", 16, DARK, False), gap,
         ("Regan & Haworth (2011): move probabilities from engine values, to rate players", 16, DARK, False), gap,
         ("We add: all positions, the recent course of the game. No public benchmark exists.", 16, NAVY, True)],
        PALE, anchor="t", align="l")
    box(slide, 6.87, 1.85, 4.95, 4.2,
        [("Limitations", 20, RED, True), gap,
         ("• Only analysed games (~10 %) carry labels", 16, DARK, False), gap,
         ("• Labels from Lichess's deeper analysis; our engine search is shallower", 16, DARK, False), gap,
         ("• The rate moves between months: 5.51 % vs. 4.99 % (August)", 16, DARK, False), gap,
         ("• Same players in training and test games", 16, DARK, False)],
        PALE_RED, anchor="t", align="l")
    notes(slide, "The closest work, Anderson and colleagues 2016, predicts blunders only in simple endgames, "
                 "on a test set that is half blunders, so accuracy there cannot be compared with our PR-AUC. "
                 "They also found the difficulty of the position outweighs skill and time. Limitations: only "
                 "analysed games have labels, the rate shifts between months, so a model needs recalibrating, "
                 "and the same players appear in training and test.")


def main():
    prs = open_template()
    slide_title(prs)
    slide_problem(prs)
    slide_data(prs)
    slide_roadmap(prs)
    slide_selection(prs)
    slide_designs(prs)
    slide_known_before(prs)
    slide_stockfish_move(prs)
    slide_stockfish_question(prs)
    slide_stockfish_why(prs)
    slide_features(prs)
    slide_engine_pca(prs)
    slide_transformation(prs)
    slide_mining(prs)
    slide_mining_curves(prs)
    slide_mining_tuning(prs)
    slide_scores(prs)
    slide_signal(prs)
    slide_subgroups(prs)
    slide_balanced_vs_stratified(prs)
    slide_results(prs)
    slide_thanks(prs)
    slide_backup_chi(prs)
    slide_backup_weak(prs)
    slide_backup_redundant(prs)
    slide_backup_ranges(prs)
    slide_backup_scores(prs)
    slide_backup_curves(prs)
    slide_backup_errors(prs)
    slide_backup_related(prs)
    prs.save(OUT)
    print("wrote", OUT, len(prs.slides), "slides")


if __name__ == "__main__":
    main()
