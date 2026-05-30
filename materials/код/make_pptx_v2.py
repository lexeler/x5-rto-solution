"""Minimal keynote-style PPTX. Apple/Stripe launch aesthetic.
ONE idea per slide. Speaker tells, slide shows.
"""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

prs = Presentation()
prs.slide_width = Inches(13.33)
prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]

# Palette
CREAM = RGBColor(0xF4, 0xEF, 0xE5)
INK = RGBColor(0x1A, 0x16, 0x14)
INK2 = RGBColor(0x6C, 0x62, 0x5A)
INK3 = RGBColor(0xA8, 0x9E, 0x92)
RED = RGBColor(0xC4, 0x2B, 0x1C)
FOREST = RGBColor(0x2D, 0x5A, 0x3F)
SLATE = RGBColor(0x2C, 0x3E, 0x50)
GOLD = RGBColor(0xB6, 0x8B, 0x2E)

DISPLAY = "Cambria"
BODY = "Calibri"
MONO = "Consolas"

def fill_bg(slide, color=CREAM):
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = color

def rect(slide, x, y, w, h, color):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = color
    s.line.fill.background()
    return s

def line(slide, x1, y1, x2, y2, color=INK, width_pt=0.5):
    ln = slide.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    ln.line.color.rgb = color
    ln.line.width = Pt(width_pt)
    return ln

def text(slide, x, y, w, h, content, *, size=18, bold=False, italic=False, color=INK,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font=BODY, spacing=1.0):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    lines = [content] if isinstance(content, str) else content
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        run = p.add_run()
        run.text = ln
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
        run.font.name = font
    return tb

def slide_chrome(slide, section_label, page_num):
    """Add top red rule + section tag top-right + page number bottom-right."""
    rect(slide, 0, 0, 13.33, 0.04, RED)
    text(slide, 0.7, 0.25, 12, 0.3, section_label, size=10, color=INK2, font=MONO,
         align=PP_ALIGN.LEFT)
    text(slide, 0.7, 7.0, 12.0, 0.3, page_num, size=22, italic=True, color=INK,
         font=DISPLAY, align=PP_ALIGN.RIGHT)

# =================================================================
# SLIDE 1 — TITLE
# Just: brand + result. Whitespace everywhere.
# =================================================================
s1 = prs.slides.add_slide(blank)
fill_bg(s1, CREAM)
slide_chrome(s1, "HSE × X5  ·  ФИНАЛ  ·  ЗАДАЧА A", "I")

# Centered hero
text(s1, 0.7, 1.5, 12, 1, "Прогноз РТО магазинов",
     size=22, color=INK2, italic=True, font=DISPLAY)
text(s1, 0.7, 2.0, 12, 2.0, "«Пятёрочки»",
     size=130, bold=True, italic=True, color=RED, font=DISPLAY,
     spacing=0.85)
text(s1, 0.7, 3.7, 12, 2.0, "март 2025",
     size=130, bold=True, color=INK, font=DISPLAY,
     spacing=0.85)

# Bottom result strip
line(s1, 0.7, 5.9, 12.6, 5.9, INK, 0.75)
text(s1, 0.7, 6.05, 4, 0.3, "ЛИДЕРБОРД", size=10, color=INK2, font=MONO)
text(s1, 0.7, 6.3, 5, 1.0, "90.80", size=70, bold=True, color=INK, font=DISPLAY)

text(s1, 9.5, 6.05, 3.3, 0.3, "НА ПОЛНОЙ ВЫБОРКЕ", size=10, color=INK2, font=MONO,
     align=PP_ALIGN.RIGHT)
text(s1, 9.5, 6.3, 3.3, 1.0, "≈ 92.5", size=70, bold=True, color=RED, font=DISPLAY,
     align=PP_ALIGN.RIGHT)


# =================================================================
# SLIDE 2 — EDA Part 1: Quality
# ONE huge "0"
# =================================================================
s2 = prs.slides.add_slide(blank)
fill_bg(s2, CREAM)
slide_chrome(s2, "EDA — ЧАСТЬ 1  ·  КАЧЕСТВО", "II")

# Title small
text(s2, 0.7, 1.0, 12, 0.5, "ПЕРВОНАЧАЛЬНЫЙ АНАЛИЗ", size=11, color=RED, font=MONO)

# HUGE "0"
text(s2, 0.7, 1.5, 12, 4.5, "0",
     size=360, bold=True, color=INK, font=DISPLAY, align=PP_ALIGN.CENTER, spacing=0.85)

text(s2, 0.7, 5.5, 12, 0.6, "пропусков на 485 082 наблюдения",
     size=24, italic=True, color=INK2, font=DISPLAY, align=PP_ALIGN.CENTER)

# Bottom line
line(s2, 0.7, 6.4, 12.6, 6.4, INK, 0.5)
text(s2, 0.7, 6.55, 12, 0.5,
     "Выбросы убирать пытались — качество только падало.",
     size=15, italic=True, color=INK, font=DISPLAY, align=PP_ALIGN.CENTER)


# =================================================================
# SLIDE 3 — Features categorized
# Big "53" + 8 categories on a grid
# =================================================================
s3 = prs.slides.add_slide(blank)
fill_bg(s3, CREAM)
slide_chrome(s3, "EDA — ЧАСТЬ 2  ·  ПРИЗНАКИ", "III")

# Header
text(s3, 0.7, 1.0, 8, 1, "53", size=140, bold=True, color=INK, font=DISPLAY, spacing=0.85)
text(s3, 3.5, 1.7, 9, 0.6, "признаков", size=28, italic=True, color=INK2, font=DISPLAY)
text(s3, 3.5, 2.3, 9, 0.6, "в 8 категориях", size=18, color=INK2, font=BODY)

# 8 categories in a 4x2 grid
cats = [
    ("01",  "Тренды и лаги РТО",         "10", INK),
    ("02",  "Сезонные индексы",          "3",  INK),
    ("03",  "Рабочие дни",               "3",  INK),
    ("04",  "Инфляция",                  "2",  SLATE),
    ("05",  "★ Религиозный календарь",   "6",  RED),
    ("06",  "Поведенческие",             "12", INK),
    ("07",  "Статика магазина",          "16", INK),
    ("08",  "Категориальный таргет",     "1",  INK),
]

start_x = 0.7
start_y = 3.8
col_w = 3.05
col_h = 1.5
gap = 0.15
for i, (num, name, count, c) in enumerate(cats):
    col = i % 4
    row = i // 4
    x = start_x + col * (col_w + gap)
    y = start_y + row * (col_h + 0.2)
    # Top rule (thick if star)
    rect(s3, x, y, col_w, 0.025 if c != RED else 0.045, c)
    text(s3, x + 0.05, y + 0.12, col_w - 0.1, 0.4,
         f"№ {num}", size=9, color=INK3, font=MONO)
    text(s3, x + col_w - 0.5, y + 0.12, 0.5, 0.4,
         count, size=11, color=INK3, font=MONO, align=PP_ALIGN.RIGHT)
    text(s3, x + 0.05, y + 0.5, col_w - 0.1, 0.9, name,
         size=15, bold=True, italic=False, color=c if c==RED else INK, font=DISPLAY)


# =================================================================
# SLIDE 4 — Model: contrast 30% vs 3.56%
# =================================================================
s4 = prs.slides.add_slide(blank)
fill_bg(s4, CREAM)
slide_chrome(s4, "МОДЕЛЬ  ·  ВЫБОР ТАРГЕТА", "IV")

# Section title
text(s4, 0.7, 1.0, 12, 0.5, "ЧТО МЫ ПРЕДСКАЗЫВАЕМ", size=11, color=RED, font=MONO)

# Two big targets side by side
# Bad
text(s4, 0.7, 1.8, 6, 0.5, "Если напрямую РТО:", size=18, italic=True, color=INK2, font=DISPLAY)
text(s4, 0.7, 2.4, 6, 2.2, "≈ 30%", size=180, bold=True, color=RED, font=MONO, spacing=0.85)
text(s4, 0.7, 4.7, 6, 0.5, "MAPE — модель не справляется со шкалой",
     size=13, color=INK2, font=MONO)

# Vertical divider
line(s4, 6.65, 1.8, 6.65, 5.0, INK, 0.5)

# Good
text(s4, 7.0, 1.8, 6, 0.5, "Если log(РТО / база):", size=18, italic=True, color=INK2, font=DISPLAY)
text(s4, 7.0, 2.4, 6, 2.2, "3.56%", size=180, bold=True, color=FOREST, font=MONO, spacing=0.85)
text(s4, 7.0, 4.7, 6, 0.5, "MAPE на Mar-2024", size=13, color=INK2, font=MONO)

# Bottom
line(s4, 0.7, 5.5, 12.6, 5.5, INK, 0.5)
text(s4, 0.7, 5.7, 12, 0.5,
     "Лучшие модели: LightGBM × 10 + XGBoost × 2. Блендинг 0.65 / 0.35.",
     size=17, italic=True, color=INK, font=DISPLAY, align=PP_ALIGN.CENTER)
text(s4, 0.7, 6.3, 12, 0.5,
     "Также пробовали: SARIMA, MLP, CatBoost, Quantile, Per-region — все хуже.",
     size=12, color=INK2, font=BODY, align=PP_ALIGN.CENTER)


# =================================================================
# SLIDE 5 — Reflection: three big numbers
# =================================================================
s5 = prs.slides.add_slide(blank)
fill_bg(s5, CREAM)
slide_chrome(s5, "РЕФЛЕКСИЯ", "V")

text(s5, 0.7, 1.0, 12, 0.5, "СТОИТ ЛИ КАЖДАЯ ДЕСЯТАЯ ДОЛЯ ПРОЦЕНТА", size=11, color=RED, font=MONO)

# Three big numbers
col_w = 4.0
gap = 0.4
total_w = col_w * 3 + gap * 2
start_x = (13.33 - total_w) / 2
y_top = 2.2

cols = [
    ("12",     "моделей",    "10 LGB seeds + 2 XGB seeds", INK),
    ("~40",    "минут",      "полное обучение ансамбля", INK),
    ("0.5%",   "разница",    "между первыми в топ-10",     RED),
]
for i, (num, unit, sub, c) in enumerate(cols):
    x = start_x + i * (col_w + gap)
    text(s5, x, y_top, col_w, 1.8, num,
         size=110, bold=True, color=c, font=DISPLAY,
         align=PP_ALIGN.CENTER, spacing=0.85)
    text(s5, x, y_top + 1.7, col_w, 0.5, unit,
         size=20, italic=True, color=INK2, font=DISPLAY, align=PP_ALIGN.CENTER)
    line(s5, x + 0.8, y_top + 2.5, x + col_w - 0.8, y_top + 2.5, INK, 0.5)
    text(s5, x, y_top + 2.7, col_w, 0.5, sub,
         size=11, color=INK3, font=MONO, align=PP_ALIGN.CENTER)

# Bottom statement
line(s5, 0.7, 5.9, 12.6, 5.9, INK, 0.5)
text(s5, 0.7, 6.1, 12, 0.5,
     "Каждая 0.1% MAPE = реальный сдвиг места.",
     size=22, italic=True, color=INK, font=DISPLAY, align=PP_ALIGN.CENTER)
text(s5, 0.7, 6.7, 12, 0.4,
     "Готов к вопросам.",
     size=18, italic=True, color=RED, font=DISPLAY, align=PP_ALIGN.CENTER)

# =================================================================
out = '/home/lexeler/test-next-stage/solution_2/защита/Презентация_X5_финал.pptx'
prs.save(out)
print(f'Saved: {out}')
print(f'Slides: {len(prs.slides)}')
