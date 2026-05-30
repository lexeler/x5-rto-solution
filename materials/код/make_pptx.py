"""Создаём PowerPoint презентацию для защиты решения хакатона X5 × HSE."""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
import os

PLOTS_DIR = '/home/lexeler/test-next-stage/solution_2/защита/plots'
OUT_PATH  = '/home/lexeler/test-next-stage/solution_2/защита/Презентация_X5_финал.pptx'

# Color palette
PRIMARY   = RGBColor(0x1F, 0x4E, 0x79)  # темно-синий
ACCENT    = RGBColor(0x2E, 0x7D, 0x32)  # тёмно-зелёный
ACCENT2   = RGBColor(0xD6, 0x28, 0x28)  # красный для акцентов
TEXT      = RGBColor(0x21, 0x21, 0x21)  # тёмный серый
SOFT      = RGBColor(0x55, 0x55, 0x55)
BG_LIGHT  = RGBColor(0xF5, 0xF7, 0xFA)
WHITE     = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width  = Inches(13.33)
prs.slide_height = Inches(7.5)

blank_layout = prs.slide_layouts[6]

def add_textbox(slide, x, y, w, h, text, size=18, bold=False, color=TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    if isinstance(text, str):
        text = [text]
    for i, line in enumerate(text):
        if i == 0:
            run = p.add_run()
        else:
            p2 = tf.add_paragraph()
            p2.alignment = align
            run = p2.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = 'Calibri'
    return tb

def add_filled_box(slide, x, y, w, h, fill_color, line=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.fill.background()
    return shape

def add_pic(slide, path, x, y, w, h):
    if os.path.exists(path):
        slide.shapes.add_picture(path, Inches(x), Inches(y), width=Inches(w), height=Inches(h))

def add_header(slide, text, color=PRIMARY):
    add_filled_box(slide, 0, 0, 13.33, 0.6, color)
    add_textbox(slide, 0.4, 0.05, 12.5, 0.5, text, size=24, bold=True, color=WHITE)

# ================ SLIDE 1 — Title ================
s1 = prs.slides.add_slide(blank_layout)
add_filled_box(s1, 0, 0, 13.33, 7.5, BG_LIGHT)
# Decorative band
add_filled_box(s1, 0, 2.5, 13.33, 0.05, PRIMARY)

add_textbox(s1, 1, 2.7, 11.33, 1.0,
            'Прогноз РТО магазинов «Пятёрочки» на март 2025',
            size=36, bold=True, color=PRIMARY, align=PP_ALIGN.CENTER)
add_textbox(s1, 1, 3.7, 11.33, 0.5,
            'Хакатон HSE × X5, финальный этап. Задача A.',
            size=18, color=SOFT, align=PP_ALIGN.CENTER)

# Results banner
add_filled_box(s1, 3.0, 4.5, 7.33, 1.5, WHITE)
add_textbox(s1, 3.0, 4.6, 7.33, 0.4,
            'Результаты', size=14, bold=True, color=SOFT, align=PP_ALIGN.CENTER)
add_textbox(s1, 3.0, 5.0, 3.5, 0.9,
            ['Лидерборд', '90.80'],
            size=14, bold=True, color=PRIMARY, align=PP_ALIGN.CENTER)
add_textbox(s1, 6.7, 5.0, 3.5, 0.9,
            ['На полной выборке', '≈ 92.5'],
            size=14, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)

# Make numbers big
for tb_x, num in [(3.0, '90.80'), (6.7, '≈ 92.5')]:
    tb2 = add_textbox(s1, tb_x, 5.3, 3.5, 0.7, num, size=36, bold=True,
                      color=(PRIMARY if num=='90.80' else ACCENT), align=PP_ALIGN.CENTER)

add_textbox(s1, 1, 6.5, 11.33, 0.5,
            'MAPE 3.56% (Mar-2024 backtest)   ·   18 657 магазинов   ·   26 месяцев истории',
            size=13, color=SOFT, align=PP_ALIGN.CENTER)

# ================ SLIDE 2 — EDA: 3 Key Findings ================
s2 = prs.slides.add_slide(blank_layout)
add_filled_box(s2, 0, 0, 13.33, 7.5, WHITE)
add_header(s2, 'Анализ данных — три находки, определившие архитектуру')

# Card 1
add_filled_box(s2, 0.4, 0.9, 4.1, 6.3, BG_LIGHT)
add_textbox(s2, 0.6, 1.05, 3.8, 0.5, '1. Случайное блуждание', size=18, bold=True, color=PRIMARY)
add_pic(s2, f'{PLOTS_DIR}/01_autocorrelation.png', 0.5, 1.55, 4.0, 3.6)
add_textbox(s2, 0.6, 5.2, 3.8, 1.9,
            ['autocorr десезонной выручки',
             '= +0.003 ≈ 0',
             '',
             '⇒ Холт, сглаживание,',
             '  усреднения — бесполезны.',
             '  Шумовой пол ~3% MAPE.'],
            size=12, color=TEXT)

# Card 2
add_filled_box(s2, 4.6, 0.9, 4.1, 6.3, BG_LIGHT)
add_textbox(s2, 4.8, 1.05, 3.8, 0.5, '2. Store-specific сезонность — шум', size=18, bold=True, color=PRIMARY)
add_pic(s2, f'{PLOTS_DIR}/02_seasonality_scatter.png', 4.7, 1.55, 4.0, 3.6)
add_textbox(s2, 4.8, 5.2, 3.8, 1.9,
            ['corr(коэф Feb→Mar 2023, 2024)',
             '= +0.04 ≈ 0',
             '',
             '⇒ индивидуальные сезонные',
             '  паттерны магазина = шум.',
             '  Только глобальный индекс.'],
            size=12, color=TEXT)

# Card 3
add_filled_box(s2, 8.8, 0.9, 4.1, 6.3, BG_LIGHT)
add_textbox(s2, 9.0, 1.05, 3.8, 0.5, '3. YoY-рост замедлился ×2', size=18, bold=True, color=PRIMARY)
add_pic(s2, f'{PLOTS_DIR}/04_yoy_slowdown.png', 8.9, 1.55, 4.0, 3.6)
add_textbox(s2, 9.0, 5.2, 3.8, 1.9,
            ['2023→2024:  +20.5%',
             '2024→2025:  +8.9%',
             '',
             '⇒ модель завышает Mar-2025.',
             '  Нужна глобальная калибровка',
             '  α = 0.985.'],
            size=12, color=TEXT)

# ================ SLIDE 3 — Architecture ================
s3 = prs.slides.add_slide(blank_layout)
add_filled_box(s3, 0, 0, 13.33, 7.5, WHITE)
add_header(s3, 'Архитектура решения')

add_textbox(s3, 0.4, 0.85, 12.5, 0.5,
            'Три блока, каждый — точечный ответ на находку из EDA',
            size=14, color=SOFT)

# Architecture image
add_pic(s3, f'{PLOTS_DIR}/06_architecture.png', 0.5, 1.4, 12.3, 5.0)

# Bottom formula box
add_filled_box(s3, 1.5, 6.5, 10.3, 0.85, BG_LIGHT)
add_textbox(s3, 1.6, 6.55, 10.1, 0.4,
            'Финальная формула',
            size=12, bold=True, color=SOFT, align=PP_ALIGN.CENTER)
add_textbox(s3, 1.6, 6.85, 10.1, 0.45,
            'прогноз = база × (0.65·exp(LGB10_corr) + 0.35·exp(XGB2_corr)) × 0.985',
            size=15, bold=True, color=PRIMARY, align=PP_ALIGN.CENTER)

# ================ SLIDE 4 — Religious Calendar (the special trick) ================
s4 = prs.slides.add_slide(blank_layout)
add_filled_box(s4, 0, 0, 13.33, 7.5, WHITE)
add_header(s4, 'Религиозный календарь — что отличает март 2025', ACCENT)

add_textbox(s4, 0.4, 0.85, 12.5, 0.5,
            'Пост и Масленица влияют на FMCG, но эти даты разные в 2023/2024/2025',
            size=14, color=SOFT)

add_pic(s4, f'{PLOTS_DIR}/05_lent_calendar.png', 0.5, 1.4, 6.5, 4.8)

# Table on the right
add_filled_box(s4, 7.4, 1.4, 5.5, 4.5, BG_LIGHT)
add_textbox(s4, 7.6, 1.55, 5.2, 0.5,
            'Различие месяцев', size=16, bold=True, color=PRIMARY)
table_lines = [
    '',
    'Mar-2023:  31/31 дней Поста, 0 Масленицы',
    'Mar-2024:  14/31 дней Поста, 7 Масленицы',
    'Mar-2025:  29/31 дней Поста, 2 Масленицы',
    '',
    'Эта структурная разница',
    'модели НЕ видна без явных фичей.',
    '',
    'Добавили:',
    '• lent_days_in_month',
    '• maslenitsa_days',
    '• days_to_easter',
    '',
    'Прирост на бэктесте: −0.03 п.п. MAPE',
    '(от 3.59% к 3.56%)',
]
add_textbox(s4, 7.6, 2.05, 5.2, 3.9, table_lines, size=12, color=TEXT)

# Bottom result
add_filled_box(s4, 0.5, 6.5, 12.3, 0.7, BG_LIGHT)
add_textbox(s4, 0.5, 6.55, 12.3, 0.6,
            'Это первая фича, давшая улучшение на лидерборде: heavy (90.79) → +religious (90.80)',
            size=14, bold=True, color=ACCENT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

# ================ SLIDE 5 — Results / Errors ================
s5 = prs.slides.add_slide(blank_layout)
add_filled_box(s5, 0, 0, 13.33, 7.5, WHITE)
add_header(s5, 'Результаты и анализ ошибок')

add_pic(s5, f'{PLOTS_DIR}/03_backtest_folds.png', 0.4, 1.0, 8.0, 4.5)

# Right column: where model errs
add_filled_box(s5, 8.6, 1.0, 4.4, 5.5, BG_LIGHT)
add_textbox(s5, 8.8, 1.15, 4.0, 0.5,
            'Где модель ошибается:', size=14, bold=True, color=PRIMARY)
errs = [
    '',
    '• Малые города:  MAPE ~4.5%',
    '  (vs Москва ~3.2%)',
    '',
    '• Молодые магазины (<1 года):',
    '  MAPE 8%+ — нет полной истории',
    '',
    '• Структурные сдвиги:',
    '  открытия/закрытия рядом —',
    '  не видно в данных',
    '',
    'Где работает хорошо:',
    '',
    '• Большие магазины, длинная',
    '  история, крупные города:',
    '  MAPE 2-3%',
]
add_textbox(s5, 8.8, 1.6, 4.0, 4.8, errs, size=11, color=TEXT)

# Bottom summary
add_filled_box(s5, 0.4, 5.7, 12.5, 1.5, BG_LIGHT)
add_textbox(s5, 0.5, 5.8, 12.3, 0.5,
            'Декомпозиция ошибки', size=13, bold=True, color=SOFT, align=PP_ALIGN.CENTER)
summary = [
    'Шумовой пол (физический предел):  ~3.0% MAPE',
    'Наш результат на Mar-2024:           3.56% MAPE  (мы в 60% пути от baseline до пола)',
    'Недоступно без внешних данных:   ~0.3 п.п. (праздники, инфляция по регионам, локальная конкуренция)',
]
add_textbox(s5, 0.6, 6.2, 12.1, 1.0, summary, size=12, color=TEXT, align=PP_ALIGN.LEFT)

# ================ SLIDE 6 — Reflection ================
s6 = prs.slides.add_slide(blank_layout)
add_filled_box(s6, 0, 0, 13.33, 7.5, WHITE)
add_header(s6, 'Рефлексия и развитие')

# Left column: что работает
add_filled_box(s6, 0.4, 1.0, 4.0, 6.0, RGBColor(0xE8, 0xF5, 0xE9))
add_textbox(s6, 0.55, 1.15, 3.7, 0.5, '✓ Что работает', size=16, bold=True, color=ACCENT)
works = [
    '',
    '• Мультипликативная',
    '  поправка к базе',
    '',
    '• Глобальная α = 0.985',
    '  (+0.4 балла LB)',
    '',
    '• Религиозный',
    '  календарь',
    '  (+0.01 LB, реальный',
    '   сигнал)',
    '',
    '• L1 loss = MAPE-',
    '  оптимально',
    '',
    '• Heavy ensemble:',
    '  LGB×10 + XGB×2',
]
add_textbox(s6, 0.55, 1.5, 3.7, 5.5, works, size=12, color=TEXT)

# Middle: что НЕ работает
add_filled_box(s6, 4.55, 1.0, 4.0, 6.0, RGBColor(0xFF, 0xEB, 0xEE))
add_textbox(s6, 4.7, 1.15, 3.7, 0.5, '✗ Что НЕ работает', size=16, bold=True, color=ACCENT2)
not_works = [
    '',
    '• Сегментная',
    '  калибровка (per-store,',
    '  per-region): −1..−2 балла',
    '',
    '• Per-store сезонность',
    '  (corr 0.04 = шум)',
    '',
    '• MLP / Neural Network:',
    '  MAPE 5.5% (хуже)',
    '',
    '• SARIMA blend:',
    '  90.69 LB (хуже)',
    '',
    '• Outlier filtering',
    '  (IQR, target bounds):',
    '  всегда хуже',
    '',
    '25+ экспериментов проверено',
]
add_textbox(s6, 4.7, 1.5, 3.7, 5.5, not_works, size=12, color=TEXT)

# Right: что дальше
add_filled_box(s6, 8.7, 1.0, 4.3, 6.0, RGBColor(0xFF, 0xF8, 0xE1))
add_textbox(s6, 8.85, 1.15, 4.0, 0.5, '→ Куда развиваться', size=16, bold=True, color=RGBColor(0xE6, 0x7E, 0x22))
future = [
    '',
    '1. Региональная инфляция',
    '   по федокругам Росстата',
    '',
    '2. Признаки локальной',
    '   конкуренции — открытия',
    '   и закрытия рядом',
    '',
    '3. Residual stacking —',
    '   второй LGB на ошибках',
    '',
    '4. Графовые модели на',
    '   сети ближайших',
    '   магазинов',
    '',
    'Ожидаемый прирост',
    'за месяц работы: ~0.3 п.п.',
]
add_textbox(s6, 8.85, 1.5, 4.0, 5.5, future, size=12, color=TEXT)

# ================ SLIDE 7 — Final summary ================
s7 = prs.slides.add_slide(blank_layout)
add_filled_box(s7, 0, 0, 13.33, 7.5, BG_LIGHT)

add_textbox(s7, 1, 1.0, 11.33, 0.8,
            'Итог',
            size=44, bold=True, color=PRIMARY, align=PP_ALIGN.CENTER)

# 3 big numbers
add_filled_box(s7, 1.5, 2.3, 3.3, 2.3, WHITE)
add_textbox(s7, 1.5, 2.4, 3.3, 0.5,
            'Лидерборд', size=14, color=SOFT, align=PP_ALIGN.CENTER, bold=True)
add_textbox(s7, 1.5, 3.0, 3.3, 1.0,
            '90.80', size=54, bold=True, color=PRIMARY, align=PP_ALIGN.CENTER)
add_textbox(s7, 1.5, 4.1, 3.3, 0.5,
            'по подвыборке', size=11, color=SOFT, align=PP_ALIGN.CENTER)

add_filled_box(s7, 5.0, 2.3, 3.3, 2.3, WHITE)
add_textbox(s7, 5.0, 2.4, 3.3, 0.5,
            'На полной выборке', size=14, color=SOFT, align=PP_ALIGN.CENTER, bold=True)
add_textbox(s7, 5.0, 3.0, 3.3, 1.0,
            '≈ 92.5', size=54, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
add_textbox(s7, 5.0, 4.1, 3.3, 0.5,
            'причинный бэктест 4 фолда', size=11, color=SOFT, align=PP_ALIGN.CENTER)

add_filled_box(s7, 8.5, 2.3, 3.3, 2.3, WHITE)
add_textbox(s7, 8.5, 2.4, 3.3, 0.5,
            'Экспериментов', size=14, color=SOFT, align=PP_ALIGN.CENTER, bold=True)
add_textbox(s7, 8.5, 3.0, 3.3, 1.0,
            '25+', size=54, bold=True, color=RGBColor(0xE6, 0x7E, 0x22), align=PP_ALIGN.CENTER)
add_textbox(s7, 8.5, 4.1, 3.3, 0.5,
            'все валидированы', size=11, color=SOFT, align=PP_ALIGN.CENTER)

# Reproducibility
add_filled_box(s7, 1, 5.0, 11.33, 1.5, WHITE)
add_textbox(s7, 1, 5.1, 11.33, 0.4,
            'Воспроизводимость', size=14, bold=True, color=PRIMARY, align=PP_ALIGN.CENTER)
repr_items = [
    '✓ !pip list показан    ✓ Random seed = 2026    ✓ test.csv бит-в-бит идентичен загруженному    ✓ Папка доступна по ссылке',
]
add_textbox(s7, 1, 5.5, 11.33, 0.8, repr_items, size=14, color=TEXT, align=PP_ALIGN.CENTER)

add_textbox(s7, 1, 6.8, 11.33, 0.5,
            'Готов к вопросам.',
            size=22, bold=True, color=PRIMARY, align=PP_ALIGN.CENTER)

# Save
prs.save(OUT_PATH)
print(f'Saved: {OUT_PATH}')
print(f'Слайдов: {len(prs.slides)}')
