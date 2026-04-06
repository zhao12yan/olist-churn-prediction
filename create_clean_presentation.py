from __future__ import annotations

from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
PPTX_PATH = ROOT / "olist_churn_sunum_duzeltilmis.pptx"

NAVY = RGBColor(15, 23, 42)
BLUE = RGBColor(37, 99, 235)
GREEN = RGBColor(22, 163, 74)
ORANGE = RGBColor(249, 115, 22)
RED = RGBColor(220, 38, 38)
GRAY = RGBColor(100, 116, 139)
LIGHT = RGBColor(248, 250, 252)
WHITE = RGBColor(255, 255, 255)
BLACK = RGBColor(15, 23, 42)


def load_outputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scores = pd.read_csv(OUTPUT_DIR / "customer_churn_scores.csv")
    models = pd.read_csv(OUTPUT_DIR / "validation_model_results.csv")
    importance = pd.read_csv(OUTPUT_DIR / "feature_importance.csv")
    recommendations = pd.read_csv(OUTPUT_DIR / "high_risk_customer_recommendations.csv")
    return scores, models, importance, recommendations


def set_background(slide, color=LIGHT) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_textbox(
    slide,
    text: str,
    left: float,
    top: float,
    width: float,
    height: float,
    size: int = 20,
    bold: bool = False,
    color=BLACK,
    align=PP_ALIGN.LEFT,
):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.TOP
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.alignment = align
    paragraph.font.name = "Aptos"
    paragraph.font.size = Pt(size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = color
    return box


def add_title(slide, title: str, subtitle: str | None = None) -> None:
    add_textbox(slide, title, 0.65, 0.35, 12.0, 0.55, size=28, bold=True, color=NAVY)
    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(0.65),
        Inches(1.05),
        Inches(1.25),
        Inches(0.05),
    )
    line.fill.solid()
    line.fill.fore_color.rgb = BLUE
    line.line.color.rgb = BLUE
    if subtitle:
        add_textbox(slide, subtitle, 0.65, 1.18, 12.0, 0.35, size=12, color=GRAY)


def add_bullets(
    slide,
    bullets: list[str],
    left: float = 0.9,
    top: float = 1.6,
    width: float = 11.6,
    height: float = 5.3,
    size: int = 20,
) -> None:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True

    for index, item in enumerate(bullets):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = item
        paragraph.level = 0
        paragraph.font.name = "Aptos"
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = BLACK
        paragraph.space_after = Pt(8)


def add_card(
    slide,
    title: str,
    value: str,
    left: float,
    top: float,
    width: float,
    height: float,
    color=BLUE,
) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = RGBColor(226, 232, 240)
    add_textbox(slide, title, left + 0.2, top + 0.15, width - 0.4, 0.3, size=12, bold=True, color=GRAY)
    add_textbox(slide, value, left + 0.2, top + 0.52, width - 0.4, 0.55, size=24, bold=True, color=color)


def add_footer(slide, number: int) -> None:
    add_textbox(
        slide,
        f"Olist Churn Prediction | {number}",
        10.7,
        7.08,
        2.15,
        0.22,
        size=9,
        color=GRAY,
        align=PP_ALIGN.RIGHT,
    )


def add_bar(slide, label: str, value: float, maximum: float, left: float, top: float, width: float, color) -> None:
    add_textbox(slide, label, left, top - 0.03, 3.1, 0.25, size=11, color=BLACK)
    background = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(left + 3.25),
        Inches(top + 0.04),
        Inches(width),
        Inches(0.18),
    )
    background.fill.solid()
    background.fill.fore_color.rgb = RGBColor(226, 232, 240)
    background.line.color.rgb = RGBColor(226, 232, 240)

    filled_width = 0.0 if maximum == 0 else width * float(value) / float(maximum)
    foreground = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(left + 3.25),
        Inches(top + 0.04),
        Inches(filled_width),
        Inches(0.18),
    )
    foreground.fill.solid()
    foreground.fill.fore_color.rgb = color
    foreground.line.color.rgb = color
    value_text = f"{value:.4f}" if 0 < value < 1 else f"{int(value):,}"
    add_textbox(slide, value_text, left + 3.35 + width, top - 0.03, 1.2, 0.25, size=10, color=GRAY)


def add_simple_table(slide, rows: list[list[str]], left: float, top: float, width: float, height: float) -> None:
    table_shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top), Inches(width), Inches(height))
    table = table_shape.table
    for row_index, row in enumerate(rows):
        for col_index, value in enumerate(row):
            cell = table.cell(row_index, col_index)
            cell.text = value
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if row_index == 0 else WHITE
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.name = "Aptos"
                paragraph.font.size = Pt(11)
                paragraph.font.bold = row_index == 0
                paragraph.font.color.rgb = WHITE if row_index == 0 else BLACK


def build_presentation() -> None:
    scores, models, importance, recommendations = load_outputs()
    best_model = models.sort_values(["val_roc_auc", "val_pr_auc"], ascending=[False, False]).iloc[0]
    risk_counts = scores["risk_segment"].value_counts().reindex(["high", "medium", "low"]).fillna(0).astype(int)
    top_features = importance.head(6)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, NAVY)
    add_textbox(slide, "Makine Öğrenmesi ile\nChurn Tahmini ve Tavsiye Sistemi", 0.85, 1.1, 11.5, 1.5, size=38, bold=True, color=WHITE)
    add_textbox(slide, "Olist e-ticaret veri seti üzerinde müşteri kaybı tahmini, ürün önerisi ve Streamlit paneli", 0.9, 2.85, 11.2, 0.55, size=18, color=RGBColor(219, 234, 254))
    add_textbox(slide, "Sunum dosyası", 0.9, 6.55, 4.5, 0.3, size=13, color=RGBColor(219, 234, 254))

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    add_title(slide, "1. Projenin Amacı")
    add_bullets(slide, [
        "E-ticaret müşterilerinin tekrar satın alma yapmama riskini önceden tahmin etmek.",
        "Her müşteri için churn olasılığı ve risk segmenti üretmek.",
        "Yüksek riskli müşteriler için ürün önerisi hazırlamak.",
        "Notebook çalışmasını tekrar çalıştırılabilir bir makine öğrenmesi akışına ve web paneline dönüştürmek.",
    ])
    add_footer(slide, 2)

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    add_title(slide, "2. Veri Seti")
    add_card(slide, "Kaynak", "Olist", 0.8, 1.45, 2.35, 1.1, BLUE)
    add_card(slide, "Dönem", "2016-2018", 3.45, 1.45, 2.35, 1.1, GREEN)
    add_card(slide, "Tablo", "7 CSV", 6.1, 1.45, 2.35, 1.1, ORANGE)
    add_card(slide, "Odak", "Müşteri davranışı", 8.75, 1.45, 3.45, 1.1, RED)
    add_bullets(slide, [
        "Kullanılan tablolar: müşteri, sipariş, sipariş ürünü, ödeme, yorum, ürün ve kategori çevirisi.",
        "Sipariş, ödeme, yorum, ürün kategorisi ve teslimat bilgileri müşteri seviyesine birleştirildi.",
        "Veri seti tarihsel olduğu için gerçek zamanlı canlı veri değildir; bu durum sonuçları yorumlarken dikkate alındı.",
    ], top=3.05, size=19)
    add_footer(slide, 3)

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    add_title(slide, "3. Churn Tanımı")
    add_bullets(slide, [
        "Churn: 90 günlük tahmin penceresi içinde teslim edilmiş siparişi bulunmayan müşteri.",
        "Bu tanım e-ticaret için anlaşılır ve ölçülebilir bir başlangıç sağlar.",
        "Önemli kısıt: Veri seti belirli bir tarihte bittiği için son dönemde yeni sipariş gözlenemez.",
        "Bu nedenle churn oranı çok yüksek çıkar ve model sonuçları mutlaka referans değerlerle birlikte yorumlanmalıdır.",
    ])
    add_footer(slide, 4)

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    add_title(slide, "4. Çözüm Mimarisi")
    steps = ["Veri", "Özellik\nüretimi", "Model\neğitimi", "Skorlama", "Ürün\nönerisi", "Web\npaneli"]
    for index, step in enumerate(steps):
        x = 0.65 + index * 2.05
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2.45), Inches(1.55), Inches(0.8))
        box.fill.solid()
        box.fill.fore_color.rgb = BLUE if index in (2, 5) else WHITE
        box.line.color.rgb = BLUE
        add_textbox(slide, step, x + 0.1, 2.62, 1.35, 0.45, size=11, bold=True, color=WHITE if index in (2, 5) else NAVY, align=PP_ALIGN.CENTER)
        if index < len(steps) - 1:
            add_textbox(slide, "→", x + 1.62, 2.62, 0.4, 0.3, size=22, bold=True, color=GRAY, align=PP_ALIGN.CENTER)
    add_bullets(slide, [
        "run_pipeline.py: veri hazırlama, model eğitimi, skorlama ve çıktı üretimi.",
        "olist_churn/: veri, özellik üretimi, modelleme ve öneri modülleri.",
        "app.py: üretilen CSV dosyalarını okuyarak Streamlit paneli oluşturur.",
    ], top=4.25, size=18)
    add_footer(slide, 5)

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    add_title(slide, "5. Özellik Üretimi")
    add_bullets(slide, [
        "RFM metrikleri: son satın alma zamanı, satın alma sıklığı ve toplam harcama.",
        "Davranışsal metrikler: sipariş sayısı, toplam harcama, ortalama sepet değeri ve kategori çeşitliliği.",
        "Teslimat deneyimi: teslimat süresi, gecikme oranı ve yorum puanı.",
        "Trend metrikleri: son 30 gün sipariş/harcama oranı ve momentum değişimleri.",
        "Amaç: Müşterinin hem geçmiş değerini hem de güncel aktivitesini modele göstermek.",
    ])
    add_footer(slide, 6)

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    add_title(slide, "6. Modelleme Yaklaşımı")
    add_bullets(slide, [
        "Denenen modeller: Logistic Regression, Random Forest ve HistGradientBoosting.",
        "Aynı müşterinin hem eğitim hem test setinde bulunmasını azaltmak için müşteri seviyesinde zamansal ayrım kullanıldı.",
        "Model karşılaştırmasında ROC-AUC, PR-AUC, F1 ve kesinlik değerleri izlendi.",
        "Sınıf dengesizliği nedeniyle sonuçlar çoğunluk sınıfı referans değeriyle birlikte yorumlandı.",
    ])
    add_footer(slide, 7)

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    add_title(slide, "7. Model Sonuçları")
    model_display_names = {
        "random_forest": "Random Forest",
        "hist_gradient_boosting": "HistGradientBoosting",
        "logistic_regression": "Logistic Regression",
    }
    rows = [["Model", "ROC-AUC", "PR-AUC", "F1"]]
    for _, row in models.iterrows():
        rows.append([
            model_display_names.get(str(row["model"]), str(row["model"])),
            f"{row['val_roc_auc']:.3f}",
            f"{row['val_pr_auc']:.3f}",
            f"{row['val_f1_at_050']:.3f}",
        ])
    add_simple_table(slide, rows, 0.9, 1.55, 11.5, 1.7)
    add_bullets(slide, [
        f"Doğrulama ROC-AUC değerine göre en iyi model: {model_display_names.get(str(best_model['model']), str(best_model['model']))} ({best_model['val_roc_auc']:.3f}).",
        f"En iyi modelin PR-AUC değeri: {best_model['val_pr_auc']:.3f}.",
        "F1 değeri yüksek görünse de churn oranı çok yüksek olduğu için tek başına yeterli bir başarı kanıtı değildir.",
    ], top=3.9, size=18)
    add_footer(slide, 8)

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    add_title(slide, "8. Skorlama Çıktıları")
    add_card(slide, "Skorlanan müşteri", f"{len(scores):,}", 0.8, 1.45, 3.0, 1.15, BLUE)
    add_card(slide, "Ortalama churn riski", f"{scores['churn_probability'].mean():.1%}", 4.05, 1.45, 3.0, 1.15, RED)
    add_card(slide, "Öneri yapılan müşteri", f"{recommendations['customer_unique_id'].nunique():,}", 7.3, 1.45, 3.0, 1.15, GREEN)
    add_card(slide, "Öneri satırı", f"{len(recommendations):,}", 10.55, 1.45, 2.0, 1.15, ORANGE)
    maximum = float(risk_counts.max())
    add_textbox(slide, "Risk segment dağılımı", 0.9, 3.15, 4.0, 0.4, size=18, bold=True, color=NAVY)
    add_bar(slide, "Yüksek", float(risk_counts["high"]), maximum, 0.9, 3.8, 5.6, RED)
    add_bar(slide, "Orta", float(risk_counts["medium"]), maximum, 0.9, 4.4, 5.6, ORANGE)
    add_bar(slide, "Düşük", float(risk_counts["low"]), maximum, 0.9, 5.0, 5.6, GREEN)
    add_bullets(slide, [
        "Panelde müşteri skorları risk segmentine ve minimum churn olasılığına göre filtrelenebilir.",
        "Bu çıktı pazarlama aksiyonları için önceliklendirme listesi olarak kullanılabilir.",
    ], left=7.25, top=3.65, width=5.1, height=2.0, size=18)
    add_footer(slide, 9)

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    add_title(slide, "9. Ürün Öneri Sistemi")
    add_bullets(slide, [
        "Önce churn olasılığı yüksek müşteriler seçilir.",
        "Müşterinin geçmişte en çok satın aldığı kategoriler bulunur.",
        "Aynı kategoride popüler olan ve müşterinin daha önce almadığı ürünler önerilir.",
        "Kategori bilgisi yetersizse genel popüler ürünler kullanılır.",
        f"Bu çalışmada {recommendations['customer_unique_id'].nunique()} müşteri için {len(recommendations)} öneri satırı üretildi.",
    ])
    add_footer(slide, 10)

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    add_title(slide, "10. Streamlit Web Paneli")
    add_bullets(slide, [
        "Yeni arayüz dosyası: app.py.",
        "Çalıştırma komutu: streamlit run app.py.",
        "Panel sekmeleri: Skorlar, Özellik Önemleri, Öneriler ve Model Sonuçları.",
        "Panel modeli yeniden eğitmez; makine öğrenmesi akışı tarafından üretilen CSV çıktılarını hızlıca görselleştirir.",
        "Sunum sırasında canlı demo için http://localhost:8501 adresi açılabilir.",
    ])
    add_footer(slide, 11)

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    add_title(slide, "11. En Önemli Özellikler")
    maximum_importance = float(top_features["importance"].max())
    for index, (_, row) in enumerate(top_features.iterrows()):
        add_bar(slide, str(row["feature"]), float(row["importance"]), maximum_importance, 0.85, 1.7 + index * 0.72, 5.7, BLUE)
    add_bullets(slide, [
        "Son satın alma zamanı ve teslimat deneyimi modelde öne çıkan sinyaller arasında.",
        "Kategori çeşitliliği ve toplam ürün adedi müşteri bağlılığı hakkında bilgi veriyor.",
        "Önem değerleri düşük olduğu için sonuçlar veri kısıtıyla birlikte yorumlanmalıdır.",
    ], left=7.3, top=1.85, width=5.2, height=3.2, size=17)
    add_footer(slide, 12)

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide)
    add_title(slide, "12. Sınırlamalar ve Sonraki Adımlar")
    add_bullets(slide, [
        "Sınırlama: Veri seti belirli bir tarihte bittiği için churn etiketi doğal olarak dengesizleşiyor.",
        "Sınırlama: F1 değeri tek başına yeterli değil; referans değerle karşılaştırma gerekir.",
        "Sonraki adım: Göreli churn tanımı denenebilir. Örnek: önceki 90 güne göre aktivitede %50 düşüş.",
        "Sonraki adım: LightGBM/CatBoost, hiperparametre optimizasyonu ve daha gelişmiş öneri algoritmaları eklenebilir.",
        "Ürünleştirme adımı: Model kaydı, API servisi ve canlı tahmin formu eklenebilir.",
    ])
    add_footer(slide, 13)

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, NAVY)
    add_textbox(slide, "Kapanış", 0.85, 0.85, 4.0, 0.55, size=32, bold=True, color=WHITE)
    add_textbox(slide, "Bu projede notebook tabanlı çalışma; modüler makine öğrenmesi akışı, müşteri skorlama çıktısı, ürün öneri sistemi ve Streamlit web paneli olan sunulabilir bir projeye dönüştürüldü.", 0.9, 2.0, 11.5, 1.1, size=24, bold=True, color=WHITE)
    add_textbox(slide, "Demo komutu: streamlit run app.py", 0.95, 5.35, 6.0, 0.45, size=18, bold=True, color=RGBColor(219, 234, 254))
    add_textbox(slide, "Ana mesaj: Model sonuçları veri kısıtı ve referans değerlerle birlikte dürüstçe yorumlanmalıdır.", 0.95, 6.1, 10.5, 0.4, size=16, color=RGBColor(219, 234, 254))

    prs.save(PPTX_PATH)
    print(PPTX_PATH)
    print(f"slides={len(prs.slides)}")


if __name__ == "__main__":
    build_presentation()
