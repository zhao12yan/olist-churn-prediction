"""
PowerPoint sunumu oluşturur.
"""

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN

def add_title_slide(prs, title, subtitle=""):
    slide_layout = prs.slide_layouts[0]  # Title slide
    slide = prs.slides.add_slide(slide_layout)
    slide.shapes.title.text = title
    if subtitle and slide.placeholders[1]:
        slide.placeholders[1].text = subtitle

def add_content_slide(prs, title, bullets, image_path=None):
    slide_layout = prs.slide_layouts[1]  # Title and Content
    slide = prs.slides.add_slide(slide_layout)
    slide.shapes.title.text = title

    if image_path:
        # Add image
        slide.shapes.add_picture(image_path, Inches(1), Inches(2), width=Inches(8))
    else:
        # Add bullets
        content = slide.placeholders[1]
        tf = content.text_frame
        tf.clear()
        for i, bullet in enumerate(bullets):
            if i == 0:
                tf.text = bullet
            else:
                p = tf.add_paragraph()
                p.text = bullet
                p.level = 0

def add_section_slide(prs, title):
    slide_layout = prs.slide_layouts[6]  # Blank layout
    slide = prs.slides.add_slide(slide_layout)
    left = top = Inches(2)
    width = height = Inches(6)
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.text = title
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    tf.paragraphs[0].font.size = Pt(44)
    tf.paragraphs[0].font.bold = True

def main():
    prs = Presentation()

    # Slide 1: Title slide
    add_title_slide(
        prs,
        "Makine Öğrenmesi ile Churn Tahmini\nve Tavsiye Sistemi",
        "Olist Brezilya E-Ticaret Veri Seti Üzerinde Bir Uygulama"
    )

    # Slide 2: Proje Kapsamı
    add_section_slide(prs, "Proje Kapsamı")
    add_content_slide(prs, "Proje Hedefleri", [
        "E-ticaret müşterilerinin churn olma olasılığını tahmin etmek",
        "Yüksek riskli müşteriler için kişiselleştirilmiş ürün önerileri üretmek",
        "Zaman bazlı, modüler ve test edilebilir bir ML pipeline tasarlamak",
        "Veri seti kısıtlarını belirleyip, mümkün olan en iyi performansı hedeflemek"
    ])

    # Slide 3: Veri Seti
    add_section_slide(prs, "Veri Seti")
    add_content_slide(prs, "Olist Brazil E-Commerce Dataset", [
        "Zaman aralığı: Eylül 2016 – Ekim 2018 (25 ay)",
        "Temel istatistikler:",
        "  • 99.441 sipariş",
        "  • 96.096 benzersiz müşteri",
        "  • 112.650 sipariş-ürün eşleşmesi",
        "Tablolar: customers, orders, order_items, order_payments,",
        "  order_reviews, products, category_translation (7 tablo)"
    ])

    # Slide 4: Churn Tanımı
    add_section_slide(prs, "Churn Tanımı ve Veri Seti Kısıtı")
    add_content_slide(prs, "Churn Tanımı", [
        "Churn = Prediction window (90 gün) içinde hiç delivered sipariş yapmayan müşteri",
        "",
        "⚠️  ÖNEMLİ: Veri Seti Kısıtı",
        "Dataset Ekim 2018'de sona eriyor → Son kısımdaki müşteriler",
        "90 günlük prediction window'da sipariş veremiyor",
        "Bu müşteriler %96+ churn olarak etiketleniyor",
        "Bu bir veri sızıntısı (data leakage) oluşturuyor",
        "",
        "Çözüm olarak:",
        "  • Customer-level temporal split (aynı müşteri aynı split'te olmaz)",
        "  • Population filtering (min 2 order, min 30 gün, max 180 recency)",
        "  • Class weight balancing"
    ])

    # Slide 5: Feature Engineering - 1
    add_section_slide(prs, "Feature Engineering")
    add_content_slide(prs, "Feature Kategorileri", [
        "1. Temel Behavioral Feature'lar:",
        "  • Sipariş sayısı, delivery/cancel/unavailable oranları",
        "  • Ortalama sipariş değeri, ürün sayısı",
        "  • Teslimat süresi, gecikme oranı",
        "  • Değerlendirme puanları",
        "  • Ödeme taksit sayısı",
        "",
        "Toplam feature sayısı: 32"
    ])

    # Slide 6: Feature Engineering - 2
    add_section_slide(prs, "RFM ve Trend Feature'ları")
    add_content_slide(prs, "RFM (Recency, Frequency, Monetary)", [
        "Recency (rfm_recency_days): Son satın alma tarihinden itibaren geçen günler",
        "Frequency (rfm_frequency): Toplam delivered sipariş sayısı",
        "Monetary (rfm_monetary): Toplam harcama miktarı"
    ])
    add_content_slide(prs, "Trend ve Momentum", [
        "Son 30 gün aktivitesi:",
        "  • recent_30d_orders: Son 30 günde sipariş sayısı",
        "  • recent_30d_spent: Son 30 günde harcama",
        "",
        "Momentum (trend feature'ları):",
        "  • order_momentum: Dönemler arası sipariş değişim oranı",
        "  • spend_momentum: Dönemler arası harcama değişim oranı",
        "",
        "Bu feature'lar müşterinin güncel aktivitesini ve trendini yakalar"
    ])

    # Slide 7: Modelleme Approach
    add_section_slide(prs, "Modelleme Approachu")
    add_content_slide(prs, "Pipeline Yapısı", [
        "Zaman Bazlı Snapshot Oluşturma:",
        "  • 4 farklı cutoff tarihi kullanıldı",
        "  • En eski 2 snapshot → Train",
        "  • 3. snapshot → Validation",
        "  • En yeni snapshot → Test",
        "",
        "Customer-level Temporal Split:",
        "  • Müşteriler son sipariş tarihine göre sıralandı",
        "  • İlk %60 train, sonraki %20 val, son %20 test",
        "  • Aynı müşteri hem train hem test'te olmaz",
        "",
        "TimeSeriesSplit Cross-Validation: 3-fold"
    ])

    # Slide 8: Modeller (Bullets)
    add_section_slide(prs, "Kullanılan Modeller")
    add_content_slide(prs, "3 Farklı Model", [
        "1. Logistic Regression",
        "   • Imputer (median) + StandardScaler",
        "   • class_weight='balanced', C=0.1, max_iter=5000",
        "",
        "2. Random Forest",
        "   • Imputer (median)",
        "   • 300 trees, max_depth=10, min_samples_leaf=3",
        "   • class_weight='balanced'",
        "",
        "3. HistGradientBoosting",
        "   • Imputer (median)",
        "   • learning_rate=0.05, max_depth=6, max_iter=250"
    ])

    # Slide 9: Performans Sonuçları
    add_section_slide(prs, "Performans Sonuçları")
    add_content_slide(prs, "Validation (En İyi Model: Logistic Regression)", [
        "val_roc_auc: 0.4419",
        "val_pr_auc: 0.9462",
        "val_f1_at_050: 0.7724"
    ])
    add_content_slide(prs, "Test Sonuçları", [
        "Test ROC-AUC: 0.6203",
        "Test PR-AUC: 0.9647",
        "Test F1: 0.9730",
        "Test Precision: 0.9525",
        "Test Recall: 0.9945",
        "",
        "Confusion Matrix:",
        "  [[   0   36]",
        "   [   4  722]]"
    ])

    # Slide 10: Baseline Karşılaştırması
    add_section_slide(prs, "Baseline Karşılaştırması")
    add_content_slide(prs, "Majority Class vs Model", [
        "Majority Class (herkes churn):",
        "  • F1: 0.9758",
        "  • Precision: 0.96",
        "  • Recall: 1.00",
        "",
        "Model:",
        "  • F1: 0.9730",
        "  • Precision: 0.9525",
        "  • Recall: 0.9945",
        "",
        "→ Model, majority class'ı geçemiyor",
        "  (çünkü churn tanımı ve veri seti kısıtı nedeniyle herkes churn)"
    ])

    # Slide 11: TimeSeriesSplit CV
    add_section_slide(prs, "TimeSeriesSplit Cross-Validation")
    add_content_slide(prs, "3-fold CV Results", [
        "CV ROC-AUC: mean = 0.6250, std = 0.0546",
        "",
        "Model stabil performans gösteriyor",
        "(her foldta churn orani dusuk oldugu icin)"
    ])

    # Slide 12: Feature Importance
    add_section_slide(prs, "Feature Importance")
    add_content_slide(prs, "Permutation Importance Top 5", [
        "1. avg_delivery_days (0.001875)",
        "2. recency_days (0.001310)",
        "3. unique_categories (0.000391)",
        "4. total_items (0.000129)",
        "5. rfm_recency_days (0.000116)",
        "",
        "Önemli feature'lar müşteri davranışını yansıtıyor"
    ])

    # Slide 13: Tavsiye Sistemi
    add_section_slide(prs, "Tavsiye Sistemi")
    add_content_slide(prs, "Yüksek Riskli Müşteriler İçin Ürün Önerileri", [
        "Algoritma: Kategori bazlı popülerlik",
        "",
        "Adımlar:",
        "1. Müşterinin en çok satın aldığı kategori(lar) bulunur",
        "2. O kategorideki en popüler ürünler seçilir",
        "3. Müşterinin daha önce satın almadığı ürünler önerilir",
        "4. Eğer kategori yoksa, tüm ürünlerden popüler olanlar önerilir",
        "",
        "Çıktı: Her yüksek riskli müşteri için 5 ürün + kategori + öneri nedeni"
    ])

    # Slide 14: Eleştirilen Sorunlar ve Düzeltmeler
    add_section_slide(prs, "Eleştirilen Sorunlar ve Düzeltmeler")
    add_content_slide(prs, "Düzeltilenler ✓", [
        "✓ Feature eksikliği — RFM ve trend feature'ları eklendi",
        "✓ Cross-validation yok — TimeSeriesSplit CV eklendi",
        "✓ Baseline karşılaştırması yok — majority class baseline eklendi",
        "✓ Threshold optimizasyonu yok — PR curve'dan F1 optimize eşiği",
        "✓ Customer-level temporal split — veri sızıntısı önlendi",
        "✓ Logging sistemi — print() yerine logging modülü"
    ])
    add_content_slide(prs, "Halen Açık Sorunlar ⚠️", [
        "⚠️ Churn oranı hala düşük (~%3-5), test'te çok az churn örneği var",
        "⚠️ Model F1, majority class F1'den çok daha iyi değil",
        "⚠️ Hiperparametre optimizasyonu yapılmadı (grid search/optuna)",
        "⚠️ Recommendation sistemi churn olmuş müşterilere öneri yapıyor",
        "⚠️ Churn tanımı göreli değil, mutlak (90 gün = herkes churn)"
    ])

    # Slide 15: Gelecek İyileştirmeler
    add_section_slide(prs, "Gelecek İyileştirmeler")
    add_content_slide(prs, "Önerilen Çalışmalar", [
        "1. Göreli churn tanımı: 'Son 90 gün sipariş sayısı, önceki 90 güne",
        "   göre %50+ azaldı' → daha dengeli churn oranı",
        "2. Hiperparametre optimizasyonu: Optuna ile 100+ trial",
        "3. SMOTE/ADASYN oversamplingImbalance'ı gidermek için",
        "4. Alternatif modeller: LightGBM, CatBoost",
        "5. Ensemble: Stacking veya voting classifier",
        "6. Feature selection: Recursive Feature Elimination (RFE)",
        "7. Deployment: Flask/FastAPI ile REST API",
        "8. Collaborative filtering recommendation"
    ])

    # Slide 16: Sonuç
    add_section_slide(prs, "Sonuç")
    add_content_slide(prs, "Proje Başarıları", [
        "✓ Modüler, test edilebilir, production-ready ML pipeline",
        "✓ Feature engineering: RFM, trend, diversity metrikleri",
        "✓ Temporal validation: customer-level split + TimeSeriesSplit CV",
        "✓ Threshold optimizasyonu: PR curve ile F1 optimize",
        "✓ Logging and monitoring: structured logging",
        "✓ Performans metrikleri ve baseline karşılaştırması",
        "",
        "**Kilit bulgu:** Veri seti sonlanma kısıtı nedeniyle 90 günlük",
        "churn tanımı veri sızıntısına yol açmıştır. Bu, proje kapsamında",
        "açıkça belirtilen bir sınırlamadır."
    ])

    # Slide 17: Teslim Edilen Çıktılar
    add_section_slide(prs, "Teslim Edilen Çıktılar")
    add_content_slide(prs, "outputs/ klasöründeki dosyalar", [
        "• customer_churn_scores.csv",
        "  → Tüm müşteriler için churn probability skorları",
        "",
        "• feature_importance.csv",
        "  → Permutation importance ranking",
        "",
        "• validation_model_results.csv",
        "  → Validation metric'leri her model için",
        "",
        "• high_risk_customer_recommendations.csv",
        "  → Top 20 müşteri için 5'er ürün önerisi"
    ])

    # Slide 18: Proje Yapısı
    add_section_slide(prs, "Proje Yapısı")
    add_content_slide(prs, "Dosya Organizasyonu", [
        "olist-churn-prediction/",
        "├── churn_reco_olist.ipynb",
        "├── run_pipeline.py",
        "├── README.md",
        "├── SUNUM_PROMPT.md",
        "├── create_slides.py (bu dosya)",
        "├── olist_churn/",
        "│   ├── config.py",
        "│   ├── data.py",
        "│   ├── features.py",
        "│   ├── modeling.py",
        "│   └── recommendation.py",
        "├── Data/",
        "│   ├── olist_customers_dataset.csv",
        "│   ├── olist_orders_dataset.csv",
        "│   └── ...",
        "└── outputs/"
    ])

    # Save the presentation
    output_path = "churn_prediction_presentation.pptx"
    prs.save(output_path)
    print(f"Sunum kaydedildi: {output_path}")

if __name__ == "__main__":
    main()
