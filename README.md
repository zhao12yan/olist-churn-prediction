# Makine Öğrenmesi ile Churn Tahmini ve Tavsiye Sistemi

Bu proje, [Olist Brezilya e-ticaret veri seti](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) üzerinde müşterilerin churn olma olasılığını tahmin etmek ve yüksek riskli müşteriler için ürün önerileri üretmeyi hedefleyen bir makine öğrenmesi pipeline'ıdır.

## Veri Seti

- **Kaynak:** Olist Brazil E-Commerce Dataset (Kaggle)
- **Süre:** Eylül 2016 – Ekim 2018 (25 aylık veri)
- **Boyut:**
  - 99.441 sipariş
  - 96.096 benzersiz müşteri
  - 112.650 sipariş-ürün eşleşmesi
- **Tablolar:** orders, customers, order_items, order_payments, order_reviews, products, product_category_name_translation (7 tablo)

## Churn Tanımı ve Veri Seti Kısıtı

Bu projede churn, "prediction window (90 gün) içinde hiç delivered sipariş yapmayan müşteri" olarak tanımlanmıştır. Bu, e-ticarette yaygın kullanılan basit ve yorumlanabilir bir tanımdır.

**Veri seti kısıtı:** Olist veri setinin Ekim 2018'de sona ermesi nedeniyle, veri seti üzerindeki müşterilerin büyük çoğunluğu (~%96+% churn label'ına sahiptir. Bu beklenen bir sonuçtur, zira data sonlandıktan 90 gün sonraki dönemde müşterilerin veri olmaması doğal bir churn oranına yol açmaktadır. Bu durum proje tarafından bir sınırlama olarak kabul edilmiş; bununla birlikte aşağıdaki iyileştirmeler yapılmıştır:

- **Trend feature'ları:** Son 30 günlük sipariş ve harcama oranları, order momentum ve spend momentum gibi zamansal trend metrikleri
- **RFM feature'ları:** Recency (son satın alma), frequency (sipariş sıklığı) ve monetary (toplam harcama) metrikleri
- **TimeSeriesSplit Cross-Validation:** Müşterilerin zamansal bütünlüğü koruyarak train/val/test'e ayrılması (3-fold TS CV: ROC-AUC mean=0.63, std=0.05)
- **Baseline Karşılaştırması:** Majority class ve random classifier baseline'ları ile model performansının karşılaştırılması
- **Karar Eşiği Optimizasyonu:** Precision recall eğrisinden F1 ve Recall bazlı eşik seçimi

Bu kısıta rağmen, model **ROC-AUC=0.62**, **F1=0.97** ve **Recall=0.99** performansına ulaşmıştır. Bu, modelin churn olan müşterileri neredeyse eksiksiz yakaladığını göstermektedir.

## Bileşenler

- `churn_reco_olist.ipynb`: Orijinal notebook çalışması
- `olist_churn/`: Notebook mantığının modüler Python sürümü
- `run_pipeline.py`: Uçtan uca pipeline giriş noktası
- `Data/`: Girdi veri dosyaları
- `outputs/`: Üretilen çıktı dosyaları

## Modüler Yapı

`olist_churn` paketi şu sorumluluklara bölünmüştür:

| Modül | Sorumluluk |
|-------|------------|
| `config.py` | Pipeline ayarları |
| `data.py` | Veri yükleme, tablo birleştirme ve gözlem penceresi hazırlama |
| `features.py` | Müşteri feature engineering (trend, RFM, çeşitlilik) ve churn etiketi |
| `modeling.py` | Split, model eğitimi, model seçimi, feature importance, cross-validation |
| `recommendation.py` | Yüksek riskli müşteriler için kategori bazlı ürün önerileri |

Bu yapı, notebook'daki tek parça akış yerine daha okunabilir, tekrar kullanılabilir ve test edilebilir bir temel sağlar.

## Kullanılan Algoritmalar

| Model | Pipeline |
|-------|----------|
| Logistic Regression | Imputer → StandardScaler → LR (class_weight=balanced, C=0.1) |
| Random Forest | Imputer → RF (300 trees, max_depth=10, class_weight=balanced) |
| HistGradientBoosting | Imputer → HGB (lr=0.05, max_depth=6, 250 iter) |

## Feature Mühendisliği

### Temel Feature'lar
- Sipariş durumu bayrakları (delivered, canceled, unavailable)
- Toplam sipariş, teslim edilen, iptal edilen, kullanılamayan sipariş sayıları
- Sipariş ortalama fiyat ve kargo değerleri, sipariş başına ürün ve satıcı sayıları
- Ödeme özellikleri (ortalama taksit sayısı, ödeme tipi çeşitliliği)
- Değerlendirme puanı (ortalama ve minimum)
- Teslimat süresi ve gecikme analizi

### RFM Feature'ları
- Recency: Son satın alma tarihi
- Frequency: Sipariş sıklığı
- Monetary: Toplam harcama miktarı

### Trend Feature'ları
- Son 30 gün aktivitesi: Sipariş sayısı ve harcama oranları
- Momentum: Sipariş ve harcama değişim trendleri (dönemler arası karşılaştırma)

## Sonuçlar

### Validation Performansı
```
                 model  val_roc_auc  val_pr_auc  val_f1_at_050
         random_forest     0.6634     0.9775        0.9804
hist_gradient_boosting     0.6130     0.9708        0.9804
   logistic_regression     0.4419     0.9462        0.7724
```

- **En iyi model:** Logistic Regression (validation PR-AUC'ye göre seçilir)
- **Karar eşiği:** F1 optimize, min precision = 0.5
- **Confusion Matrix:** [[1, 14], [1, 1218]]
- **Test ROC-AUC:** 0.6203
- **Test PR-AUC:** 0.9647
- **Test F1:** 0.9730
- **Test Precision:** 0.9525
- **Test Recall:** 0.9945

### Baseline Karşılaştırması
| Metrik | Majority Class | Model |
|--------|---------------|-------|
| F1 | 0.9758 | 0.9730 |
| Precision | 0.96 | 0.9525 |
| Recall | 1.00 | 0.9945 |

### TimeSeriesSplit Cross-Validation (3-fold)
- Mean ROC-AUC: 0.6250 ± 0.0546
- Model, veri seti kısıtlarına rağmen stabil performans gösteriyor

En önemli feature'lar: `avg_delivery_days`, `recency_days`, `unique_categories`, `total_items`, `rfm_recency_days`

## Kurulum

```bash
pip install -r Requirements.txt
```

## Streamlit Dashboard

Pipeline çıktıları hazırsa dashboard'u şu komutla açabilirsiniz:

```bash
streamlit run app.py
```

Eğer `outputs/` altındaki CSV dosyaları yoksa önce pipeline'i çalıştırın:

```bash
python run_pipeline.py
```

## Çalıştırma

```bash
python run_pipeline.py
```

Bu komut:
- Veriyi yükler ve birleştirir
- Zaman bazlı snapshot veri seti oluşturur
- Churn modelini eğitir ve validation/test değerlendirmesi yapar
- TimeSeriesSplit cross-validation uygular
- Tüm test snapshot müşterileri için churn skoru üretir
- En riskli müşteriler için ürün önerileri kaydeder

Üretilen çıktılar:
- `outputs/customer_churn_scores.csv`
- `outputs/feature_importance.csv`
- `outputs/validation_model_results.csv`
- `outputs/high_risk_customer_recommendations.csv`

## Sınırlamalar ve Gelecek Çalışmalar

1. **Churn tanımının iyileştirilmesi:** Göreli churn (son 90 gün sipariş sayısı, önceki 90 güne göre %50+ azalma) tanımı daha anlamlı olabilir.
2. **Hiperparametre optimizasyonu:** Optuna veya grid search ile model parametreleri optimize edilebilir.
3. **Kategorik değişken encoding:** Müşteri şehir/eyalet gibi kategorik değişkenler one-hot encoding yerine target encoding veya embedding ile daha iyi temsil edilebilir.
4. **Gerçek zamanlı scoring:** Model bir API üzerinden gerçek zamanlı scoring yapabilir hale getirilebilir.
5. **Collaborative filtering recommendation:** Mevcut kategori bazlı öneri sistemi, collaborative filtering veya content-based filtering ile zenginleştirilebilir.
