# Olist E-Ticaret Verisi ile Müşteri Kaybı (Churn) Tahmini ve Tavsiye Sistemi

Bu proje, **Olist Brezilya E-Ticaret veri seti** kullanılarak müşterilerin platformu terk etme olasılığını tahmin etmeyi ve yüksek riskli müşteriler için kişiselleştirilmiş ürün önerileri sunmayı amaçlamaktadır.

Proje iki temel bileşenden oluşmaktadır:

- **Churn Prediction (Müşteri Kaybı Tahmini)**
- **Recommendation System (Tavsiye Sistemi)**

Amaç, müşteri davranışlarını analiz ederek hem kayıp riski taşıyan müşterileri belirlemek hem de bu müşterilere uygun ürün önerileri sunarak elde tutma stratejilerine katkı sağlamaktır.

---

## Proje Özeti

E-ticaret sektöründe yeni müşteri kazanmak, mevcut müşteriyi elde tutmaktan çoğu zaman daha maliyetlidir. Bu nedenle müşteri kaybını önceden tahmin etmek ve doğru aksiyonlar almak büyük önem taşır.

Bu projede:

- geçmiş sipariş verileri kullanılarak müşteri bazlı özellikler üretilmiştir,
- zaman tabanlı bir churn tanımı oluşturulmuştur,
- makine öğrenmesi modelleri ile churn tahmini yapılmıştır,
- yüksek riskli müşteriler için satın alma geçmişine dayalı ürün önerileri geliştirilmiştir.

---

## Kullanılan Veri Seti

Projede **Olist E-Commerce Public Dataset** kullanılmıştır.

Kullanılan ana dosyalar:

- `olist_customers_dataset.csv`
- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_order_payments_dataset.csv`
- `olist_order_reviews_dataset.csv`
- `olist_products_dataset.csv`
- `product_category_name_translation.csv`

Bu veri seti; müşteri, sipariş, ödeme, ürün, kategori ve yorum bilgilerini içermektedir.

---

## Problem Tanımı

### 1. Müşteri Kaybı (Churn) Tahmini

Veri setinde hazır bir `churn` etiketi bulunmadığı için churn değişkeni proje kapsamında tanımlanmıştır.

Kullanılan yaklaşım:

- Belirli bir **cutoff date** tarihine kadar müşterinin geçmiş davranışlarından feature üretilmiştir.
- Bu tarihten sonraki **90 gün içinde** tekrar teslim edilmiş (`delivered`) sipariş vermeyen müşteriler **churn = 1** olarak etiketlenmiştir.
- Sipariş veren müşteriler ise **churn = 0** olarak kabul edilmiştir.

Bu yaklaşım sayesinde zaman bazlı ve veri sızıntısını azaltan bir churn modeli kurulmuştur.

### 2. Tavsiye Sistemi

Yüksek churn riski taşıyan müşteriler için basit ama işlevsel bir öneri sistemi geliştirilmiştir.

Öneri mantığı:

- Müşterinin geçmişte en sık alışveriş yaptığı kategoriler bulunur.
- Bu kategorilerde en popüler ürünler seçilir.
- Müşterinin daha önce satın aldığı ürünler yeniden önerilmez.

---

## Proje Akışı

### 1. Veri Hazırlama
- CSV dosyaları okundu
- Tarih sütunları `datetime` formatına dönüştürüldü
- İlgili tablolar birleştirildi

### 2. Özellik Mühendisliği (Feature Engineering)
Müşteri bazlı çeşitli özellikler üretildi. Bunlardan bazıları:

- son alışverişten bu yana geçen gün sayısı (`recency`)
- toplam sipariş sayısı
- toplam harcama tutarı
- ortalama sipariş tutarı
- toplam ürün sayısı
- ortalama yorum puanı
- ortalama teslimat süresi
- geç teslim oranı
- farklı ürün sayısı
- farklı kategori sayısı
- iptal oranı

### 3. Churn Label Oluşturma
- gözlem dönemi
- gelecek 90 günlük tahmin dönemi

mantığıyla churn etiketi oluşturuldu.

### 4. Modelleme
Aşağıdaki sınıflandırma modelleri denendi:

- Logistic Regression
- Random Forest
- HistGradientBoostingClassifier

### 5. Model Değerlendirme
Modeller aşağıdaki metriklerle değerlendirildi:

- ROC-AUC
- PR-AUC
- F1 Score
- Confusion Matrix
- Classification Report

### 6. Tavsiye Sistemi
Yüksek riskli müşteriler için kategori bazlı popüler ürün önerileri üretildi.

---

## Klasör Yapısı

```bash
.
├── Data/
│   ├── olist_customers_dataset.csv
│   ├── olist_orders_dataset.csv
│   ├── olist_order_items_dataset.csv
│   ├── olist_order_payments_dataset.csv
│   ├── olist_order_reviews_dataset.csv
│   ├── olist_products_dataset.csv
│   └── product_category_name_translation.csv
│
├── outputs/
│   ├── customer_churn_scores.csv
│   ├── feature_importance.csv
│   ├── validation_model_results.csv
│   └── high_risk_customer_recommendations.csv
│
├── churn_reco_olist.ipynb
└── README.md