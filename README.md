# Olist E-Ticaret Verisi ile Musteri Kaybi Tahmini ve Tavsiye Sistemi

Bu proje, Olist Brezilya e-ticaret veri seti ile musterilerin churn olasiligini tahmin etmeyi ve yuksek riskli musteriler icin urun onerileri uretmeyi hedefler.

## Bilesenler

- `churn_reco_olist.ipynb`: Orijinal notebook calismasi
- `olist_churn/`: Notebook mantiginin moduler Python surumu
- `run_pipeline.py`: Uctan uca pipeline giris noktasi
- `Data/`: Girdi veri dosyalari
- `outputs/`: Uretilen cikti dosyalari

## Moduler yapi

`olist_churn` paketi su sorumluluklara ayrildi:

- `config.py`: Pipeline ayarlari
- `data.py`: Veri yukleme, tablo birlestirme ve gozlem penceresi hazirlama
- `features.py`: Musteri feature engineering ve churn etiketi
- `modeling.py`: Split, model egitimi, model secimi ve feature importance
- `recommendation.py`: Yuksek riskli musteriler icin kategori bazli urun onerileri

Bu yapi notebook'taki tek parca akis yerine daha okunabilir, tekrar kullanilabilir ve test edilebilir bir temel saglar.

## Guncel modelleme yaklasimi

Pipeline artik tek bir rastgele split yerine zaman bazli snapshot'lar kullanir:

- Birden fazla cutoff tarihi uretilir
- En eski snapshot'lar train, sonraki snapshot validation, en yeni snapshot test olarak kullanilir
- Sadece yeterince olgun ve yakin gecmiste aktif musteriler modele dahil edilir
- Threshold secimi validation verisinde minimum precision kosulu ile yapilir

Bu, "herkesi churn" diye etiketlemeye kayan onceki yaklasima gore daha savunulabilir bir degerlendirme zemini saglar.

## Kurulum

```bash
pip install -r Requirements.txt
```

## Calistirma

```bash
python run_pipeline.py
```

Bu komut:

- Veriyi yukler ve birlestirir
- Zaman bazli snapshot veri seti olusturur
- Churn modelini egitir ve validation/test degerlendirmesi yapar
- Tum test snapshot musterileri icin churn skoru uretir
- En riskli musteriler icin urun onerileri kaydeder

Uretilen ciktilar:

- `outputs/customer_churn_scores.csv`
- `outputs/feature_importance.csv`
- `outputs/validation_model_results.csv`
- `outputs/high_risk_customer_recommendations.csv`

## Son test sonucu

31 Mart 2026 tarihli son yerel calistirma `python run_pipeline.py` komutu ile basariyla tamamlandi.

Ozet:

- Secilen model: `logistic_regression`
- Train snapshot sayisi: `2`
- Validation snapshot tarihi: `2018-04-20`
- Test snapshot tarihi: `2018-07-19`
- Validation ROC-AUC: `0.7158`
- Test ROC-AUC: `0.6868`
- Test PR-AUC: `0.9946`
- Test confusion matrix: `[[1, 14], [1, 1218]]`

## Notlar

- Gerekli paketler kurulduktan sonra pipeline bu repo halinde calisir durumdadir.
- `outputs/` altindaki dosyalar yeni pipeline kosusuyla guncellendi.
- Veri seti hala ciddi sekilde dengesizdir; model artik calisiyor olsa da is kalitesi icin churn taniminin ve karar esiginin daha ileri duzeyde iyilestirilmesi hala faydali olur.
