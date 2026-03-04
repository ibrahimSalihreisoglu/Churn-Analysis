# Churn Analysis

> Müşteri kayıp (churn) analizi ve makine öğrenmesi ile tahmin — uçtan uca bir Python / Streamlit projesi.

---

## İçindekiler

- [Proje Hakkında](#proje-hakkında)
- [Özellikler](#özellikler)
- [Kullanılan Teknolojiler](#kullanılan-teknolojiler)
- [Kurulum](#kurulum)
- [Çalıştırma](#çalıştırma)
- [Veri Seti Gereksinimleri](#veri-seti-gereksinimleri)
- [Proje Akışı](#proje-akışı)
- [Modeller ve Değerlendirme](#modeller-ve-değerlendirme)
- [Streamlit Arayüzü](#streamlit-arayüzü)

---

## Proje Hakkında

Bu proje, bir şirketin müşteri verilerini kullanarak **hangi müşterilerin hizmetten ayrılma (churn) riskinde olduğunu** tespit etmek için geliştirilmiş uçtan uca bir analiz ve tahmin sistemidir.

Proje; veri temizleme, keşifsel veri analizi, istatistiksel testler, makine öğrenmesi modelleme ve interaktif bir Streamlit arayüzünü tek bir dosyada bir araya getirir.

---

## Özellikler

- **Veri Hazırlama:** CSV okuma, sütun normalizasyonu, eksik değer analizi
- **Özellik Mühendisliği:** Yaş grubu (`AGE_GROUP`) ve abonelik süresi grubu (`SUBS_GROUP`) türetme
- **Segmentasyon Analizi:** Şehir, paket, cinsiyet ve ayrılma sebebi bazında churn özet tabloları
- **Erken Churn Analizi:** İlk yıl içinde ayrılan müşterilerin profil dağılımı
- **İstatistiksel Testler:**
  - Mann–Whitney U testi (abonelik süresi)
  - Welch t-testi + Hedges' g (yaş)
  - Ki-kare testi + Cramér's V (kategorik değişkenler)
- **Makine Öğrenmesi Modelleri:** Logistic Regression, Decision Tree, Random Forest, XGBoost
- **Görselleştirme:** Churn oran grafikleri, segment bazlı ısı haritası, ROC ve PR eğrileri, karışıklık matrisleri
- **Streamlit Arayüzü:** Yeni müşteri için gerçek zamanlı churn tahmini formu

---

## Kullanılan Teknolojiler

| Kategori | Kütüphane |
|---|---|
| Veri işleme | `pandas`, `numpy` |
| Makine öğrenmesi | `scikit-learn`, `xgboost` |
| İstatistik | `scipy`, `statsmodels` |
| Görselleştirme | `matplotlib`, `seaborn` |
| Arayüz | `streamlit` |

---

## Kurulum

```bash
# 1. Repoyu klonlayın
git clone https://github.com/ibrahimSalihreisoglu/Churn-Analysis.git
cd Churn-Analysis

# 2. Sanal ortam oluşturun (opsiyonel ama önerilir)
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Bağımlılıkları yükleyin
pip install pandas numpy scikit-learn xgboost matplotlib seaborn scipy statsmodels streamlit
```

---

## Çalıştırma

```bash
streamlit run Projeapp.py
```

Tarayıcınızda `http://localhost:8501` adresinde uygulama açılacaktır.

> **Not:** Uygulamanın çalışması için `data.csv` dosyasının proje kök dizininde bulunması gerekmektedir. Dosya `;` ayraçlı ve `latin5` kodlamalı olmalıdır.

---

## Veri Seti Gereksinimleri

`data.csv` dosyası aşağıdaki sütunları içermelidir:

| Sütun | Açıklama |
|---|---|
| `ID` | Müşteri kimliği |
| `AGE` | Müşteri yaşı |
| `SUBSCRIPTION_MONTHS` | Abonelik süresi (ay cinsinden — kod içinde yıla çevrilir) |
| `GENDER` | Cinsiyet |
| `CITY` | Şehir |
| `PACKAGE` | Abonelik paketi |
| `REASON_CODE` | Ayrılma sebebi kodu |
| `INTERVENTION_APPLIED` | Müdahale uygulandı mı? |
| `CHURN` | Hedef değişken (0 = kaldı, 1 = ayrıldı) |

---

## Proje Akışı

```
data.csv
   │
   ▼
1. Veri Yükleme & Temizleme
   ├── Sütun normalizasyonu
   ├── Yeniden adlandırma (ay → yıl)
   └── Eksik değer analizi
   │
   ▼
2. Churn Segmentasyonu
   ├── Kohort (abonelik süresi grubu)
   ├── Şehir, Paket, Yaş Grubu, Cinsiyet, Sebep Kodu bazında özetler
   └── Erken churn analizi (< 1 yıl)
   │
   ▼
3. İstatistiksel Testler
   ├── Mann–Whitney U (SUBSCRIPTION_YEARS)
   ├── Welch t-testi + Hedges' g (AGE)
   └── Ki-kare + Cramér's V (kategorik değişkenler)
   │
   ▼
4. Modelleme & Değerlendirme
   ├── Logistic Regression
   ├── Decision Tree
   ├── Random Forest
   └── XGBoost
   │
   ▼
5. Streamlit Arayüzü
   ├── Grafik görselleştirme (churn oranı / ısı haritası)
   └── Yeni müşteri churn tahmin formu
```

---

## Modeller ve Değerlendirme

Her model için aşağıdaki metrikler hesaplanır ve karşılaştırılır:

| Metrik | Açıklama |
|---|---|
| Accuracy | Genel doğruluk oranı |
| Precision | Churn tahmininin kesinliği |
| Recall | Gerçek churn vakalarını yakalama oranı |
| F1 Score | Precision ve Recall'ın harmonik ortalaması |
| ROC-AUC | Ayırt edicilik gücü |

Ek olarak; özellik önem grafikleri, karışıklık matrisleri, ROC eğrileri ve Precision–Recall eğrileri üretilir.

---

## Streamlit Arayüzü

Uygulama iki temel görsel modül sunar:

### 1. Churn Oran Grafikleri
Seçilen bir kategorik değişken (yaş grubu, şehir, paket vb.) bazında churn oranlarını bar grafik olarak gösterir. Grafik `fig/` klasörüne PDF olarak kaydedilir.

### 2. Segment Bazlı Isı Haritası
İki kategorik değişken arasındaki çapraz churn oranını görsel olarak sunar.

### 3. Tahmin Formu
Yeni bir müşteri için demografik ve abonelik bilgileri girilerek dört modelin churn olasılık tahminleri tablo halinde gösterilir.

---

## Lisans

Bu proje yalnızca eğitim ve araştırma amaçlıdır.
