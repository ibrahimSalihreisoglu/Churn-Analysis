# Churn Analysis — Müşteri Kayıp Analizi ve Tahmini

Telekom sektörü müşteri verileri üzerinde churn (müşteri kaybı) analizi.
Veri hazırlama, segmentasyon, istatistiksel testler ve 4 farklı ML modeli karşılaştırması içerir.
Streamlit arayüzü ile interaktif görselleştirme ve canlı tahmin formu sunar.

## Proje Yapısı

```
├── churn_analysis.py       # Ana script (EDA + modelleme + Streamlit UI)
├── data.csv                # Veri seti
├── fig/                    # Kaydedilen grafikler
├── requirements.txt
├── .gitignore
└── README.md
```

## İçerik

### 1. Veri Hazırlama
- Kolon normalizasyonu, yaş grubu ve abonelik süresi grubu oluşturma.
- `SUBSCRIPTION_MONTHS` değeri 12'ye bölünerek gerçekten yıl birimine dönüştürülür.

### 2. Churn Segmentasyonu
- Abonelik süresi, şehir, paket, yaş grubu, cinsiyet ve neden koduna göre churn oranları
- Erken churn analizi (< 1 yıl)

### 3. Görselleştirme (Streamlit)
- Kırılım bazlı churn oranı bar chart
- Çapraz segment ısı haritası

### 4. İstatistiksel Testler
- **Abonelik süresi:** Mann-Whitney U testi + rank-biserial korelasyon
- **Yaş:** Welch t-test + Hedges' g etki büyüklüğü
- **Kategorik değişkenler:** Ki-kare testi + Cramér's V.
- `REASON_CODE` churn sonrasında oluşabilecek bir alan olduğundan tahmin modelinden çıkarılmıştır; yalnızca açıklayıcı analizlerde kullanılır.

### 5. Modelleme
4 model eğitilip karşılaştırılıyor:

| Model | Açıklama |
|-------|----------|
| Logistic Regression | Scaled veri, balanced class weight |
| Decision Tree | max_depth=5, balanced |
| Random Forest | max_depth=10, balanced_subsample |
| XGBoost | scale_pos_weight ile dengeleme |

Değerlendirme: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix, ROC ve PR eğrileri.

### 6. Tahmin Formu
Streamlit formu ile yeni müşteri bilgisi girip 4 modelden churn olasılığı alınabilir. Kategorik değişkenler train/test ayrımından sonra, yalnızca eğitim verisine göre kodlanır.

## Veri notu

`data.csv` müşteri verisi bu depoda bulunmuyor. Uygulamayı çalıştırmadan önce yetkili olduğunuz veri dosyasını proje kök dizinine `data.csv` adıyla yerleştirin. Dosya `;` ayıracı ve `latin5` kodlamasıyla okunur. Varsayılan dosya yolu proje kökündeki `data.csv` konumudur; farklı bir yol için `CHURN_DATA_PATH` ortam değişkeni kullanılabilir. Veri dosyası yoksa uygulama çalışmaz. Veri seti depoya eklenmediği için gerçek veriyle model sonuçları bu depoda otomatik olarak yeniden üretilemez.

## Kurulum ve Çalıştırma

```bash
git clone https://github.com/ibrahimSalihreisoglu/Churn-Analysis.git
cd Churn-Analysis
pip install -r requirements.txt
streamlit run churn_analysis.py
```

## Kullanılan Teknolojiler

- Python, Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn, XGBoost
- SciPy (istatistiksel testler)
- Streamlit (interaktif arayüz)

## Medium

[Medium](https://medium.com/@ibrahim.salihreisoglu/gizlilik-notu-fce4f03bb6d3)
