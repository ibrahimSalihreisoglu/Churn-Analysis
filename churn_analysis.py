"""
Churn Analysis — Müşteri kayıp analizi ve tahmini.
Veri hazırlama, EDA, segmentasyon, istatistiksel testler,
4 farklı ML modeli karşılaştırması ve Streamlit tahmin formu.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import scipy.stats as stats
from scipy.stats import chi2_contingency, mannwhitneyu, ttest_ind
from itertools import product

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, auc, confusion_matrix, precision_recall_curve
)


# ---- Yardımcı Fonksiyonlar ----

def churn_summary(df, group_col, target="CHURN"):
    """Verilen kırılıma göre churn özet tablosu döndürür."""
    tablo = (
        df.groupby(group_col)[target]
        .agg(kisi_sayisi="count", churn_sayisi="sum")
        .reset_index()
    )
    tablo["ikna_sayisi"] = tablo["kisi_sayisi"] - tablo["churn_sayisi"]
    tablo["churn_orani_%"] = (tablo["churn_sayisi"] / tablo["kisi_sayisi"] * 100).round(2)
    tablo["ikna_orani_%"] = (tablo["ikna_sayisi"] / tablo["kisi_sayisi"] * 100).round(2)
    return tablo


def model_report(name, y_true, y_pred, y_prob):
    """Tek model için metrik sözlüğü döndürür."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "ROC-AUC": auc(fpr, tpr),
    }


# ---- 1) Veri Yükleme ve Ön İşleme ----

DATA_PATH = os.environ.get("CHURN_DATA_PATH", "data.csv")
if not os.path.isfile(DATA_PATH):
    raise FileNotFoundError(
        f"Veri dosyasi bulunamadi: {DATA_PATH}. "
        "CHURN_DATA_PATH ile dosya yolunu belirtebilirsiniz."
    )

veri = pd.read_csv(DATA_PATH, sep=";", encoding="latin5")
veri.columns = (
    veri.columns.astype(str).str.strip()
    .str.upper()
    .str.replace(r"\\s+", "_", regex=True)
)
veri = veri.loc[:, ~veri.columns.duplicated()].copy()

required_columns = {
    "ID", "AGE", "GENDER", "CITY", "PACKAGE",
    "SUBSCRIPTION_MONTHS", "CHURN", "REASON_CODE",
}
missing_columns = sorted(required_columns - set(veri.columns))
if missing_columns:
    raise KeyError(f"Eksik zorunlu kolonlar: {missing_columns}")

veri["SUBSCRIPTION_MONTHS"] = pd.to_numeric(
    veri["SUBSCRIPTION_MONTHS"], errors="coerce"
)
veri["AGE"] = pd.to_numeric(veri["AGE"], errors="coerce")
veri["CHURN"] = pd.to_numeric(veri["CHURN"], errors="coerce")
veri = veri.dropna(subset=["CHURN"]).copy()
if not set(veri["CHURN"].unique()).issubset({0, 1}):
    raise ValueError("CHURN hedefi yalnizca 0 ve 1 degerlerini icermelidir.")
veri["CHURN"] = veri["CHURN"].astype(int)
if veri["CHURN"].nunique() != 2:
    raise ValueError("Modelleme icin CHURN hedefinde iki sinif da bulunmalidir.")
veri["SUBSCRIPTION_YEARS"] = veri["SUBSCRIPTION_MONTHS"] / 12

# Gruplandırma değişkenleri
subs_max = veri["SUBSCRIPTION_YEARS"].max()
subs_edges = sorted(set([0, 1, 3, 5, max(5.000001, subs_max)]))
subs_labels = ["0-1 yıl", "2-3 yıl", "4-5 yıl", "6+ yıl"][-(len(subs_edges) - 1):]
veri["SUBS_GROUP"] = pd.cut(
    veri["SUBSCRIPTION_YEARS"], bins=subs_edges,
    labels=subs_labels, right=True, include_lowest=True
)

veri["AGE_GROUP"] = pd.cut(
    veri["AGE"],
    bins=[18, 25, 35, 45, 60, 120],
    labels=["18-25", "26-35", "36-45", "46-60", "61+"],
    right=True, include_lowest=True
)

print(veri.head())
print(veri.describe())
print(veri.info())
print("\nEksik değerler:\n", veri.isnull().sum())


# ---- 2) Churn Segmentasyonu ----

kirilim_kolonlari = ["SUBS_GROUP", "CITY", "PACKAGE", "AGE_GROUP", "GENDER", "REASON_CODE"]

for col in kirilim_kolonlari:
    tablo = churn_summary(veri, col)
    print(f"\n=== {col} ===")
    print(tablo.nlargest(10, "kisi_sayisi"))


# ---- 3) Erken Churn Analizi (< 1 Yıl) ----

erken = veri[(veri["CHURN"] == 1) & (veri["SUBSCRIPTION_YEARS"] < 1)].copy()
print(f"\nErken churn: {len(erken)} kişi | %{100 * len(erken) / len(veri):.2f}")

for col in kirilim_kolonlari:
    if col not in erken.columns:
        continue
    t = (
        erken.groupby(col)["ID"].count()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(6)
    )
    t["oran_%"] = (100 * t["count"] / len(erken)).round(2)
    print(f"\nErken churn — {col}:\n{t}")


# ---- 4) Görselleştirme (Streamlit) ----

kat_kol = ["AGE_GROUP", "SUBS_GROUP", "GENDER", "CITY", "PACKAGE",
           "INTERVENTION_APPLIED", "REASON_CODE"]

st.title("Churn Analiz Görselleştirme")
st.caption("Menüden grafik tipi seç → butona bas → grafiği gör.")

plot_type = st.radio("Grafik tipi", ["CHURN oranı", "Isı haritası"], horizontal=True)
os.makedirs("fig", exist_ok=True)

if plot_type == "CHURN oranı":
    col = st.selectbox("Kırılım kolonu", options=kat_kol)
    if st.button("Grafiği Göster"):
        stat = (
            veri.groupby(col)["CHURN"]
            .agg(toplam="sum", oran="mean")
            .reset_index()
            .sort_values("toplam", ascending=False)
            .head(7)
        )
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(x=col, y="oran", data=stat, order=stat[col].tolist(), ax=ax)

        for bar, (_, row) in zip(ax.patches, stat.iterrows()):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{int(row['toplam'])} kişi\n%{row['oran']*100:.1f}",
                ha="center", va="bottom", fontsize=9
            )
        ax.set_title(f"{col} bazında CHURN oranı")
        ax.set_ylim(0, 1.1)
        plt.xticks(rotation=30)
        plt.tight_layout()

        fname = f"fig/churn_orani_{col}.pdf"
        fig.savefig(fname, dpi=300, bbox_inches="tight")
        st.pyplot(fig)
        plt.close(fig)

elif plot_type == "Isı haritası":
    col1 = st.selectbox("Satır", options=kat_kol, key="c1")
    col2 = st.selectbox("Sütun", options=kat_kol, key="c2")
    k = st.number_input("Top k satır/sütun", 3, 20, 8, 1)

    if st.button("Isı Haritasını Göster"):
        seg = (
            veri.groupby([col1, col2])["CHURN"]
            .agg(rate="mean", n="size")
            .reset_index()
        )
        rows = seg.groupby(col1)["n"].sum().nlargest(k).index
        cols = seg.groupby(col2)["n"].sum().nlargest(k).index

        piv = (
            seg[seg[col1].isin(rows) & seg[col2].isin(cols)]
            .pivot(index=col1, columns=col2, values="rate")
        )
        annot = piv.map(lambda v: f"{v:.2%}" if pd.notnull(v) else "-")

        fig, ax = plt.subplots(figsize=(9, 5))
        sns.heatmap(piv.fillna(0), annot=annot, fmt="", vmin=0, vmax=1,
                    cmap="coolwarm", linewidths=0.5, ax=ax)
        ax.set_title(f"Churn Isı Haritası — {col1} × {col2} (Top {k})")

        fname = f"fig/isi_haritasi_{col1}_x_{col2}.pdf"
        fig.savefig(fname, dpi=300, bbox_inches="tight")
        st.pyplot(fig)
        plt.close(fig)


# ---- 5) İstatistiksel Testler ----

# Abonelik süresi — normallik kontrolü + Mann-Whitney U
fig_subs, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.histplot(veri["SUBSCRIPTION_YEARS"], bins=30, kde=True, ax=axes[0])
axes[0].set_title("Abonelik Süresi — Histogram")
stats.probplot(veri["SUBSCRIPTION_YEARS"], dist="norm", plot=axes[1])
axes[1].set_title("Q-Q Plot")
st.pyplot(fig_subs)
plt.close(fig_subs)

subs0 = veri.loc[veri["CHURN"] == 0, "SUBSCRIPTION_YEARS"].dropna().astype(float).values
subs1 = veri.loc[veri["CHURN"] == 1, "SUBSCRIPTION_YEARS"].dropna().astype(float).values

U, p = mannwhitneyu(subs0, subs1, alternative="two-sided")
U_g, _ = mannwhitneyu(subs0, subs1, alternative="greater")
r_rb = 1 - 2 * U_g / (len(subs0) * len(subs1))

print(f"\nMann-Whitney U: U={U:.0f}, p={p:.3e}, rank-biserial r={r_rb:.3f}")
print(f"  CHURN=0 → ort={subs0.mean():.2f}, medyan={np.median(subs0):.2f}")
print(f"  CHURN=1 → ort={subs1.mean():.2f}, medyan={np.median(subs1):.2f}")

# Yaş — Welch t-test + Hedges' g
fig_age, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.histplot(veri["AGE"], bins=30, kde=True, ax=axes[0])
axes[0].set_title("Yaş — Histogram")
stats.probplot(veri["AGE"], dist="norm", plot=axes[1])
axes[1].set_title("Q-Q Plot")
st.pyplot(fig_age)
plt.close(fig_age)

age0 = veri.loc[veri["CHURN"] == 0, "AGE"].dropna().astype(float).values
age1 = veri.loc[veri["CHURN"] == 1, "AGE"].dropna().astype(float).values

t_stat, p_val = ttest_ind(age0, age1, equal_var=False)
na, nb = len(age0), len(age1)
sp = np.sqrt(((na - 1) * age0.var(ddof=1) + (nb - 1) * age1.var(ddof=1)) / (na + nb - 2))
hedges_g = (age0.mean() - age1.mean()) / sp * (1 - 3 / (4 * (na + nb) - 9))

print(f"\nWelch t-test (AGE): t={t_stat:.3f}, p={p_val:.3e}, Hedges' g={hedges_g:.3f}")

# Kategorik değişkenler — Ki-kare + Cramér's V
city_counts = veri["CITY"].value_counts()
veri["CITY_GROUPED"] = veri["CITY"].replace(city_counts[city_counts < 5].index, "Other")

reason_counts = veri["REASON_CODE"].value_counts()
veri["REASON_GROUPED"] = veri["REASON_CODE"].replace(reason_counts[reason_counts < 5].index, "Other")

chi2_sonuclar = []
for col in ["GENDER", "PACKAGE", "CITY_GROUPED", "REASON_GROUPED"]:
    ct = pd.crosstab(veri[col], veri["CHURN"])
    chi2, p, dof, _ = chi2_contingency(ct)
    k = min(ct.shape)
    V = np.sqrt(chi2 / (ct.values.sum() * (k - 1))) if k > 1 else np.nan
    etki = "küçük" if V < 0.1 else ("orta" if V < 0.3 else "büyük")

    chi2_sonuclar.append({
        "Değişken": col, "Ki-kare": round(chi2, 2), "p": f"{p:.3e}",
        "d.f.": dof, "Cramér's V": round(V, 3), "Etki": etki,
        "Anlamlı": "Evet" if p < 0.05 else "Hayır"
    })

print("\n", pd.DataFrame(chi2_sonuclar))


# ---- 6) Modelleme ----

# REASON_CODE churn sonrasinda olusabilecek bir alan oldugundan tahmin ozelligi olarak kullanilmaz.
# Segmentasyon ve aciklayici analizlerde tutulur.
num_cols = ["AGE", "SUBSCRIPTION_YEARS"]
cat_cols = ["GENDER", "PACKAGE", "CITY_GROUPED"]

X_raw = veri[num_cols + cat_cols].copy()
y = veri["CHURN"].astype(int)

# Once bol, sonra kategorik kodlamayi yalnizca egitim verisinde ogren.
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, stratify=y
)
# Numerik imputasyon yalnizca egitim verisinden ogrenilir.
numeric_medians = X_train_raw[num_cols].median()
if numeric_medians.isna().any():
    raise ValueError("Egitim verisinde tamamen bos numerik kolon var.")
X_train_raw = X_train_raw.copy()
X_test_raw = X_test_raw.copy()
X_train_raw[num_cols] = X_train_raw[num_cols].fillna(numeric_medians)
X_test_raw[num_cols] = X_test_raw[num_cols].fillna(numeric_medians)

# Kategorik seviye sozlugu yalnizca egitim verisinden ogrenilir.
category_levels = {
    col: sorted(X_train_raw[col].dropna().astype(str).unique().tolist())
    for col in cat_cols
}
def encode_categories(frame):
    encoded = frame[num_cols].copy()
    for col in cat_cols:
        values = frame[col].astype("string")
        known = category_levels[col]
        values = values.where(values.isin(known), pd.NA)
        categorical = pd.Categorical(values, categories=known)
        dummies = pd.get_dummies(categorical, prefix=col, dummy_na=True, dtype=int)
        dummies.index = frame.index
        encoded = pd.concat([encoded, dummies], axis=1)
    return encoded

X_train = encode_categories(X_train_raw)
X_test = encode_categories(X_test_raw).reindex(columns=X_train.columns, fill_value=0)
X = X_train.copy()

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# 4 model tanımla ve eğit
modeller = {
    "Logistic Regression": LogisticRegression(
        max_iter=5000, class_weight="balanced", random_state=42
    ).fit(X_train_sc, y_train),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5, class_weight="balanced", random_state=42
    ).fit(X_train, y_train),

    "Random Forest": RandomForestClassifier(
        max_depth=10, min_samples_split=10, min_samples_leaf=5,
        class_weight="balanced_subsample", random_state=42
    ).fit(X_train, y_train),

    "XGBoost": XGBClassifier(
        learning_rate=0.08, max_depth=5, subsample=0.9, colsample_bytree=0.9,
        scale_pos_weight=(y_train == 0).sum() / max(1, (y_train == 1).sum()),
        eval_metric="aucpr", random_state=42
    ).fit(X_train, y_train),
}

# Tahminler (LR scaled veri kullanıyor, diğerleri raw)
tahminler = {}
for name, mdl in modeller.items():
    Xt = X_test_sc if name == "Logistic Regression" else X_test
    tahminler[name] = {
        "pred": mdl.predict(Xt),
        "prob": mdl.predict_proba(Xt)[:, 1],
    }

# Performans tablosu
perf = pd.DataFrame([
    model_report(name, y_test, t["pred"], t["prob"])
    for name, t in tahminler.items()
]).set_index("Model").round(3)

print("\n=== Model Karşılaştırması ===")
print(perf)

# Feature Importance grafikleri
palette_map = {
    "Logistic Regression": "Blues_r",
    "Decision Tree": "Greens_r",
    "Random Forest": "Purples_r",
    "XGBoost": "Oranges_r",
}

for name, mdl in modeller.items():
    if name == "Logistic Regression":
        imp = np.abs(mdl.coef_[0])
    else:
        imp = mdl.feature_importances_

    fi = (pd.DataFrame({"Feature": X.columns, "Importance": imp})
          .sort_values("Importance", ascending=False).head(15))

    fig_fi = plt.figure(figsize=(10, 6))
    sns.barplot(data=fi, y="Feature", x="Importance", palette=palette_map[name])
    plt.title(f"{name} — Feature Importance")
    st.pyplot(fig_fi)
    plt.close(fig_fi)

# Confusion Matrix (2x2 grid)
fig_cm, axes = plt.subplots(2, 2, figsize=(14, 10))
etiketler = np.array([["TN", "FP"], ["FN", "TP"]])

for ax, (name, t) in zip(axes.ravel(), tahminler.items()):
    cm = confusion_matrix(y_test, t["pred"])
    ax.imshow(cm, cmap="Blues")
    ax.set_title(f"{name}")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Tahmin 0", "Tahmin 1"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Gerçek 0", "Gerçek 1"])

    total = cm.sum()
    for i, j in product(range(2), range(2)):
        val = cm[i, j]
        ax.text(j, i, f"{etiketler[i,j]}\n{val}\n%{100*val/total:.1f}",
                ha="center", va="center", fontsize=11,
                color="white" if val > cm.max() / 2 else "black")

plt.tight_layout(h_pad=3, w_pad=3)
st.pyplot(fig_cm)
plt.close(fig_cm)

# ROC eğrileri
fig_roc = plt.figure(figsize=(6, 5))
for name, t in tahminler.items():
    fpr, tpr, _ = roc_curve(y_test, t["prob"])
    plt.plot(fpr, tpr, label=f"{name} ({auc(fpr, tpr):.3f})")
plt.plot([0, 1], [0, 1], "--", color="gray")
plt.legend()
plt.title("ROC Curves")
st.pyplot(fig_roc)
plt.close(fig_roc)

# Precision-Recall eğrileri
fig_pr = plt.figure(figsize=(6, 5))
for name, t in tahminler.items():
    prec, rec, _ = precision_recall_curve(y_test, t["prob"])
    plt.plot(rec, prec, label=name)
plt.legend()
plt.title("Precision–Recall Curves")
st.pyplot(fig_pr)
plt.close(fig_pr)


# ---- 7) Yeni Müşteri Churn Tahmini (Form) ----

st.subheader("Müşteri Churn Tahmini")

with st.form("tahmin_formu"):
    age_input  = st.text_input("Yaş", value="")
    subs_input = st.text_input("Abonelik Süresi (yıl)", value="")
    gender_input  = st.selectbox("Cinsiyet", ["—"] + sorted(veri["GENDER"].dropna().unique().tolist()))
    city_input    = st.selectbox("Şehir", ["—"] + sorted(veri["CITY_GROUPED"].dropna().unique().tolist()))
    package_input = st.selectbox("Paket", ["—"] + sorted(veri["PACKAGE"].dropna().unique().tolist()))
    submit = st.form_submit_button("Tahmin Et")

if submit:
    def safe_float(s):
        try:
            return float(str(s).strip().replace(",", "."))
        except (ValueError, TypeError):
            return np.nan

    yeni = pd.DataFrame({
        "AGE": [safe_float(age_input)],
        "SUBSCRIPTION_YEARS": [safe_float(subs_input)],
        "GENDER": [np.nan if gender_input == "—" else gender_input],
        "CITY_GROUPED": [np.nan if city_input == "—" else city_input],
        "PACKAGE": [np.nan if package_input == "—" else package_input],
    })

    # Egitim doneminden ogrenilen medyanlarla imputasyon.
    yeni[num_cols] = yeni[num_cols].fillna(numeric_medians)

    # Train ile ayni kategori sozlugu ve dummy kolonlarini kullan.
    yeni_enc = encode_categories(yeni).reindex(columns=X.columns, fill_value=0).astype(float)

    sonuclar = []
    for name, mdl in modeller.items():
        Xt = scaler.transform(yeni_enc) if name == "Logistic Regression" else yeni_enc
        prob = mdl.predict_proba(Xt)[:, 1][0]
        sonuclar.append([name, int(prob >= 0.5), round(prob, 3)])

    st.table(pd.DataFrame(sonuclar, columns=["Model", "Tahmin (0/1)", "Churn Olasılığı"]))
