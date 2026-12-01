import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# ==============================================================================
# KONFIGURASI GLOBAL
# ==============================================================================
DATA_PATH = "data/Customertravel.csv"
OUTPUT_DIR = "output"          
TARGET_COL = "Target"          
DROP_DUPLICATES = True         
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)
pd.set_option("display.width", 150)
pd.set_option("display.max_columns", 50)


def judul(teks):
    print("\n" + "=" * 70)
    print(teks)
    print("=" * 70)


def simpan_gambar(nama_file):
    """Helper untuk menyimpan gambar tanpa crash jika file sedang dibuka program lain."""
    try:
        plt.savefig(os.path.join(OUTPUT_DIR, nama_file), dpi=120)
    except Exception as e:
        print(f"[INFO] Gambar tidak disimpan ke file (mungkin sedang terbuka di program lain): {e}")


# ==============================================================================
# >>> [COLAB CELL 1: SETUP & LOAD DATASET] <<<
# Penjelasan: Membaca dataset awal dan validasi kolom target binary class
# ==============================================================================
judul("BAB I - DATA COLLECTION")

df = pd.read_csv(DATA_PATH)
print("Jumlah data awal (baris, kolom):", df.shape)
print("\n5 baris pertama:")
print(df.head())
print("\n5 baris terakhir:")
print(df.tail())

# Pastikan kolom target ada. Jika nama berbeda, pakai kolom terakhir.
if TARGET_COL not in df.columns:
    TARGET_COL = df.columns[-1]
    print(f"\n[INFO] Kolom 'Target' tidak ditemukan, memakai kolom terakhir: {TARGET_COL}")

# Validasi syarat: harus binary class (0 dan 1)
n_kelas = df[TARGET_COL].nunique()
print(f"\nJumlah kelas pada target '{TARGET_COL}':", n_kelas)
assert n_kelas == 2, "Target bukan binary class!"


# ==============================================================================
# >>> [COLAB CELL 2: DATA UNDERSTANDING] <<<
# Penjelasan: Mengetahui tipe data, kelengkapan, dan statistik awal
# ==============================================================================
judul("BAB II - DATA UNDERSTANDING")

print("2.1 Nama kolom:")
for col in df.columns:
    print("-", col)

print("\n2.2 Informasi dataset (tipe data & non-null):")
df.info()

print("\n2.3 Statistik deskriptif:")
print(df.describe(include="all"))

print("\n2.4 Nilai unik setiap kolom:")
for col in df.columns:
    print(f"\nKolom: {col}")
    print("Jumlah nilai unik:", df[col].nunique())
    print("Nilai unik:", df[col].unique()[:20])


# ==============================================================================
# >>> [COLAB CELL 3: DATA PROCESSING - PEMBERSIHAN AWAL & DATA DUPLIKAT] <<<
# TOPIK 1: DATA PROCESSING (Missing Value & Validasi Data)
# TOPIK 2: DATA DUPLIKAT (Pengecekan & Penghapusan Duplikat)
# ==============================================================================
judul("BAB III - DATA PREPROCESSING & DATA DUPLIKAT")

# ---- 3.1 [DATA PROCESSING] Pemeriksaan & Imputasi Missing Value ----
print("3.1 Pemeriksaan missing value")
missing = df.isnull().sum()
missing_table = pd.DataFrame({
    "Jumlah Missing": missing,
    "Persentase (%)": (missing / len(df)) * 100,
})
print(missing_table)

if missing.sum() > 0:
    for col in df.columns:
        if df[col].isnull().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])
    print("\nTotal missing value setelah imputasi:", df.isnull().sum().sum())
else:
    print("\nTidak ada missing value, tidak perlu imputasi.")

# ---- 3.2 [DATA PROCESSING] Pemeriksaan Nilai Tidak Valid ----
print("\n3.2 Pemeriksaan nilai tidak valid")
if "Age" in df.columns:
    print("Jumlah Age <= 0 :", (df["Age"] <= 0).sum())
    print("Rentang Age     :", df["Age"].min(), "-", df["Age"].max())

# ---- 3.3 [DATA DUPLIKAT] Pemeriksaan & Penghapusan Data Duplikat ----
# Alasan presentasi: Menghapus baris identik agar model tidak overfit dan bias
print("\n3.3 Pemeriksaan data duplikat")
n_dup = df.duplicated().sum()
print("Jumlah baris duplikat:", n_dup)
if DROP_DUPLICATES and n_dup > 0:
    df = df.drop_duplicates().reset_index(drop=True)
    print("Duplikat dihapus. Ukuran dataset sekarang:", df.shape)
else:
    print("Tidak ada duplikat yang dihapus.")


# ==============================================================================
# >>> [COLAB CELL 4: DISTRIBUSI TIAP VARIABEL (EDA & TARGET)] <<<
# TOPIK 3: DISTRIBUSI TIAP VARIABEL (Target & Seluruh Fitur)
# ==============================================================================
judul("BAB IV - DISTRIBUSI TIAP VARIABEL (EXPLORATORY DATA ANALYSIS)")

# ---- 4.1 Distribusi Variabel Target ----
# Alasan presentasi: Membuktikan adanya imbalanced data pada target (churn vs tidak churn)
print("4.1 Distribusi Variabel Target:")
print(df[TARGET_COL].value_counts())
print("\nProporsi Target (%):")
print((df[TARGET_COL].value_counts(normalize=True) * 100).round(2))

# Visualisasi Target
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x=TARGET_COL, palette=["#4C72B0", "#DD8452"])
plt.title("Distribusi Variabel Target (0: No Churn, 1: Churn)")
plt.xlabel("Target")
plt.ylabel("Jumlah Pelanggan")
simpan_gambar("4_1_target_distribution.png")
plt.show()

# ---- 4.2 Histogram Distribusi Tiap Variabel ----
# Alasan presentasi: Memperlihatkan bentuk sebaran data tiap fitur numerik
df.hist(figsize=(15, 12), bins=20, edgecolor="black")
plt.suptitle("Distribusi Variabel Dataset Tour & Travels Churn", fontsize=16)
plt.tight_layout()
simpan_gambar("4_1_histogram.png")
plt.show()

# ---- 4.3 Correlation Matrix ----
# Alasan presentasi: Mengukur hubungan linier antar fitur
plt.figure(figsize=(10, 8))
sns.heatmap(df.select_dtypes(include=[np.number]).corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Matrix Dataset")
plt.tight_layout()
simpan_gambar("4_2_correlation.png")
plt.show()

# ---- 4.4 Boxplot Distribusi Fitur & Deteksi Outlier ----
# Alasan presentasi: Melihat persebaran kuartil dan outlier pada variabel
plt.figure(figsize=(14, 7))
sns.boxplot(data=df.select_dtypes(include=[np.number]).drop(columns=[TARGET_COL], errors="ignore"))
plt.title("Boxplot Variabel Dataset Tour & Travels Churn")
plt.xticks(rotation=45)
plt.tight_layout()
simpan_gambar("4_3_boxplot.png")
plt.show()

# ---- 4.5 Deteksi Outlier dengan IQR ----
print("Deteksi outlier (metode IQR) pada kolom non-biner:")
for col in df.drop(columns=[TARGET_COL]).columns:
    if pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > 5:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        n_out = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
        print(f"- {col}: {n_out} outlier")
print("Catatan: Outlier tidak dihapus karena merefleksikan variasi data riil.")


# ==============================================================================
# >>> [COLAB CELL 5: DATA PROCESSING - ENCODING KATEGORIKAL] <<<
# TOPIK 1: DATA PROCESSING (Ordinal, Binary, One-Hot Encoding)
# ==============================================================================
judul("BAB V - DATA PROCESSING: ENCODING DATA KATEGORIKAL")

fitur_kategorikal = df.drop(columns=[TARGET_COL]).select_dtypes(include=["object", "category"]).columns.tolist()
print("Kolom kategorikal yang perlu di-encode:", fitur_kategorikal)

# a) Kolom ordinal (memiliki tingkatan hierarki) -> Mapping manual terurut
urutan_income = {"Low Income": 0, "Middle Income": 1, "High Income": 2}
if "AnnualIncomeClass" in df.columns:
    df["AnnualIncomeClass"] = df["AnnualIncomeClass"].map(urutan_income)
    fitur_kategorikal.remove("AnnualIncomeClass")

# b) Kolom biner (Yes/No) -> 1/0
for col in fitur_kategorikal.copy():
    nilai = set(df[col].dropna().unique())
    if nilai <= {"Yes", "No"}:
        df[col] = df[col].map({"Yes": 1, "No": 0})
        fitur_kategorikal.remove(col)

# c) Kolom nominal (>2 kategori tanpa urutan) -> One-Hot Encoding
if fitur_kategorikal:
    df = pd.get_dummies(df, columns=fitur_kategorikal, drop_first=False, dtype=int)

# Pastikan target bertipe integer 0/1
if not pd.api.types.is_numeric_dtype(df[TARGET_COL]):
    df[TARGET_COL] = df[TARGET_COL].map({"Yes": 1, "No": 0})
df[TARGET_COL] = df[TARGET_COL].astype(int)

print("Kolom setelah encoding:", df.columns.tolist())
print("\nTipe data setelah encoding:")
print(df.dtypes)

print("\n5 baris pertama setelah encoding:")
print(df.head())


# ==============================================================================
# >>> [COLAB CELL 6: DATA PROCESSING - SPLIT & STANDARDISASI] <<<
# TOPIK 1: DATA PROCESSING (Feature-Target Split, Train-Test Split, Scaling)
# ==============================================================================
judul("BAB VI - DATA PROCESSING: PEMBAGIAN DATA & STANDARDISASI")

# 6.1 Pemisahan Fitur (X) dan Target (y)
X = df.drop(TARGET_COL, axis=1)
y = df[TARGET_COL]
print("Ukuran X:", X.shape, "| Ukuran y:", y.shape)

# 6.2 Train-Test Split (80% Train, 20% Test)
# stratify=y menjaga proporsi kelas target tetap sama di train dan test
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)
print("Data training:", X_train.shape)
print("Data testing :", X_test.shape)
print("\nProporsi kelas data training (%):")
print((y_train.value_counts(normalize=True) * 100).round(2))
print("\nProporsi kelas data testing (%):")
print((y_test.value_counts(normalize=True) * 100).round(2))

# 6.3 Standardisasi Data (StandardScaler)
# Catatan penting presentasi: fit HANYA pada X_train untuk mencegah Data Leakage!
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns, index=X_test.index)

print("\nRata-rata data training setelah scaling (mendekati 0):")
print(X_train_scaled.mean().round(3))
print("\nStandar deviasi data training setelah scaling (mendekati 1):")
print(X_train_scaled.std().round(3))


# ==============================================================================
# >>> [COLAB CELL 7: SMOTE TERKAIT DATA VARIABEL TARGET] <<<
# TOPIK 4: SMOTE TERKAIT DATA VARIABEL TARGET (Handling Imbalanced Data)
# ==============================================================================
judul("BAB VII - PENANGANAN CLASS IMBALANCE DENGAN SMOTE")

# Catatan penting presentasi:
# SMOTE disintesis HANYA pada data training agar data testing tetap merefleksikan dunia nyata!
smote = SMOTE(random_state=RANDOM_STATE)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

print("Distribusi Target SEBELUM SMOTE (Data Train):")
print(y_train.value_counts())
print("\nDistribusi Target SESUDAH SMOTE (Data Train):")
print(y_train_smote.value_counts())

# Visualisasi perbandingan distribusi target sebelum vs sesudah SMOTE
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
y_train.value_counts().sort_index().plot(kind="bar", ax=ax[0], color=["#4C72B0", "#DD8452"])
ax[0].set_title("Target Sebelum SMOTE (Data Training)")
ax[0].set_xlabel("Kelas Target (0: No Churn, 1: Churn)")
ax[0].set_ylabel("Jumlah")

y_train_smote.value_counts().sort_index().plot(kind="bar", ax=ax[1], color=["#4C72B0", "#DD8452"])
ax[1].set_title("Target Sesudah SMOTE (Data Training)")
ax[1].set_xlabel("Kelas Target (0: No Churn, 1: Churn)")
ax[1].set_ylabel("Jumlah")

for a in ax:
    a.tick_params(axis="x", rotation=0)

plt.tight_layout()
simpan_gambar("7_smote.png")
plt.show()


# ==============================================================================
# >>> [COLAB CELL 8: PENYIMPANAN HASIL PIPELINE] <<<
# ==============================================================================
judul("BAB VIII - PENYIMPANAN HASIL PIPELINE")

train_final = X_train_smote.copy()
train_final[TARGET_COL] = y_train_smote.values
test_final = X_test_scaled.copy()
test_final[TARGET_COL] = y_test.values

try:
    train_final.to_csv(os.path.join(OUTPUT_DIR, "train_siap_analisis.csv"), index=False)
    test_final.to_csv(os.path.join(OUTPUT_DIR, "test_siap_analisis.csv"), index=False)
    print("Tersimpan di folder:", OUTPUT_DIR)
    print("- train_siap_analisis.csv", train_final.shape)
    print("- test_siap_analisis.csv ", test_final.shape)
except Exception as e:
    print("[INFO] Lewati simpan file dataset pipeline:", e)

judul("RINGKASAN ALUR PIPELINE UNTUK PRESENTASI")
print("1. Data Collection     : Membaca dataset CSV & memastikan target binary class")
print("2. Data Understanding  : Cek info dataset, tipe data, dan statistik deskriptif")
print("3. Preprocessing Data  : Cek missing value, validasi nilai, & HAPUS DUPLIKAT")
print("4. Distribusi Variabel : Analisis distribusi target & visualisasi histogram/boxplot")
print("5. Feature Processing  : Encoding kategorikal (ordinal, binary, one-hot)")
print("6. Split & Scale       : Split 80:20 (stratify) & StandardScaler (fit train)")
print("7. SMOTE Target        : Menyeimbangkan proporsi kelas minoritas pada data train")
print("8. Output Ready        : Dataset bersih dan terstandardisasi siap untuk pemodelan")
