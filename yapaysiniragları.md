!pip install optuna shap

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# --- 1. Veri Setinin Yüklenmesi [cite: 5] ---
# Breast Cancer veri setini kullanıyoruz [cite: 8]
data = load_breast_cancer()
X = data.data
y = data.target

# DataFrame'e dönüştürme [cite: 12]
df = pd.DataFrame(X, columns=data.feature_names)
df['target'] = y

print("1. Veri Seti İlk 5 Satır:")
print(df.head()) # [cite: 13]

# --- 2. Veri Seti Kalite Kontrolleri [cite: 14] ---

# 2.1 Eksik Değer Analizi [cite: 15]
print("\n--- Eksik Değer Kontrolü ---")
print(df.isnull().sum()) # [cite: 16]
# Not: Breast Cancer setinde genelde eksik veri yoktur, varsa fillna ile doldurulmalı[cite: 17].

# 2.3 Veri Tipi İncelemesi [cite: 23]
print("\n--- Veri Tipleri ---")
print(df.dtypes) # [cite: 25]

# 2.2 Aykırı Değer (Outlier) Analizi - Boxplot İncelemesi [cite: 22]
plt.figure(figsize=(15, 8))
sns.boxplot(data=df.iloc[:, :10]) # Sadece ilk 10 özellik okunaklı olsun diye
plt.xticks(rotation=90)
plt.title("İlk 10 Özellik için Boxplot (Aykırı Değer Analizi)")
plt.show() # [cite: 39]

# --- 3. Keşifsel Veri Analizi (EDA) [cite: 26] ---

# 3.1 İstatistiksel Özellikler (Mean, Std, Min, Max vb.) [cite: 27]
print("\n--- İstatistiksel Özet ---")
print(df.describe().T) # [cite: 28, 29, 32]

# 3.2 Korelasyon Matrisi ve Heatmap [cite: 34]
plt.figure(figsize=(12, 10))
corr_matrix = df.corr() # [cite: 35]
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm') # [cite: 36]
plt.title("Korelasyon Matrisi")
plt.show()

# En yüksek korelasyonlu çiftleri bulma (Yorum için gerekli) 
# (Kod karmaşıklaşmasın diye görselden yorumlamanızı öneririm)

# --- 4. Veri Ölçeklendirme (Scaling) [cite: 41] ---
# StandardScaler kullanılması önerilmiş [cite: 43]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X) # [cite: 46]

# --- 5. Veri Setinin Bölünmesi [cite: 47] ---
# Hedef: %70 Train, %10 Val, %20 Test [cite: 48, 49, 50, 51]

# Önce Test'i (%20) ayıralım, geriye %80 kalır.
X_temp, X_test, y_temp, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=42, stratify=y
)

# Kalan %80'lik kısmı Train (%70 genel) ve Validation (%10 genel) olarak böleceğiz.
# Matematiksel olarak: Kalanın %12.5'i validation olursa (0.80 * 0.125 = 0.10) toplamın %10'u olur.
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.125, random_state=42, stratify=y_temp
) # [cite: 52]

print(f"\nVeri Bölünmesi Tamamlandı:")
print(f"Train Seti: {X_train.shape} (Yaklaşık %70)")
print(f"Validation Seti: {X_val.shape} (Yaklaşık %10)")
print(f"Test Seti: {X_test.shape} (Tam %20)")

from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# --- 6. Farklı MLP Modellerinin Tanımlanması ---
# Ödevde belirtilen 5 farklı konfigürasyonu bir sözlükte tutalım
# random_state=42 ve max_iter=1000 (yakınsama sorunu olmasın diye) ekliyoruz.

model_configs = [
    {
        "name": "Model 1 - Basit",
        "params": {"hidden_layer_sizes": (16,), "activation": "relu", "learning_rate_init": 0.001}
    },
    {
        "name": "Model 2 - Orta",
        "params": {"hidden_layer_sizes": (32, 16), "activation": "relu", "learning_rate_init": 0.005}
    },
    {
        "name": "Model 3 - Geniş",
        "params": {"hidden_layer_sizes": (64, 64), "activation": "tanh", "learning_rate_init": 0.001}
    },
    {
        "name": "Model 4 - Derin",
        "params": {"hidden_layer_sizes": (128, 64, 32), "activation": "relu", "learning_rate_init": 0.0005}
    },
    {
        "name": "Model 5 - Düşük LR",
        "params": {"hidden_layer_sizes": (32,), "activation": "relu", "learning_rate_init": 0.0001}
    }
]

results = []
trained_models = {} # Modelleri daha sonra kullanmak üzere saklayalım

print("Modeller Eğitiliyor...\n")

for config in model_configs:
    model_name = config["name"]
    params = config["params"]

    # Modeli oluşturma [cite: 54]
    clf = MLPClassifier(**params, random_state=42, max_iter=2000)

    # Modeli eğitme (Training seti ile) [cite: 49]
    clf.fit(X_train, y_train)

    # Tahmin yapma (Validation seti ile) [cite: 75]
    y_pred = clf.predict(X_val)
    y_proba = clf.predict_proba(X_val)[:, 1] # ROC-AUC için olasılık değeri gerekli

    # 7. Validation Performanslarının Ölçülmesi [cite: 76]
    acc = accuracy_score(y_val, y_pred)
    prec = precision_score(y_val, y_pred, zero_division=0)
    rec = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)
    auc = roc_auc_score(y_val, y_proba)

    # Sonuçları kaydetme
    results.append({
        "Model": model_name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
        "ROC-AUC": auc
    })

    # Eğitilmiş modeli sözlüğe atalım (sonraki adımlar için)
    trained_models[model_name] = clf

# --- Sonuç Tablosu ---
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="F1-Score", ascending=False) # En iyiye göre sırala

print("Validation Seti Performans Karşılaştırması:")
print(results_df.to_string(index=False))

from sklearn.metrics import confusion_matrix, roc_curve, auc

# --- 8. En İyi Modelin Seçilmesi ve Test Edilmesi ---

# Tablodaki en iyi modeli (İlk sıradaki) seçiyoruz
best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print(f"Seçilen En İyi Model: {best_model_name}")

# 8.1 Performans Metrikleri (Test Seti Üzerinde)
y_test_pred = best_model.predict(X_test)
y_test_proba = best_model.predict_proba(X_test)[:, 1]

test_acc = accuracy_score(y_test, y_test_pred)
test_prec = precision_score(y_test, y_test_pred)
test_rec = recall_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred)
test_auc = roc_auc_score(y_test, y_test_proba)

print("\n--- Test Seti Sonuçları ---")
print(f"Accuracy : {test_acc:.4f}")
print(f"Precision: {test_prec:.4f}")
print(f"Recall   : {test_rec:.4f}")
print(f"F1-Score : {test_f1:.4f}")
print(f"ROC-AUC  : {test_auc:.4f}")

# --- Görselleştirmeler ---
plt.figure(figsize=(12, 5))

# [cite_start]8.2 Confusion Matrix [cite: 92]
plt.subplot(1, 2, 1)
cm = confusion_matrix(y_test, y_test_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title(f"Confusion Matrix ({best_model_name})")
plt.xlabel("Tahmin Edilen")
plt.ylabel("Gerçek Değer")

# [cite_start]8.3 ROC Eğrisi [cite: 94]
plt.subplot(1, 2, 2)
fpr, tpr, thresholds = roc_curve(y_test, y_test_proba)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC)')
plt.legend(loc="lower right")

plt.tight_layout()
plt.show()

import optuna
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score

# --- 9. Optuna Study Tanımı ve Eğitim Döngüsü ---

def objective(trial):
    # 9.2 Optuna Arama Aralıkları [cite: 101-107]
    
    # Katman yapısı: İki gizli katmanlı bir yapı önerilmiş [cite: 102]
    n_layers_1 = trial.suggest_int("n_layers_1", 16, 256)
    n_layers_2 = trial.suggest_int("n_layers_2", 8, 128)
    hidden_layers = (n_layers_1, n_layers_2)
    
    learning_rate_init = trial.suggest_float("learning_rate_init", 1e-5, 1e-1, log=True) # [cite: 103]
    alpha = trial.suggest_float("alpha", 1e-6, 1e-2, log=True) # [cite: 104]
    activation = trial.suggest_categorical("activation", ["relu", "tanh"]) # [cite: 105]
    solver = trial.suggest_categorical("solver", ["adam", "sgd"]) # [cite: 106]
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64, 128]) # [cite: 107]

    # Modeli Kurma
    model = MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation=activation,
        solver=solver,
        alpha=alpha,
        batch_size=batch_size,
        learning_rate_init=learning_rate_init,
        random_state=42,
        max_iter=500, # Hızlandırmak için biraz düşürdük, gerekirse artırılabilir
        early_stopping=True # Aşırı öğrenmeyi engellemek ve hızı artırmak için
    )

    # 9.3 Eğitim Döngüsü [cite: 109]
    # Hata yakalama bloğu (Bazen SGD solver yakınsamayabilir)
    try:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        score = f1_score(y_val, y_pred) # Metric: F1-Score [cite: 100]
    except Exception as e:
        return 0.0 # Hata verirse skoru 0 dön

    return score # [cite: 110]

# 9.1 Study Tanımı [cite: 98]
print("Optuna Optimizasyonu Başlıyor (150 Deneme)...")
study = optuna.create_study(direction="maximize") # [cite: 99]
study.optimize(objective, n_trials=150) # 

# 9.4 En İyi Trial'ın Raporlanması [cite: 111]
print("\n--- Optuna Sonuçları ---")
print(f"En İyi F1 Skoru: {study.best_value:.4f}")
print("En İyi Parametreler:")
for key, value in study.best_params.items():
    print(f"  {key}: {value}")

# En iyi modeli daha sonra kullanmak üzere kaydedelim
best_params = study.best_params
# Parametreleri MLP formatına uygun hale getirelim (hidden_layers tuple olmalı)
hidden_layers_opt = (best_params.pop("n_layers_1"), best_params.pop("n_layers_2"))

optuna_model = MLPClassifier(
    hidden_layer_sizes=hidden_layers_opt,
    **best_params,
    random_state=42,
    max_iter=1000
)

optuna_model.fit(X_train, y_train)
print("\nOptuna ile bulunan en iyi model yeniden eğitildi ve 'optuna_model' olarak kaydedildi.")

import shap
import warnings
import matplotlib.pyplot as plt

# Uyarıları kapat 
warnings.filterwarnings("ignore")

# Javascript görselleştirmelerini başlat
shap.initjs()

# --- Hazırlık ---
feature_names = data.feature_names

# KernelExplainer çok yavaştır, bu yüzden eğitim setini özetliyoruz (K-Means ile 50 merkeze indirgiyoruz)
# Bu işlem doğruluğu çok bozmadan hızı 100 kat artırır.
X_train_summary = shap.kmeans(X_train, 50)

# Test setinden rastgele 20 örnek 
# Gerçek projede tüm seti kullanabilirsiniz ama Colab'de uzun sürer.
X_test_sample = X_test[:20]

# --- 10.1 En İyi Manuel Model için SHAP Analizi --- [cite: 116]
print(f"--- 10.1 Analiz: {best_model_name} Modeli ---")

# Explainer oluşturma [cite: 118]
# SHAP KernelExplainer, tahmin fonksiyonunun tek bir değer döndürmesini bekler.
# predict_proba tüm sınıflar için olasılıkları döndürdüğü için, sadece pozitif sınıfın olasılığını alıyoruz.
def predict_proba_positive_manual(X):
    return best_model.predict_proba(X)[:, 1]

explainer_manual = shap.KernelExplainer(predict_proba_positive_manual, X_train_summary)
shap_values_manual = explainer_manual.shap_values(X_test_sample)

# Artık shap_values_manual zaten pozitif sınıf için SHAP değerlerini içeriyor
shap_vals_class1_manual = shap_values_manual

print("\n> Summary Plot (Manuel Model): Özelliklerin genel etkisi")
shap.summary_plot(shap_vals_class1_manual, X_test_sample, feature_names=feature_names) # [cite: 119]

print("\n> Bar Plot (Manuel Model): Özelliklerin ortalama önem sırası")
shap.summary_plot(shap_vals_class1_manual, X_test_sample, feature_names=feature_names, plot_type="bar") # [cite: 120]


# --- 10.2 Optuna Modeli için SHAP Analizi --- [cite: 123]
print("\n--- 10.2 Analiz: Optuna Optimize Model ---")

# Explainer oluşturma
def predict_proba_positive_optuna(X):
    return optuna_model.predict_proba(X)[:, 1]

explainer_optuna = shap.KernelExplainer(predict_proba_positive_optuna, X_train_summary)
shap_values_optuna = explainer_optuna.shap_values(X_test_sample)
# Artık shap_values_optuna zaten pozitif sınıf için SHAP değerlerini içeriyor
shap_vals_class1_optuna = shap_values_optuna

print("\n> Summary Plot (Optuna Model):")
shap.summary_plot(shap_vals_class1_optuna, X_test_sample, feature_names=feature_names) # [cite: 125]

print("\n> Bar Plot (Optuna Model):")
shap.summary_plot(shap_vals_class1_optuna, X_test_sample, feature_names=feature_names, plot_type="bar") # [cite: 126]

# Force Plot (Tek bir örnek için) [cite: 127]
# İlk test örneğinin neden böyle sınıflandırıldığını gösterir
print("\n> Force Plot (İlk Örnek İçin Karar Açıklaması):")
# expected_value da artık tek bir değer olduğu için [1] indekslemeye gerek yok.
shap.force_plot(explainer_optuna.expected_value, shap_vals_class1_optuna[0,:], X_test_sample[0,:], feature_names=feature_names, matplotlib=True)
plt.show()

# Decision Plot [cite: 128]
print("\n> Decision Plot (Karar Yolu):")
# expected_value da artık tek bir değer olduğu için [1] indekslemeye gerek yok.
shap.decision_plot(explainer_optuna.expected_value, shap_vals_class1_optuna, feature_names=list(feature_names))
