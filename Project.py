import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge # Ridge, aşırı öğrenmeyi (overfitting) engelleyen gelişmiş bir lineer modeldir
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Veriyi Yükle
df = pd.read_csv('ds_salaries.csv')

# 2. AYKIRI DEĞERLERİ TEMİZLE (Outlier Removal)
# Maaşların %95'lik diliminden fazlasını (çok yüksek uç örnekleri) çıkaralım
upper_limit = df['salary_in_usd'].quantile(0.95)
df = df[df['salary_in_usd'] < upper_limit]

# 3. LOKASYONLARI GRUPLA
# En çok veri olan 5 ülkeyi tut, diğerlerini 'Other' yap
top_countries = df['company_location'].value_counts().nlargest(5).index
df['location_grouped'] = df['company_location'].apply(lambda x: x if x in top_countries else 'Other')

# 4. UNVANLARI GRUPLA
# En popüler 10 unvanı tut, diğerlerini 'Other' yap
top_titles = df['job_title'].value_counts().nlargest(10).index
df['title_grouped'] = df['job_title'].apply(lambda x: x if x in top_titles else 'Other')

# 5. MODEL İÇİN ÖZELLİKLERİ SEÇ
# work_year (yıl) bilgisini de kullanıyoruz çünkü her yıl maaşlar artıyor
features = ['work_year', 'experience_level', 'job_category', 'title_grouped',
            'location_grouped', 'work_setting', 'company_size']
X = df[features]
y = np.log1p(df['salary_in_usd']) # LOG Dönüşümü: Tahmini kolaylaştırır

# 6. Encoding
X_encoded = pd.get_dummies(X, drop_first=True)

# 7. Eğitim ve Test
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

# 8. Gelişmiş Lineer Regresyon (Ridge)
# Ridge, çok fazla sütun olduğunda modelin sapıtmasını engeller.
model = Ridge(alpha=1.0)
model.fit(X_train, y_train)

# 9. Tahmin ve Logaritmayı Geri Çevirme
y_pred_log = model.predict(X_test)
y_test_real = np.expm1(y_test) # Logaritmayı gerçek dolar değerine geri çevir
y_pred_real = np.expm1(y_pred_log)

print(f"--- Üst Seviye Model Sonuçları ---")
print(f"Yeni Başarı Oranı (R2): {r2_score(y_test, y_pred_log):.2f}")
print(f"Yeni Ortalama Hata (MAE): ${mean_absolute_error(y_test_real, y_pred_real):,.2f}")

# 10. Hata Dağılım Grafiği
plt.figure(figsize=(10,6))
sns.histplot(y_test_real - y_pred_real, kde=True, color='purple')
plt.title('Tahmin Hatalarının Dağılımı (Hata Ne Kadar Sıfıra Yakınsa O Kadar İyi)')
plt.show()
