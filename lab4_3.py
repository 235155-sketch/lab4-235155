import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import zscore

df = pd.DataFrame({
    "Hour": list(range(1, 16)),
    "Temperature": [22, 23, np.nan, np.nan, np.nan, 25, 26, 58, 24, 23, 22, 21, 23, 24, 25]
})

raw_series = df["Temperature"].dropna()
print("Stats BEFORE cleaning:")
print(df["Temperature"].describe())
print("Mean:", raw_series.mean())
print("Std:", raw_series.std())
print("Skewness:", stats.skew(raw_series))
print("Kurtosis:", stats.kurtosis(raw_series))

temp_raw = df["Temperature"].copy()
temp_interp = df["Temperature"].interpolate(method="linear")
print("After interpolation, missing values:", temp_interp.isnull().sum())

temp_z = np.abs(zscore(temp_interp))
outlier_mask = temp_z > 2
median_val = temp_interp.median()

for idx in df.index[outlier_mask]:
    print(f"Z-score(>2) outlier detected at Hour: {df.loc[idx, 'Hour']} (value: {temp_interp.loc[idx]})")

print("Replaced with column median:", median_val)

temp_clean = temp_interp.copy()
temp_clean[outlier_mask] = median_val
temp_clean_zscore = zscore(temp_clean)

result_df = pd.DataFrame({
    "Hour": df["Hour"],
    "Temp_raw": temp_raw,
    "Temp_clean": temp_clean,
    "Temp_Zscore": temp_clean_zscore
})

print("Before/After comparison:")
print(result_df)

print("Stats AFTER cleaning:")
print("Mean:", temp_clean.mean())
print("Std:", temp_clean.std())