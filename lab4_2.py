import numpy as np
import pandas as pd
from scipy.stats import zscore

df = pd.DataFrame({
    "Day": list(range(1, 11)),
    "Revenue": [45, 52, np.nan, 48, 390, 55, np.nan, 50, 47, 53]
})

print("Missing values in Revenue:", df["Revenue"].isnull().sum())

df["Revenue"] = df["Revenue"].fillna(df["Revenue"].median())
print("After median fill:")
print(df)

min_val = df["Revenue"].min()
max_val = df["Revenue"].max()
df["Revenue_MinMax"] = (df["Revenue"] - min_val) / (max_val - min_val)
df["Revenue_Zscore"] = zscore(df["Revenue"])

q1 = df["Revenue"].quantile(0.25)
q3 = df["Revenue"].quantile(0.75)
iqr = q3 - q1
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

df["Outlier"] = (df["Revenue"] < lower_bound) | (df["Revenue"] > upper_bound)

outlier_days = df.loc[df["Outlier"], "Day"].tolist()
print("IQR outliers detected on day(s):", outlier_days)

print(df[["Day", "Revenue", "Revenue_MinMax", "Revenue_Zscore", "Outlier"]])