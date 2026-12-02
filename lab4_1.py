import numpy as np
import pandas as pd
from scipy import stats

scores = pd.Series([72, 65, 88, np.nan, 54, 91, 76, np.nan, 83, 69])

print(scores.describe())

clean_scores = scores.dropna()
print("Skewness:", stats.skew(clean_scores))
print("Kurtosis:", stats.kurtosis(clean_scores))

print("Missing values:", scores.isnull().sum())

filled_scores = scores.fillna(scores.mean())
print("Filled scores:")
print(filled_scores)