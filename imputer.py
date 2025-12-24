from sklearn.impute import SimpleImputer
import numpy as np

Arr = np.array([[5, 3, 2, 2], [3, np.nan, 1, 9], [5, 2, 7, np.nan]])
imputer = SimpleImputer(strategy='mean')
imp = imputer.fit_transform(Arr)
print(imp)