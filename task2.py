import pandas as pd
from sklearn.impute import SimpleImputer, KNNImputer

data = {
    'Color': ['Red', 'Blue', 'Green', 'Blue', None, 'Red'],
    'Value': [10, 20, None, 40, 50, None]
}
df = pd.DataFrame(data)
print("Original DataFrame:\n", df)


categorical_col = 'Color'
encoded = pd.get_dummies(df[categorical_col], prefix=categorical_col)


col_index = df.columns.get_loc(categorical_col)
df = df.drop(columns=[categorical_col])
for i, col in enumerate(encoded.columns):
    df.insert(col_index + i, col, encoded[col])

print("\nDataFrame after Encoding:\n", df)


missing_percent = df.isnull().mean() * 100
print("\nMissing Values Percentage:\n", missing_percent)



for col in df.columns:
    if df[col].isnull().sum() > 0:
        if missing_percent[col] < 20:
            imputer = SimpleImputer(strategy='mean')
        else:
            imputer = KNNImputer(n_neighbors=2)
        
        df[col] = imputer.fit_transform(df[[col]])

print("\nFinal DataFrame after Imputation:\n", df)
