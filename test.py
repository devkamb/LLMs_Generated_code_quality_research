import pandas as pd

df = pd.read_parquet("level_1-00000-of-00001.parquet")
print(df.columns)
print(df.head(3))