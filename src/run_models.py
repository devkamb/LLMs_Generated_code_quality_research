import pandas as pd
from ai_models import MODEL_REGISTRY, get_model

def initialize_dataframe():
    splits = {'level_1': 'data/level_1-00000-of-00001.parquet', 'level_2': 'data/level_2-00000-of-00001.parquet', 'level_3': 'data/level_3-00000-of-00001.parquet', 'level_4': 'data/level_4-00000-of-00001.parquet'}
    df = pd.read_parquet("hf://datasets/ScalingIntelligence/KernelBench/" + splits["level_1"])
    # sort the rows in the dataframe by the name column numerically. Each name column begins with a number followed by an underscore. Use that number to indicate row's position wthin the dataset
    df = df.sort_values(by="name", key=lambda x: x.str.extract(r'(\d+)_')[0].astype(int))
    print(df.head())
    return df

def run_all_models():
    df = initialize_dataframe()
    for model_name in MODEL_REGISTRY.keys():
        run_model(model_name, df)

def run_model(model_name: str, df: pd.DataFrame):
    # grab the code from the first column of the dataset for the first 20 rows
    code_samples = df.iloc[:20, 0].tolist()
    print(code_samples[:5])