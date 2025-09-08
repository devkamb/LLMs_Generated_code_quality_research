import pandas as pd

splits = {'level_1': 'data/level_1-00000-of-00001.parquet', 'level_2': 'data/level_2-00000-of-00001.parquet', 'level_3': 'data/level_3-00000-of-00001.parquet', 'level_4': 'data/level_4-00000-of-00001.parquet'}
df = pd.read_parquet("hf://datasets/ScalingIntelligence/KernelBench/" + splits["level_1"])

def run_all_models():
    print(df.head())