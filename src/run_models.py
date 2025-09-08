import pandas as pd

splits = {'level_1': 'data/level_1-00000-of-00001.parquet', 'level_2': 'data/level_2-00000-of-00001.parquet', 'level_3': 'data/level_3-00000-of-00001.parquet', 'level_4': 'data/level_4-00000-of-00001.parquet'}
df = pd.read_parquet("hf://datasets/ScalingIntelligence/KernelBench/" + splits["level_1"])

def run_all_models():
    print(df.head())

# grab the code from the first column of the dataset for each row
# run that code against a set of tests to see expected results
# capture the the results into a map
# insert the code together with a prompt into different models
# essentially ask the model to trasnlate the pytorch code into JAX code
# compare the results of the model generated code against the expected results
# see if the functionality is the same
# see if the the generated code compiles and runs
# see if there are bugs when the generated code runs
# maybe include iterative prompting to fix bugs
# capture the results of the model generated code into a map
# print out a nice report at the end