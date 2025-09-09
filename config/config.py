import os

DATASET_CONFIG = {
    'dataset_name': 'ScalingIntelligence/KernelBench',
    'splits': {
        'level_1': 'data/level_1-00000-of-00001.parquet',
        'level_2': 'data/level_2-00000-of-00001.parquet', 
        'level_3': 'data/level_3-00000-of-00001.parquet',
        'level_4': 'data/level_4-00000-of-00001.parquet'
    },
    'sample_start': 61,
    'sample_end': 80,
    'target_level': 'level_1'
}

MODEL_CONFIG = {
    'model': ['gpt-4o-mini'],
    'api_key': os.getenv('OPENAI_API_KEY'),
    'temperature': 0.1,
    'max_retries': 3,
    'retry_delay': 1.0
}


def validate_config():
    if not MODEL_CONFIG['api_key']:
        raise ValueError ("OpenAI API key not found. Set OPENAI_API_KEY env variable")
    
    if DATASET_CONFIG['sample_start'] < 0 or DATASET_CONFIG['sample_end'] < DATASET_CONFIG['sample_start']:
        raise ValueError("Invalid sample range specified.")
    
if __name__ == "__main__":
    validate_config()
    print("Configuration validated successfully!")
