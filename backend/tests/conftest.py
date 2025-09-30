"""
Configuration file for pytest tests.
"""

import sys
import os
import pytest
from unittest.mock import MagicMock

# Add the src directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../src'))

@pytest.fixture
def mock_openai_client():
    """Mock OpenAI client for testing AI models without API calls."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.output_text = "Mock AI response"
    mock_client.responses.create.return_value = mock_response
    return mock_client

@pytest.fixture
def sample_dataframe():
    """Sample dataframe for testing run_models functionality."""
    import pandas as pd
    return pd.DataFrame({
        'problem_id': [1, 2, 3],
        'code': ['def test(): return 1', 'def test(): return 2', 'def test(): return 3'],
        'framework': ['pytorch', 'jax', 'sklearn']
    })

@pytest.fixture
def mock_gcs_client():
    """Mock Google Cloud Storage client."""
    return MagicMock()
