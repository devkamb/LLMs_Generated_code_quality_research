"""Tests for core AI models functionality."""

import pytest
from unittest.mock import Mock, patch
from core.ai_models import (
    BaseAIModel,
    OpenAI_GPT_5,
    OpenAI_GPT_5_mini,
    OpenAI_o1,
    OpenAI_o3,
    OpenAI_o4_mini,
    MODEL_REGISTRY,
    get_model
)


class TestBaseAIModel:
    """Test the base AI model abstract class."""
    
    def test_init(self):
        """Test BaseAIModel initialization sets name correctly."""
        model = BaseAIModel("test-model")
        assert model.name == "test-model"
    
    def test_generate_not_implemented(self):
        """Test BaseAIModel generate method raises NotImplementedError."""
        model = BaseAIModel("test-model")
        with pytest.raises(NotImplementedError, match="Subclasses must implement generate"):
            model.generate("test prompt")


class TestOpenAIModels:
    """Test OpenAI model implementations."""
    
    @patch('core.ai_models.OpenAI')
    def test_gpt5_generate(self, mock_openai_class):
        """Test GPT-5 model generates response correctly."""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.output_text = "Generated response"
        mock_client.responses.create.return_value = mock_response
        mock_openai_class.return_value = mock_client
        
        model = OpenAI_GPT_5()
        result = model.generate("test prompt", reasoning_level="high")
        
        assert result == "Generated response"
        assert model.name == "openai-gpt-5"
        mock_client.responses.create.assert_called_once_with(
            model="gpt-5",
            reasoning={"effort": "high"},
            input="test prompt"
        )
    
    @patch('core.ai_models.OpenAI')
    def test_gpt5_mini_generate(self, mock_openai_class):
        """Test GPT-5 Mini model generates response correctly."""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.output_text = "Mini response"
        mock_client.responses.create.return_value = mock_response
        mock_openai_class.return_value = mock_client
        
        model = OpenAI_GPT_5_mini()
        result = model.generate("test prompt")
        
        assert result == "Mini response"
        assert model.name == "openai-gpt-5-mini"
        mock_client.responses.create.assert_called_once_with(
            model="gpt-5-mini",
            reasoning={"effort": "low"},
            input="test prompt"
        )
    
    @patch('core.ai_models.OpenAI')
    def test_o1_generate(self, mock_openai_class):
        """Test O1 model generates response correctly."""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.output_text = "O1 response"
        mock_client.responses.create.return_value = mock_response
        mock_openai_class.return_value = mock_client
        
        model = OpenAI_o1()
        result = model.generate("test prompt", reasoning_level="medium")
        
        assert result == "O1 response"
        assert model.name == "openai-o1"
        mock_client.responses.create.assert_called_once_with(
            model="o1",
            reasoning={"effort": "medium"},
            input="test prompt"
        )
    
    @patch('core.ai_models.OpenAI')
    def test_o3_generate(self, mock_openai_class):
        """Test O3 model generates response correctly."""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.output_text = "O3 response"
        mock_client.responses.create.return_value = mock_response
        mock_openai_class.return_value = mock_client
        
        model = OpenAI_o3()
        result = model.generate("test prompt")
        
        assert result == "O3 response"
        assert model.name == "openai-o3"
    
    @patch('core.ai_models.OpenAI')
    def test_o4_mini_generate(self, mock_openai_class):
        """Test O4 Mini model generates response correctly."""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.output_text = "O4 Mini response"
        mock_client.responses.create.return_value = mock_response
        mock_openai_class.return_value = mock_client
        
        model = OpenAI_o4_mini()
        result = model.generate("test prompt", custom_param="value")
        
        assert result == "O4 Mini response"
        assert model.name == "openai-o4-mini"
        mock_client.responses.create.assert_called_once_with(
            model="o4-mini",
            reasoning={"effort": "low"},
            input="test prompt"
        )


class TestModelRegistry:
    """Test model registry and factory functionality."""
    
    def test_model_registry_contains_all_models(self):
        """Test MODEL_REGISTRY contains all expected model classes."""
        expected_models = {
            "openai-gpt-5": OpenAI_GPT_5,
            "openai-gpt-5-mini": OpenAI_GPT_5_mini,
            "openai-o1": OpenAI_o1,
            "openai-o3": OpenAI_o3,
            "openai-o4-mini": OpenAI_o4_mini,
        }
        assert MODEL_REGISTRY == expected_models
    
    def test_get_model_success(self):
        """Test get_model returns correct model instance."""
        model = get_model("openai-gpt-5")
        assert isinstance(model, OpenAI_GPT_5)
        assert model.name == "openai-gpt-5"
    
    def test_get_model_invalid_name(self):
        """Test get_model raises ValueError for invalid model name."""
        with pytest.raises(ValueError, match="Model 'invalid-model' not found in registry"):
            get_model("invalid-model")
    
    def test_get_model_all_registry_models(self):
        """Test get_model works for all models in registry."""
        for model_name, model_class in MODEL_REGISTRY.items():
            model = get_model(model_name)
            assert isinstance(model, model_class)
            assert model.name == model_name
