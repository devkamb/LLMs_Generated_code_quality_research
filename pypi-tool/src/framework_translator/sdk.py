"""
Python SDK for Framework Translator

This module provides programmatic access to the Framework Translator functionality,
allowing users to integrate translation capabilities directly into their Python code.

Set your OpenAI API key as an environment variable:
    export OPENAI_API_KEY="your-api-key-here"
"""

from typing import Optional
from .config import get_api_key, is_logged_in_session, set_session_logged_in
from .model import translate_code
from .framework import registry, Framework
from .api_client import api_client
import requests


def is_authenticated() -> bool:
    """
    Check if an API key is configured via environment variable or config.
    
    Returns:
        bool: True if API key is configured, False otherwise
    """
    return get_api_key() is not None


def is_logged_in() -> bool:
    """
    Check if user is logged into the backend service for this session.
    
    Returns:
        bool: True if logged in, False otherwise
    """
    return is_logged_in_session()


def login() -> bool:
    """
    Login to the backend service using stored API key.
    
    Returns:
        bool: True if login successful, False otherwise
        
    Raises:
        RuntimeError: If API key is not configured
    """
    if not is_authenticated():
        raise RuntimeError("OpenAI API key not configured. Set OPENAI_API_KEY environment variable or run 'ft init' first.")
    
    try:
        api_key = get_api_key()
        api_client.login(api_key)
        set_session_logged_in(True)
        return True
    except requests.RequestException:
        return False


def login(username: str, password: str) -> bool:
    """
    Login to the backend service using username and password.
    
    Args:
        username (str): User's username/email
        password (str): User's password
    
    Returns:
        bool: True if login successful, False otherwise
    """
    try:
        api_client.login(username, password)
        set_session_logged_in(True)
        return True
    except requests.RequestException:
        return False


def translate(
    code: str,
    target_framework: str,
    source_framework: Optional[str] = None
) -> str:
    """
    Translate code from one framework to another.
    
    Args:
        code (str): The source code to translate
        target_framework (str): Name of the target framework (e.g., 'pytorch', 'tensorflow')
        source_framework (Optional[str]): Name of the source framework (if None, model will infer)
        
    Returns:
        str: The translated code
        
    Raises:
        RuntimeError: If API key is not configured or user is not logged in
        ValueError: If target framework is not supported
        Exception: If translation fails
    """
    if not is_authenticated():
        raise RuntimeError("OpenAI API key not configured. Set OPENAI_API_KEY environment variable or run 'ft init' first.")
    
    if not is_logged_in():
        raise RuntimeError("Not logged in. Run 'ft login' or call login() first.")
    
    # Get framework instance to validate
    target_framework_obj = registry.get_framework_by_name(target_framework)
    if not target_framework_obj:
        supported = registry.get_supported_frameworks("ml")
        raise ValueError(f"Unsupported target framework: {target_framework}. Supported: {supported}")
    
    # Use backend API instead of direct translation
    return api_client.translate_code(
        code=code,
        target_framework=target_framework,
        source_framework=source_framework
    )


def get_supported_frameworks(group: Optional[str] = None) -> list[str]:
    """
    Get list of supported frameworks.
    
    Args:
        group (Optional[str]): Framework group to filter by (e.g., 'ml')
        
    Returns:
        list[str]: List of supported framework names
    """
    if group:
        return registry.get_supported_frameworks(group)
    else:
        # Return all frameworks
        all_frameworks = []
        for group_name in registry.get_supported_groups("python"):  # Assuming python for now
            all_frameworks.extend(registry.get_supported_frameworks(group_name))
        return sorted(list(set(all_frameworks)))


def get_supported_groups() -> list[str]:
    """
    Get list of supported framework groups.
    
    Returns:
        list[str]: List of supported groups
    """
    return registry.get_supported_groups("python")  # Assuming python for now


def get_supported_languages() -> list[str]:
    """
    Get list of supported programming languages.
    
    Returns:
        list[str]: List of supported languages
    """
    return registry.get_supported_languages()


def get_framework_info(framework_name: str) -> dict:
    """
    Get information about a specific framework.
    
    Args:
        framework_name (str): Name of the framework
        
    Returns:
        dict: Framework information including name, language, group, model, and reasoning level
        
    Raises:
        ValueError: If framework is not found
    """
    framework = registry.get_framework_by_name(framework_name)
    if not framework:
        raise ValueError(f"Framework '{framework_name}' not found")
    
    return {
        "name": framework.name,
        "language": framework.language,
        "group": framework.group,
        "model": framework.get_model(),
        "reasoning_level": framework.get_reasoning_level()
    }