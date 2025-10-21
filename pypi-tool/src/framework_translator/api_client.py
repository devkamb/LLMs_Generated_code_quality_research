import requests
from typing import Optional, Dict, Any
from .config import get_backend_url, get_api_key

class APIClient:
    """Client for communicating with the backend API"""
    
    def __init__(self):
        self.base_url = get_backend_url()
        self.session = requests.Session()
    
    def login(self, username: str, password: str) -> Dict[str, Any]:
        """
        Login to the backend with username and password
        
        Args:
            username (str): User's username/email
            password (str): User's password
            
        Returns:
            dict: Login response
            
        Raises:
            requests.RequestException: If login fails
        """
        response = self.session.post(
            f"{self.base_url}/auth/login",
            json={"username": username, "password": password},
            timeout=30
        )
        response.raise_for_status()
        return response.json()
    
    def translate_code(
        self,
        code: str,
        target_framework: str,
        source_framework: Optional[str] = None
    ) -> str:
        """
        Translate code using the backend API
        
        Args:
            code (str): Source code to translate
            target_framework (str): Target framework name
            source_framework (Optional[str]): Source framework name
            
        Returns:
            str: Translated code
            
        Raises:
            requests.RequestException: If translation fails
        """
        payload = {
            "code": code,
            "target_framework": target_framework
        }
        if source_framework:
            payload["source_framework"] = source_framework
            
        response = self.session.post(
            f"{self.base_url}/translate",
            json=payload,
            timeout=120  # Translation might take longer
        )
        response.raise_for_status()
        return response.json()["translated_code"]

# Global client instance
api_client = APIClient()
