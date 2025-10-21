import requests
import hashlib
from typing import Optional, Dict, Any
from .config import get_backend_url, get_api_key, load_config, save_config, encrypt, get_encryption_key

class APIClient:
    """Client for communicating with the backend API"""
    
    def __init__(self):
        self.base_url = get_backend_url()
        self.session = requests.Session()
        self._load_token()
    
    def _load_token(self) -> None:
        """Load stored access token"""
        cfg = load_config()
        token = cfg.get("access_token")
        if token:
            self.session.headers.update({"Authorization": f"Bearer {token}"})
    
    def _save_token(self, token: str) -> None:
        """Save access token to config"""
        cfg = load_config()
        cfg["access_token"] = token
        save_config(cfg)
        self.session.headers.update({"Authorization": f"Bearer {token}"})
    
    def _clear_token(self) -> None:
        """Clear stored access token"""
        cfg = load_config()
        cfg.pop("access_token", None)
        save_config(cfg)
        self.session.headers.pop("Authorization", None)
    
    def is_authenticated(self) -> bool:
        """Check if user is authenticated with a valid token"""
        return "Authorization" in self.session.headers
    
    def _hash_password(self, password: str, username: str) -> str:
        """Optional: Hash password client-side (if backend supports this)"""
        # This is only useful if your backend expects pre-hashed passwords
        salt = username.lower()  # Simple salt using username
        return hashlib.sha256(f"{password}{salt}".encode()).hexdigest()
    
    def login(self, username: str, password: str) -> Dict[str, Any]:
        """
        Login to the backend with username and password
        
        Args:
            username (str): User's username/email
            password (str): User's password
            
        Returns:
            dict: Login response containing token
            
        Raises:
            requests.RequestException: If login fails
        """
        # Send form data to match backend expectations
        form_data = {
            "username": username,
            "password": password
        }
        
        response = self.session.post(
            f"{self.base_url}/auth/login",
            data=form_data,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=30
        )
        
        if not response.ok:
            # Try to extract backend error message
            try:
                error_body = response.json()
                if error_body and "detail" in error_body:
                    detail = error_body["detail"]
                    error_msg = detail if isinstance(detail, str) else "Login failed"
                    raise requests.RequestException(error_msg)
            except (ValueError, KeyError):
                pass
            raise requests.RequestException("Failed to login")
        
        # Extract and save the access token
        token_data = response.json()
        access_token = token_data.get("access_token")
        if access_token:
            self._save_token(access_token)
        
        return token_data
    
    def logout(self) -> None:
        """Clear stored authentication token"""
        self._clear_token()
    
    def generate_code(
        self,
        code: str,
        target_framework: str,
        source_framework: Optional[str] = None
    ) -> str:
        """
        Generate code using the backend API
        
        Args:
            code (str): Source code to translate
            target_framework (str): Target framework name
            source_framework (Optional[str]): Source framework name
            
        Returns:
            str: Generated code
            
        Raises:
            requests.RequestException: If generation fails
        """
        # Check authentication first
        if not self.is_authenticated():
            raise requests.RequestException("Not authenticated. Please login first.")
        
        # Get stored token
        cfg = load_config()
        token = cfg.get("access_token")
        if not token:
            raise requests.RequestException("No access token found. Please login first.")
        
        # Get and encrypt the API key for backend
        api_key = get_api_key()
        if not api_key:
            raise requests.RequestException("No API key configured. Run 'ft init' first.")
        
        # Encrypt API key for secure transmission
        encryption_key = get_encryption_key().decode()
        encrypted_key = encrypt(api_key)
        
        payload = {
            "code": code,
            "target_framework": target_framework,
            "encrypted_api_key": encrypted_key,
            "encryption_key": encryption_key
        }
        if source_framework:
            payload["source_framework"] = source_framework
            
        response = requests.post(
            f"{self.base_url}/generate/",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
            json=payload,
            timeout=120
        )
        
        # Handle authentication errors specifically
        if response.status_code == 401:
            self._clear_token()
            raise requests.RequestException("Authentication failed. Please login again.")
        
        response.raise_for_status()
        return response.json()["generated_code"]

# Global client instance
api_client = APIClient()
