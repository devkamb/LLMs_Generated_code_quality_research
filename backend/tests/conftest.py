# Ensure imports like `from src.prompt_utils import ...` work when running pytest from repo root
import sys, os
tests_dir = os.path.dirname(__file__)
backend_dir = os.path.abspath(os.path.join(tests_dir, ".."))
if backend_dir not in sys.path:
    sys.path.append(backend_dir)
