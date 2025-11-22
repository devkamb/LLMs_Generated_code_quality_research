# src/runcode.py

import subprocess
import time
import json
import os
import sys
from typing import Dict


def run_code(file_path: str) -> Dict:
    """
    Execute the given Python file in a subprocess and return a result dict
    with status, stdout, stderr, and runtime.
    """
    start = time.time()
    try:
        result = subprocess.run(
            [sys.executable, file_path],  # use same Python as this script
            capture_output=True,
            text=True,
            timeout=10,
        )
        status = "success" if result.returncode == 0 else "error"
        output = result.stdout.strip()
        error = result.stderr.strip()
    except subprocess.TimeoutExpired:
        status, output, error = "timeout", "", "Execution timed out."
    except Exception as e:
        status, output, error = "crash", "", str(e)

    end = time.time()
    return {
        "file": os.path.basename(file_path),
        "status": status,
        "output": output,
        "error": error,
        "runtime": round(end - start, 3),
    }


if __name__ == "__main__":
    # quick manual test
    if len(sys.argv) < 2:
        print("Usage: python -m src.runcode path/to/file.py")
        sys.exit(1)
    res = run_code(sys.argv[1])
    print(json.dumps(res, indent=2))