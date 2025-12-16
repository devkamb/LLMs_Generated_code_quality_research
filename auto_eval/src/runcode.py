# src/runcode.py
import subprocess
import time
import json
import os
import sys


def run_code(file_path: str):
    """
    Execute a Python file inside the SAME venv interpreter.
    Measure runtime, capture stdout/stderr, enforce timeout.
    """

    start = time.time()

    try:
        result = subprocess.run(
            [sys.executable, file_path],
            capture_output=True,
            text=True,
            timeout=10
        )

        status = "success" if result.returncode == 0 else "error"
        output = result.stdout.strip()
        error = result.stderr.strip()

    except subprocess.TimeoutExpired:
        status = "timeout"
        output = ""
        error = "Execution timed out after 10 seconds."

    except Exception as e:
        status = "crash"
        output = ""
        error = str(e)

    end = time.time()

    return {
        "file": os.path.basename(file_path),
        "status": status,
        "output": output,
        "error": error,
        "runtime": round(end - start, 3)
    }


# Manual test: python runcode.py some_file.py
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python runcode.py <file.py>")
        sys.exit(1)

    f = sys.argv[1]
    res = run_code(f)
    print(json.dumps(res, indent=2))