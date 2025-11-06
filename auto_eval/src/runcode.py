import subprocess, time, json, os

def run_code(file_path):
    """Execute a Python file safely and capture output, error, and runtime."""
    start = time.time()
    try:
        result = subprocess.run(
            ["python3", file_path],
            capture_output=True,
            text=True,
            timeout=10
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
        "runtime": round(end - start, 3)
    }

# Example usage
if __name__ == "__main__":
    test = run_code("../data/jax_outputs/sample1.py")
    print(json.dumps(test, indent=2))