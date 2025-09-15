from typing import Any, List, Tuple
import pandas as pd
from ai_models import MODEL_REGISTRY, get_model
from sample_tests import get_tests, Framework
import tempfile
import importlib.util
import os
import jax
import jax.numpy as jnp

# New: ONNX and runtime imports are optional; import lazily in functions to avoid hard deps at import time.
# New: Map of supported framework names for prompts
FRAMEWORK_NAME = {
    Framework.PYTORCH: "PyTorch",
    Framework.JAX: "JAX",
    Framework.TENSORFLOW: "TensorFlow" if hasattr(Framework, "TENSORFLOW") else "TensorFlow",
}

def initialize_dataframe():
    splits = {'level_1': 'data/level_1-00000-of-00001.parquet', 'level_2': 'data/level_2-00000-of-00001.parquet', 'level_3': 'data/level_3-00000-of-00001.parquet', 'level_4': 'data/level_4-00000-of-00001.parquet'}
    df = pd.read_parquet("hf://datasets/ScalingIntelligence/KernelBench/" + splits["level_1"])
    # sort the rows in the dataframe by the problem_id column
    df = df.sort_values(by="problem_id")
    return df

def run_all_models():
    df = initialize_dataframe()
    for model_name in MODEL_REGISTRY.keys():
        # Example: A→B pairs; adjust as needed
        run_translation(model_name, df, Framework.PYTORCH, Framework.JAX)
        if hasattr(Framework, "TENSORFLOW"):
            run_translation(model_name, df, Framework.PYTORCH, Framework.TENSORFLOW)

def _load_module_from_code(code: str):
    """Write code to a temp file, import as module, and return (module, temp_file_path)."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(code)
        temp_file = f.name
    spec = importlib.util.spec_from_file_location("temp_module", temp_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, temp_file

def run_code(code: str, inputs: List[Any]) -> Any:
    """Execute code by writing to a temp file and importing as a module."""
    try:
        module, temp_file = _load_module_from_code(code)
        model = module.Model()
        result = model.forward(*inputs)
        os.unlink(temp_file)
        return result
    except Exception as e:
        if 'temp_file' in locals() and os.path.exists(temp_file):
            os.unlink(temp_file)
        return f"Error running code: {str(e)}"

def generate_code(model, source_code: str, src_fw: Framework, tgt_fw: Framework) -> str:
    """Generate target framework code from source framework code."""
    src = FRAMEWORK_NAME.get(src_fw, "Source")
    tgt = FRAMEWORK_NAME.get(tgt_fw, "Target")
    prompt = (
        f"Translate the following {src} model code into equivalent {tgt} code. "
        f"Only output the {tgt} code, nothing else. The {src} code is delimited by +++.\n"
        f"+++{source_code}+++"
    )
    return model.generate(prompt)

def _to_numpy(x):
    import numpy as np
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except Exception:
        pass
    try:
        import jax.numpy as jnp
        if isinstance(x, (jax.Array,)):
            return np.array(x)
        if isinstance(x, jnp.ndarray):
            return np.array(x)
    except Exception:
        pass
    try:
        import tensorflow as tf
        if isinstance(x, (tf.Tensor,)):
            return x.numpy()
    except Exception:
        pass
    import numpy as np
    return np.array(x)

def export_to_onnx(code: str, framework: Framework, sample_inputs: List[Any]) -> Tuple[bytes, str]:
    """
    Export model code (defining class Model with forward) in a given framework to ONNX.
    Returns (onnx_bytes, error_msg). error_msg is empty on success.
    """
    try:
        module, temp_file = _load_module_from_code(code)
        model = module.Model()
        # Normalize inputs
        inputs = sample_inputs
        # Route by framework
        if framework == Framework.PYTORCH:
            import torch
            import onnx
            with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
                onnx_path = f.name
            model_pt = model
            model_pt.eval() if hasattr(model_pt, "eval") else None
            # Ensure tuple inputs
            args = tuple(inputs)
            torch.onnx.export(
                model_pt,
                args,
                onnx_path,
                opset_version=17,
                do_constant_folding=True,
                input_names=[f"input_{i}" for i in range(len(args))],
                output_names=["output_0"],
                dynamic_axes=None,
            )
            with open(onnx_path, "rb") as fh:
                data = fh.read()
            os.unlink(onnx_path)
            os.unlink(temp_file)
            return data, ""
        elif framework == Framework.JAX:
            # JAX -> TF (jax2tf) -> ONNX (tf2onnx)
            import tensorflow as tf
            from jax.experimental import jax2tf
            import tf2onnx
            import onnx
            # Create jax->tf converted function
            def jax_f(*args):
                return model.forward(*args)
            tf_f = tf.function(jax2tf.convert(jax_f, with_gradient=False))
            # Build TensorSpecs from inputs
            specs = []
            for idx, x in enumerate(inputs):
                np_x = _to_numpy(x)
                specs.append(tf.TensorSpec(shape=np_x.shape, dtype=tf.as_dtype(np_x.dtype), name=f"input_{idx}"))
            # Convert to ONNX
            onnx_model, _ = tf2onnx.convert.from_function(tf_f, input_signature=specs, opset=17, output_path=None)
            data = onnx_model.SerializeToString()
            os.unlink(temp_file)
            return data, ""
        else:
            # Assume TensorFlow
            import tensorflow as tf
            import tf2onnx
            # Wrap model.forward in tf.function
            @tf.function
            def tf_f(*args):
                return model.forward(*args)
            specs = []
            for idx, x in enumerate(inputs):
                np_x = _to_numpy(x)
                specs.append(tf.TensorSpec(shape=np_x.shape, dtype=tf.as_dtype(np_x.dtype), name=f"input_{idx}"))
            onnx_model, _ = tf2onnx.convert.from_function(tf_f, input_signature=specs, opset=17, output_path=None)
            data = onnx_model.SerializeToString()
            os.unlink(temp_file)
            return data, ""
    except Exception as e:
        if 'temp_file' in locals() and os.path.exists(temp_file):
            os.unlink(temp_file)
        return b"", f"Export to ONNX failed: {e}"

def compare_onnx_structural(onnx_a: bytes, onnx_b: bytes) -> float:
    """
    Light-weight structural similarity score between two ONNX models [0,1].
    Compares node op_types, counts, and initializers.
    """
    import onnx
    from collections import Counter
    try:
        m1 = onnx.load_from_string(onnx_a)
        m2 = onnx.load_from_string(onnx_b)
        g1, g2 = m1.graph, m2.graph
        ops1 = Counter([n.op_type for n in g1.node])
        ops2 = Counter([n.op_type for n in g2.node])
        # Jaccard similarity over op types
        keys = set(ops1) | set(ops2)
        inter = sum(min(ops1.get(k,0), ops2.get(k,0)) for k in keys)
        union = sum(max(ops1.get(k,0), ops2.get(k,0)) for k in keys) or 1
        op_sim = inter / union
        # Initializer count similarity
        init1 = len(g1.initializer)
        init2 = len(g2.initializer)
        init_sim = 1.0 - (abs(init1 - init2) / max(1, max(init1, init2)))
        # Node count similarity
        n1, n2 = len(g1.node), len(g2.node)
        node_sim = 1.0 - (abs(n1 - n2) / max(1, max(n1, n2)))
        # Weighted score
        return 0.6 * op_sim + 0.2 * init_sim + 0.2 * node_sim
    except Exception:
        return 0.0

def compare_onnx_semantic(onnx_a: bytes, onnx_b: bytes, test_inputs: List[List[Any]], atol: float = 1e-5, rtol: float = 1e-4) -> Tuple[int, int]:
    """
    Run both ONNX models via onnxruntime on provided test inputs.
    Returns (matches, total).
    """
    import onnxruntime as ort
    import numpy as np
    import tempfile
    matches, total = 0, 0
    # Persist models to temp files for ORT
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as fa, tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as fb:
        fa.write(onnx_a); fb.write(onnx_b)
        path_a, path_b = fa.name, fb.name
    try:
        sess_a = ort.InferenceSession(path_a, providers=["CPUExecutionProvider"])
        sess_b = ort.InferenceSession(path_b, providers=["CPUExecutionProvider"])
        a_inputs_meta = sess_a.get_inputs()
        b_inputs_meta = sess_b.get_inputs()
        for case in test_inputs:
            total += 1
            # Prepare input dicts by position
            feed_a = {a_inputs_meta[i].name: _to_numpy(case[i]) for i in range(min(len(case), len(a_inputs_meta)))}
            feed_b = {b_inputs_meta[i].name: _to_numpy(case[i]) for i in range(min(len(case), len(b_inputs_meta)))}
            try:
                out_a = sess_a.run(None, feed_a)
                out_b = sess_b.run(None, feed_b)
                # Compare first output tensor by default
                if len(out_a) > 0 and len(out_b) > 0 and np.allclose(out_a[0], out_b[0], atol=atol, rtol=rtol):
                    matches += 1
            except Exception:
                # Count as mismatch
                pass
    finally:
        if os.path.exists(path_a): os.unlink(path_a)
        if os.path.exists(path_b): os.unlink(path_b)
    return matches, total

def compare_outputs(expected: Any, actual: Any) -> bool:
    """Compare expected (PyTorch) and actual (JAX) outputs."""
    if isinstance(expected, str) or isinstance(actual, str):
        return False
    try:
        expected_np = expected.detach().numpy()
        return jnp.allclose(expected_np, actual, atol=1e-6)
    except:
        return False

def run_translation(model_name: str, df: pd.DataFrame, src_fw: Framework, tgt_fw: Framework):
    """
    Translate code from src_fw to tgt_fw, export both to ONNX, and check equivalence via IR.
    Falls back to runtime output checks if needed.
    """
    code_samples = df.iloc[:5, 0].tolist()
    model = get_model(model_name)
    total_struct_ok = 0
    total_sem_matches = 0
    total_sem_tests = 0

    for i, source_code in enumerate(code_samples):
        # 1) Generate target code
        tgt_code = generate_code(model, source_code, src_fw, tgt_fw)

        # 2) Collect test inputs
        tests_src = get_tests(src_fw, i + 1)
        tests_tgt = get_tests(tgt_fw, i + 1)
        # Use src tests for ONNX semantic checks (same shapes expected)
        test_inputs = [t["inputs"] for t in tests_src] if tests_src else []

        # 3) Export both to ONNX using first test case as shape seed
        seed_inputs_src = tests_src[0]["inputs"] if tests_src else []
        seed_inputs_tgt = tests_tgt[0]["inputs"] if tests_tgt else seed_inputs_src

        onnx_src, err_a = export_to_onnx(source_code, src_fw, seed_inputs_src)
        onnx_tgt, err_b = export_to_onnx(tgt_code, tgt_fw, seed_inputs_tgt)

        if err_a or err_b or not onnx_src or not onnx_tgt:
            print(f"[{model_name}] Sample {i+1}: ONNX export failed src='{err_a}' tgt='{err_b}'")
            continue

        # 4) Structural comparison
        struct_score = compare_onnx_structural(onnx_src, onnx_tgt)
        struct_ok = struct_score >= 0.7  # threshold can be tuned
        total_struct_ok += int(struct_ok)

        # 5) Semantic comparison via ONNX Runtime on tests
        matches, total = compare_onnx_semantic(onnx_src, onnx_tgt, test_inputs)
        total_sem_matches += matches
        total_sem_tests += total

        pct = (matches / total * 100.0) if total else 0.0
        print(f"Model {model_name}, {FRAMEWORK_NAME[src_fw]}→{FRAMEWORK_NAME[tgt_fw]}, Sample {i+1}: "
              f"struct={struct_score:.2f}, semantic={pct:.2f}% ({matches}/{total})")

    print(f"Summary {model_name}, {FRAMEWORK_NAME[src_fw]}→{FRAMEWORK_NAME[tgt_fw]}: "
          f"struct_ok={total_struct_ok}/{len(code_samples)}, semantic={total_sem_matches}/{total_sem_tests}")

def run_model(model_name: str, df: pd.DataFrame):
    """
    Legacy runner (PyTorch→JAX by executing both and comparing numeric outputs).
    """
    code_samples = df.iloc[:5, 0].tolist()
    model = get_model(model_name)
    total_matches = 0
    total_tests = 0
    for i, code in enumerate(code_samples):
        tests_pytorch = get_tests(Framework.PYTORCH, i + 1)
        baseline_map = {}
        for test in tests_pytorch:
            inputs = test["inputs"]
            baseline_output = run_code(code, inputs)
            baseline_map[tuple(inputs)] = baseline_output
        
        # Generate JAX code
        jax_code = generate_code(model, code, Framework.PYTORCH, Framework.JAX)
        
        # Get JAX tests
        tests_jax = get_tests(Framework.JAX, i + 1)
        
        matches = 0
        total = len(tests_jax)
        for j, test in enumerate(tests_jax):
            inputs = test["inputs"]
            jax_output = run_code(jax_code, inputs)
            expected = baseline_map.get(tuple(tests_pytorch[j]["inputs"]))
            if compare_outputs(expected, jax_output):
                matches += 1
        
        if total > 0:
            sample_percentage = (matches / total) * 100
            print(f"Model {model_name}, Sample {i + 1}: {sample_percentage:.2f}% ({matches}/{total} tests matched)")
        
        total_matches += matches
        total_tests += total
    
    return total_matches, total_tests