import torch
import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import tempfile
import os
from typing import List, Any, Dict, Tuple
import importlib.util

class ONNXEquivalenceTester:
    """Class to test functional equivalence between PyTorch and JAX code using ONNX."""
    
    def __init__(self, rtol: float = 1e-5, atol: float = 1e-8):
        self.rtol = rtol
        self.atol = atol
    
    def _run_code_and_get_model(self, code: str, inputs: List[Any]) -> Any:
        """Execute code and return the model instance."""
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(code)
                temp_file = f.name
            
            spec = importlib.util.spec_from_file_location("temp_module", temp_file)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            model = module.Model()
            
            # Test that the model works with the inputs
            _ = model.forward(*inputs)
            
            os.unlink(temp_file)
            return model
        except Exception as e:
            if 'temp_file' in locals():
                os.unlink(temp_file)
            raise Exception(f"Error loading model: {str(e)}")
    
    def _pytorch_to_onnx(self, pytorch_code: str, inputs: List[torch.Tensor]) -> str:
        """Convert PyTorch model to ONNX format."""
        try:
            model = self._run_code_and_get_model(pytorch_code, inputs)
            model.eval()
            
            # Create temporary ONNX file
            onnx_file = tempfile.NamedTemporaryFile(suffix='.onnx', delete=False)
            onnx_path = onnx_file.name
            onnx_file.close()
            
            # Export to ONNX
            torch.onnx.export(
                model,
                inputs,
                onnx_path,
                export_params=True,
                opset_version=11,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
            )
            
            return onnx_path
        except Exception as e:
            raise Exception(f"PyTorch to ONNX conversion failed: {str(e)}")
    
    def _jax_to_onnx(self, jax_code: str, inputs: List[jnp.ndarray]) -> str:
        """Convert JAX model to ONNX format via intermediate steps."""
        try:
            model = self._run_code_and_get_model(jax_code, inputs)
            
            # Create a wrapper function for JAX model
            def jax_forward(*args):
                return model.forward(*args)
            
            # Convert JAX inputs to numpy for ONNX
            numpy_inputs = [np.array(inp) for inp in inputs]
            
            # Get output to determine shape
            sample_output = jax_forward(*inputs)
            output_shape = np.array(sample_output).shape
            
            # Create ONNX model manually or use jax2tf + tf2onnx
            # For simplicity, we'll create a temporary torch model that mimics JAX behavior
            class JAXWrapper(torch.nn.Module):
                def __init__(self, jax_model, jax_inputs):
                    super().__init__()
                    self.jax_model = jax_model
                    self.jax_inputs = jax_inputs
                
                def forward(self, *torch_inputs):
                    # Convert torch tensors to JAX arrays
                    jax_inputs = [jnp.array(inp.detach().numpy()) for inp in torch_inputs]
                    # Run JAX model
                    jax_output = self.jax_model.forward(*jax_inputs)
                    # Convert back to torch tensor
                    return torch.tensor(np.array(jax_output))
            
            wrapper = JAXWrapper(model, inputs)
            wrapper.eval()
            
            # Convert inputs to torch tensors
            torch_inputs = [torch.tensor(np.array(inp)) for inp in inputs]
            
            # Create temporary ONNX file
            onnx_file = tempfile.NamedTemporaryFile(suffix='.onnx', delete=False)
            onnx_path = onnx_file.name
            onnx_file.close()
            
            # Export to ONNX
            torch.onnx.export(
                wrapper,
                torch_inputs,
                onnx_path,
                export_params=True,
                opset_version=11,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output']
            )
            
            return onnx_path
        except Exception as e:
            raise Exception(f"JAX to ONNX conversion failed: {str(e)}")
    
    def _run_onnx_model(self, onnx_path: str, inputs: List[np.ndarray]) -> np.ndarray:
        """Run ONNX model and return output."""
        try:
            session = ort.InferenceSession(onnx_path)
            input_name = session.get_inputs()[0].name
            
            # Prepare input (assume single input for simplicity)
            if len(inputs) == 1:
                input_data = {input_name: inputs[0]}
            else:
                # Concatenate multiple inputs if needed
                input_data = {input_name: np.concatenate([inp.flatten() for inp in inputs])}
            
            result = session.run(None, input_data)
            return result[0]
        except Exception as e:
            raise Exception(f"ONNX model execution failed: {str(e)}")
    
    def test_equivalence(self, pytorch_code: str, jax_code: str, test_inputs: Dict[str, List[Any]]) -> Tuple[bool, str]:
        """Test equivalence between PyTorch and JAX code using ONNX."""
        try:
            pytorch_inputs = test_inputs["pytorch"]
            jax_inputs = test_inputs["jax"]
            
            # Convert to ONNX
            pytorch_onnx_path = self._pytorch_to_onnx(pytorch_code, pytorch_inputs)
            jax_onnx_path = self._jax_to_onnx(jax_code, jax_inputs)
            
            # Prepare numpy inputs for ONNX execution
            numpy_inputs = [np.array(inp) for inp in pytorch_inputs]
            
            # Run both ONNX models
            pytorch_output = self._run_onnx_model(pytorch_onnx_path, numpy_inputs)
            jax_output = self._run_onnx_model(jax_onnx_path, numpy_inputs)
            
            # Compare outputs
            is_equivalent = np.allclose(pytorch_output, jax_output, rtol=self.rtol, atol=self.atol)
            
            # Clean up temporary files
            os.unlink(pytorch_onnx_path)
            os.unlink(jax_onnx_path)
            
            message = f"PyTorch ONNX output shape: {pytorch_output.shape}, JAX ONNX output shape: {jax_output.shape}"
            if is_equivalent:
                message += " - Outputs are equivalent"
            else:
                message += f" - Outputs differ. Max difference: {np.max(np.abs(pytorch_output - jax_output))}"
            
            return is_equivalent, message
            
        except Exception as e:
            return False, f"ONNX equivalence test failed: {str(e)}"

class CodeGenerator:
    """Class to handle JAX code generation with better prompting."""
    
    def __init__(self, model):
        self.model = model
    
    def generate_jax_code(self, pytorch_code: str) -> str:
        """Generate JAX code from PyTorch code with enhanced prompting."""
        prompt = f"""
Convert the following PyTorch code to equivalent JAX code. 

Requirements:
1. Replace torch imports with jax imports (import jax.numpy as jnp)
2. Replace torch.nn.Module with a regular Python class
3. Replace torch operations with equivalent JAX operations
4. Ensure the Model class has a forward method that takes the same inputs
5. Use jnp instead of torch for array operations
6. Make sure the forward method returns the same type of output

PyTorch code:
+++{pytorch_code}+++

Generate only the JAX code, nothing else:
"""
        return self.model.generate(prompt)
    
    def generate_test_code_sample(self) -> Tuple[str, str]:
        """Generate a simple test case for demonstration."""
        pytorch_code = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 2)
    
    def forward(self, x):
        return self.linear(x)
"""
        
        jax_code = """
import jax.numpy as jnp
import jax

class Model:
    def __init__(self):
        # Initialize weights manually for simplicity
        self.weight = jnp.array([[1.0, 0.5], [0.3, 1.2], [0.8, 0.1]])
        self.bias = jnp.array([0.1, 0.2])
    
    def forward(self, x):
        return jnp.dot(x, self.weight) + self.bias
"""
        
        return pytorch_code, jax_code
