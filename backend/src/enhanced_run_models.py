from typing import Any, List, Dict
import pandas as pd
from ai_models import MODEL_REGISTRY, get_model
import torch
import jax.numpy as jnp
import numpy as np
from onnx_equivalence_tester import ONNXEquivalenceTester, CodeGenerator

class EnhancedModelRunner:
    """Enhanced model runner with ONNX-based equivalence testing."""
    
    def __init__(self):
        self.onnx_tester = ONNXEquivalenceTester()
    
    def initialize_dataframe(self) -> pd.DataFrame:
        """Initialize the benchmark dataframe."""
        splits = {
            'level_1': 'data/level_1-00000-of-00001.parquet',
            'level_2': 'data/level_2-00000-of-00001.parquet', 
            'level_3': 'data/level_3-00000-of-00001.parquet',
            'level_4': 'data/level_4-00000-of-00001.parquet'
        }
        df = pd.read_parquet("hf://datasets/ScalingIntelligence/KernelBench/" + splits["level_1"])
        df = df.sort_values(by="problem_id")
        return df
    
    def generate_test_inputs(self) -> Dict[str, List[Any]]:
        """Generate test inputs for both PyTorch and JAX."""
        # Create more diverse test inputs
        base_values = [
            [1.0, 2.0, 3.0],  # Simple vector
            [[1.0, 2.0], [3.0, 4.0]],  # Small matrix
            [[[1.0, 2.0]], [[3.0, 4.0]]]  # 3D tensor
        ]
        
        return {
            "pytorch": [torch.tensor(val, dtype=torch.float32) for val in base_values],
            "jax": [jnp.array(val, dtype=jnp.float32) for val in base_values]
        }
    
    def run_model_with_onnx_testing(self, model_name: str, df: pd.DataFrame, max_samples: int = 3):
        """Run model with ONNX-based equivalence testing."""
        print(f"\n{'='*50}")
        print(f"Testing model: {model_name}")
        print(f"{'='*50}")
        
        try:
            model = get_model(model_name)
            code_generator = CodeGenerator(model)
            
            # Test with a simple sample first
            print("\n--- Testing with generated sample ---")
            pytorch_sample, jax_sample = code_generator.generate_test_code_sample()
            test_inputs = self.generate_test_inputs()
            
            is_equivalent, message = self.onnx_tester.test_equivalence(
                pytorch_sample, jax_sample, test_inputs
            )
            print(f"Sample test result: {is_equivalent}")
            print(f"Details: {message}")
            
            # Test with actual dataset samples
            code_samples = df.iloc[:max_samples, 0].tolist()
            
            results = []
            for i, pytorch_code in enumerate(code_samples):
                print(f"\n--- Sample {i+1}/{len(code_samples)} ---")
                print(f"Original PyTorch code preview: {pytorch_code[:100]}...")
                
                try:
                    # Generate JAX code
                    jax_code = code_generator.generate_jax_code(pytorch_code)
                    print(f"Generated JAX code preview: {jax_code[:100]}...")
                    
                    # Test equivalence
                    is_equivalent, message = self.onnx_tester.test_equivalence(
                        pytorch_code, jax_code, test_inputs
                    )
                    
                    results.append({
                        'sample_id': i,
                        'equivalent': is_equivalent,
                        'message': message,
                        'pytorch_code': pytorch_code,
                        'jax_code': jax_code
                    })
                    
                    print(f"Equivalence result: {is_equivalent}")
                    print(f"Details: {message}")
                    
                except Exception as e:
                    error_msg = f"Error processing sample {i}: {str(e)}"
                    print(error_msg)
                    results.append({
                        'sample_id': i,
                        'equivalent': False,
                        'message': error_msg,
                        'pytorch_code': pytorch_code,
                        'jax_code': None
                    })
            
            # Summary
            successful_tests = sum(1 for r in results if r['equivalent'])
            total_tests = len(results)
            print(f"\n{'='*50}")
            print(f"Model {model_name} Summary:")
            print(f"Successful equivalence tests: {successful_tests}/{total_tests}")
            print(f"Success rate: {successful_tests/total_tests*100:.1f}%")
            print(f"{'='*50}")
            
            return results
            
        except Exception as e:
            print(f"Error running model {model_name}: {str(e)}")
            return []
    
    def run_all_models(self, max_samples: int = 3):
        """Run all models with ONNX testing."""
        df = self.initialize_dataframe()
        all_results = {}
        
        for model_name in MODEL_REGISTRY.keys():
            results = self.run_model_with_onnx_testing(model_name, df, max_samples)
            all_results[model_name] = results
        
        # Overall summary
        print(f"\n{'='*60}")
        print("OVERALL SUMMARY")
        print(f"{'='*60}")
        
        for model_name, results in all_results.items():
            if results:
                successful = sum(1 for r in results if r['equivalent'])
                total = len(results)
                print(f"{model_name}: {successful}/{total} ({successful/total*100:.1f}%)")
            else:
                print(f"{model_name}: Failed to run")
        
        return all_results

def run_enhanced_testing():
    """Main function to run enhanced ONNX-based testing."""
    runner = EnhancedModelRunner()
    return runner.run_all_models(max_samples=2)  # Start with 2 samples for testing

if __name__ == "__main__":
    run_enhanced_testing()
