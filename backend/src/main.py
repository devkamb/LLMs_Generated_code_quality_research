from enhanced_run_models import run_enhanced_testing
from test_onnx_system import test_simple_linear_model, test_matrix_multiplication

def main():
    print("Starting Code Quality LLM Testing")
    print("=" * 60)
    
    # First, test the ONNX system with simple examples
    print("1. Testing ONNX System with Simple Examples...")
    test1 = test_simple_linear_model()
    test2 = test_matrix_multiplication()
    
    if test1 and test2:
        print("✅ ONNX system tests passed. Proceeding with full testing...")
        
        # Run the enhanced testing system
        print("\n2. Running Enhanced Model Testing...")
        results = run_enhanced_testing()
        
        print("\n3. Testing complete!")
        return results
    else:
        print("❌ ONNX system tests failed. Please check the setup.")
        print("Falling back to original testing method...")
        
        # Fallback to original method
        rm.run_all_models()
        return None

if __name__ == "__main__":
    main()