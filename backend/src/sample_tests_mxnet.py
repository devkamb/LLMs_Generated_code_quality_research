import mxnet as mx
from mxnet import nd, gluon

def get_mxnet_tests():
    """
    Generate 10 MXNet test cases matching the standardized set
    used for PyTorch, JAX, TensorFlow, and sklearn.
    """

    tests = []

    # 1. Simple positive numbers
    tests.append(nd.array([[1.0, 2.0], [3.0, 4.0]]))

    # 2. Zeros
    tests.append(nd.zeros((2, 2)))

    # 3. Negative numbers
    tests.append(nd.array([[-1.0, -2.0], [-3.0, -4.0]]))

    # 4. Mixed sign numbers
    tests.append(nd.array([[1.0, -1.0], [2.0, -2.0]]))

    # 5. Large values
    tests.append(nd.array([[1e6, 2e6], [3e6, 4e6]]))

    # 6. Small values
    tests.append(nd.array([[1e-6, 2e-6], [3e-6, 4e-6]]))

    # 7. Singleton input
    tests.append(nd.array([[42.0]]))

    # 8. 1D vector input
    tests.append(nd.array([1.0, 2.0, 3.0, 4.0]))

    # 9. Batched 3D tensor
    tests.append(nd.random.uniform(shape=(4, 3, 2)))

    # 10. Random normal input
    tests.append(nd.random.normal(shape=(2, 2)))

    return tests
