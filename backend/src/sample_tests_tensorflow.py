import tensorflow as tf
from typing import List, Dict, Any

def get_standard_tensorflow_tests() -> List[Dict[str, Any]]:
    tests = []

    A = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    B = tf.constant([[5.0, 6.0], [7.0, 8.0]])
    tests.append({"inputs": [A, B]})

    A = tf.eye(3)
    B = tf.eye(3)
    tests.append({"inputs": [A, B]})

    A = tf.zeros((4, 4))
    B = tf.zeros((4, 4))
    tests.append({"inputs": [A, B]})

    A = tf.constant([[-1.0, -2.0], [-3.0, -4.0]])
    B = tf.constant([[-5.0, -6.0], [-7.0, -8.0]])
    tests.append({"inputs": [A, B]})

    A = tf.constant([[1e10, 2e10], [3e10, 4e10]])
    B = tf.constant([[5e10, 6e10], [7e10, 8e10]])
    tests.append({"inputs": [A, B]})

    A = tf.constant([[1e-10, 2e-10], [3e-10, 4e-10]])
    B = tf.constant([[5e-10, 6e-10], [7e-10, 8e-10]])
    tests.append({"inputs": [A, B]})

    # Test 7: Deterministic 5x5 matrices
    A = tf.constant([[1.0, 2.0, 3.0, 4.0, 5.0],
                     [6.0, 7.0, 8.0, 9.0, 10.0],
                     [11.0, 12.0, 13.0, 14.0, 15.0],
                     [16.0, 17.0, 18.0, 19.0, 20.0],
                     [21.0, 22.0, 23.0, 24.0, 25.0]])
    B = tf.constant([[26.0, 27.0, 28.0, 29.0, 30.0],
                     [31.0, 32.0, 33.0, 34.0, 35.0],
                     [36.0, 37.0, 38.0, 39.0, 40.0],
                     [41.0, 42.0, 43.0, 44.0, 45.0],
                     [46.0, 47.0, 48.0, 49.0, 50.0]])
    tests.append({"inputs": [A, B]})

    A = tf.constant([[42.0]])
    B = tf.constant([[2.0]])
    tests.append({"inputs": [A, B]})

    A = tf.linalg.band_part(tf.constant([[1.0, 2.0, 3.0],
                                         [4.0, 5.0, 6.0],
                                         [7.0, 8.0, 9.0]]), 0, -1)
    B = tf.linalg.band_part(tf.constant([[9.0, 8.0, 7.0],
                                         [6.0, 5.0, 4.0],
                                         [3.0, 2.0, 1.0]]), 0, -1)
    tests.append({"inputs": [A, B]})

    A = tf.linalg.diag([1.0, 2.0, 3.0])
    B = tf.linalg.diag([4.0, 5.0, 6.0])
    tests.append({"inputs": [A, B]})


    return tests
