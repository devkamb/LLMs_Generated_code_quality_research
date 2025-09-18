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

    A = tf.random.uniform((5, 5))
    B = tf.random.uniform((5, 5))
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
