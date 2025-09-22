export const detectLanguage = (code: string): string => {
  if (/import torch|nn\.Module|torch\./.test(code)) {
    return "Python (PyTorch)";
  }
  if (/import jax|from flax import linen as nn|@nn\.compact/.test(code)) {
    return "Python (JAX)";
  }
  if (/import tensorflow as tf|tf\./.test(code)) {
    return "TensorFlow";
  }
  if (/#include <.*>|std::|int main\(/.test(code)) {
    return "C++";
  }
  if (/public class|public static void main/.test(code)) {
    return "Java";
  }
  if (/function|=>|console\.log|import .* from '.*'/.test(code)) {
    return "JavaScript/TypeScript";
  }
  if (/package main|func main\(\)|fmt\./.test(code)) {
    return "Go";
  }
  if (/fn main|let mut|println!/.test(code)) {
    return "Rust";
  }
  if (/<html.*>|<\/.*>|className|onClick/.test(code)) {
    return "HTML/JSX";
  }
  return "—";
};
