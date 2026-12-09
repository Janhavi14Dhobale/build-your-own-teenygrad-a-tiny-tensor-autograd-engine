"""
Build Your Own teenygrad: A Tiny Tensor Autograd Engine

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - prod
def prod(shape):
    # TODO: Multiply together the elements of a shape tuple to get the total number of elements.
    result = 1

    for i in shape:
        result *= i
    return result

# Step 2 - argsort
def argsort(values):
    # TODO: Return the indices that would sort values in ascending order.
    return sorted(range(len(values)), key = lambda i : values[i])

# Step 3 - make_op_enums
from enum import Enum

def make_op_enums():
    UnaryOps = Enum('UnaryOps', 'NEG RELU LOG EXP SQRT SIGMOID')
    BinaryOps = Enum('BinaryOps', 'ADD SUB MUL DIV CMPLT MAX')
    ReduceOps = Enum('ReduceOps', 'SUM MAX')
    MovementOps = Enum('MovementOps', 'RESHAPE EXPAND PERMUTE')

    return UnaryOps, BinaryOps, ReduceOps, MovementOps

# Step 4 - LazyBuffer
import numpy as np
class LazyBuffer:
    def __init__(self, np_array):
        # TODO: wrap np_array as an ndarray and expose shape and dtype
        self._np = np.array(np_array)
        self.shape = self._np.shape
        self.dtype = self._np.dtype

# Step 5 - lazybuffer_const
### def const(value, shape):
    # TODO: Create a new LazyBuffer of the given shape filled with a constant value.
  #  array = np.full(shape, value)
  #  return LazyBuffer(array)
#LazyBuffer.const = staticmethod(const)
def lazybuffer_const(value, shape=(), dtype=np.float32):
    return LazyBuffer(np.full(shape, value, dtype=dtype))
LazyBuffer.const = staticmethod(lazybuffer_const)

# Step 6 - rand
def rand(*shape, seed = 'none'):
    # TODO: return a LazyBuffer of uniform random floats in [0, 1) with given shape
    return LazyBuffer(np.random.rand(*shape),astype(np.float32))
LazyBuffer.rand = staticmethod(rand)

# Step 7 - lazybuffer_unary_e
def lazybuffer_unary_e(self, op):
    # TODO: apply a unary elementwise op (NEG, RELU, LOG, EXP, SQRT, SIGMOID)
    x = self._np
    if op == UnaryOps.NEG: I = -x
    elif op == UnaryOps.RELU: r = np.maximum(x, 0)
    elif op == UnaryOps.LOG: r = np.log(x)
    elif op == UnaryOps.EXP: r = np.exp(x)
    elif op == UnaryOps.SQRT: r = np.sqrt(x)
    elif op == UnaryOps.SIGMOID: r = 1.0 / (1.0 + np.exp(-x))
    else: raise NotImplementedError(op)
    return LazyBuffer(r.astype(x.dtype))
LazyBuffer.unary_e = lazybuffer_unary_e

# Step 8 - lazybuffer_binary_e
def lazybuffer_binary_e(self, op, y):
    # TODO: apply a binary elementwise op between two LazyBuffers, return a new LazyBuffer
    a, b = self._np, y._np
    if op == BinaryOps.ADD: r = a + b
    elif op == BinaryOps.SUB: r = a - b
    elif op == BinaryOps.MUL: r = a * b
    elif op == BinaryOps.DIV: r = a / b
    elif op == BinaryOps.CMPLT: r = a < b
    elif op == BinaryOps.MAX: r = np.maximum(a, b)
    else: raise NotImplementedError(op)
    return LazyBuffer(r.astype(a.dtype))
LazyBuffer.binary_e = lazybuffer_binary_e

# Step 9 - lazybuffer_r
def lazybuffer_r(self, op, new_shape):
    # TODO: reduce the underlying array along axis (SUM or MAX), keeping reduced dims as size 1
    axes = tuple(i for i, (s, n) in enumerate(zip(self.shape, new_shape)) if s != n)
    if op == ReduceOps.SUM: r = self._np.sum(axis=axes, keepdims=True)
    elif op == ReduceOps.MAX: r = self._np.max(axis=axes, keepdims=True)
    else: raise NotImplementedError(op)
    return LazyBuffer(r)
LazyBuffer.r = lazybuffer_r

# Step 10 - lazybuffer_reshape (not yet solved)
# TODO: implement

# Step 11 - lazybuffer_expand (not yet solved)
# TODO: implement

# Step 12 - lazybuffer_permute (not yet solved)
# TODO: implement

# Step 13 - Function (not yet solved)
# TODO: implement

# Step 14 - function_forward_backward_stubs (not yet solved)
# TODO: implement

# Step 15 - apply (not yet solved)
# TODO: implement

# Step 16 - Neg (not yet solved)
# TODO: implement

# Step 17 - Relu (not yet solved)
# TODO: implement

# Step 18 - Log (not yet solved)
# TODO: implement

# Step 19 - Exp (not yet solved)
# TODO: implement

# Step 20 - Sqrt (not yet solved)
# TODO: implement

# Step 21 - Sigmoid (not yet solved)
# TODO: implement

# Step 22 - Add (not yet solved)
# TODO: implement

# Step 23 - Sub (not yet solved)
# TODO: implement

# Step 24 - Mul (not yet solved)
# TODO: implement

# Step 25 - Div (not yet solved)
# TODO: implement

# Step 26 - sum_function_forward (not yet solved)
# TODO: implement

# Step 27 - sum_function_backward (not yet solved)
# TODO: implement

# Step 28 - max_function_forward (not yet solved)
# TODO: implement

# Step 29 - max_function_backward (not yet solved)
# TODO: implement

# Step 30 - Reshape (not yet solved)
# TODO: implement

# Step 31 - expand_function_forward (not yet solved)
# TODO: implement

# Step 32 - expand_function_backward (not yet solved)
# TODO: implement

# Step 33 - permute_function_forward_backward (not yet solved)
# TODO: implement

# Step 34 - Tensor (not yet solved)
# TODO: implement

# Step 35 - tensor_from_data (not yet solved)
# TODO: implement

# Step 36 - tensor_creation_helpers (not yet solved)
# TODO: implement

# Step 37 - tensor_randn (not yet solved)
# TODO: implement

# Step 38 - build_topological_order (not yet solved)
# TODO: implement

# Step 39 - tensor_backward (not yet solved)
# TODO: implement

# Step 40 - bind_unary_tensor_methods (not yet solved)
# TODO: implement

# Step 41 - broadcasted (not yet solved)
# TODO: implement

# Step 42 - bind_binary_tensor_methods (not yet solved)
# TODO: implement

# Step 43 - bind_movement_tensor_methods (not yet solved)
# TODO: implement

# Step 44 - bind_reduce_tensor_methods (not yet solved)
# TODO: implement

# Step 45 - tensor_mean (not yet solved)
# TODO: implement

# Step 46 - tensor_transpose (not yet solved)
# TODO: implement

# Step 47 - tensor_matmul_2d (not yet solved)
# TODO: implement

# Step 48 - tensor_softmax (not yet solved)
# TODO: implement

# Step 49 - tensor_log_softmax (not yet solved)
# TODO: implement

# Step 50 - sparse_categorical_cross_entropy (not yet solved)
# TODO: implement

# Step 51 - Linear (not yet solved)
# TODO: implement

# Step 52 - MLP (not yet solved)
# TODO: implement

# Step 53 - sgd_step (not yet solved)
# TODO: implement

# Step 54 - zero_grad (not yet solved)
# TODO: implement

# Step 55 - make_toy_digit_dataset (not yet solved)
# TODO: implement

# Step 56 - accuracy (not yet solved)
# TODO: implement

# Step 57 - train_mlp (not yet solved)
# TODO: implement

# Step 58 - evaluate_mlp (not yet solved)
# TODO: implement

