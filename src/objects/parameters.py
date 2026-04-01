from typing import List
import random as rnd

class Parameters:
    def __init__(self, biases: List[List[float]], weights: List[List[List[float]]]):
        self.biases = biases
        self.weights = weights
        self.transposed_map = [[[(k, j) for k in range(len(weights[i]))] for j in range(len(weights[i][0]))] for i in range(len(weights))]

    def from_dimensions(dimensions: List[List[int]], zeroes: bool, bias_spread: int = 10, seed: str = "0"):
        rnd.seed(seed)
        if not zeroes:
            parameters = Parameters(
                [[rnd.randint(-bias_spread, bias_spread) for _ in range(dimensions[i])] for i in range(1, len(dimensions))],
                [[[rnd.random() for _ in range(dimensions[i - 1])] for _ in range(dimensions[i])] for i in range(1, len(dimensions))]
            )
            return parameters
        else:
            parameters = Parameters(
                [[0.0 for _ in range(dimensions[i])] for i in range(1, len(dimensions))],
                [[[0.0 for _ in range(dimensions[i - 1])] for _ in range(dimensions[i])] for i in range(1, len(dimensions))]
            )
            return parameters