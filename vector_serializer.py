import json
from typing import List, Union

import numpy as np


class VectorSerializer:

    @staticmethod
    def vector_to_json(vector: np.ndarray) -> str:
        if not isinstance(vector, np.ndarray):
            raise TypeError(f"Expected numpy.ndarray, got {type(vector).__name__}")
        if vector.ndim != 1:
            raise ValueError(f"Expected 1D array, got {vector.ndim}D")
        return json.dumps(vector.tolist())

    @staticmethod
    def json_to_vector(json_str: str) -> np.ndarray:
        if not isinstance(json_str, str):
            raise TypeError(f"Expected str, got {type(json_str).__name__}")
        data = json.loads(json_str)
        if not isinstance(data, list):
            raise ValueError("JSON must decode to a list of numbers")
        if not data:
            raise ValueError("JSON list is empty")
        arr = np.array(data, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D vector, got {arr.ndim}D")
        return arr

    @staticmethod
    def numpy_to_list(vector: np.ndarray) -> List[float]:
        if not isinstance(vector, np.ndarray):
            raise TypeError(f"Expected numpy.ndarray, got {type(vector).__name__}")
        if vector.ndim != 1:
            raise ValueError(f"Expected 1D array, got {vector.ndim}D")
        return vector.tolist()

    @staticmethod
    def list_to_numpy(vector: List[float]) -> np.ndarray:
        if not isinstance(vector, list):
            raise TypeError(f"Expected list, got {type(vector).__name__}")
        if not vector:
            raise ValueError("List is empty")
        arr = np.array(vector, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D list, got nested structure")
        return arr

    @staticmethod
    def to_qdrant_compatible(vector: np.ndarray) -> List[float]:
        if not isinstance(vector, np.ndarray):
            raise TypeError(f"Expected numpy.ndarray, got {type(vector).__name__}")
        if vector.ndim != 1:
            raise ValueError(f"Expected 1D array, got {vector.ndim}D")
        return vector.tolist()

    @staticmethod
    def from_qdrant_compatible(vector: List[float]) -> np.ndarray:
        if not isinstance(vector, list):
            raise TypeError(f"Expected list, got {type(vector).__name__}")
        if not vector:
            raise ValueError("List is empty")
        arr = np.array(vector, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D vector, got {arr.ndim}D")
        return arr
