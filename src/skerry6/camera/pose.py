from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from skerry6.utils.errors import TransformError

AXIS_CONVENTIONS = ("x_right_y_down_z_forward", "x_right_y_up_z_backward")


@dataclass(frozen=True)
class RigidTransform:
    rotation: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    translation: tuple[float, float, float]

    @staticmethod
    def identity() -> RigidTransform:
        return RigidTransform(
            rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            translation=(0.0, 0.0, 0.0),
        )

    @staticmethod
    def from_arrays(rotation: np.ndarray, translation: np.ndarray) -> RigidTransform:
        rot = np.asarray(rotation, dtype=np.float64)
        trans = np.asarray(translation, dtype=np.float64).reshape(-1)
        if rot.shape != (3, 3) or trans.shape != (3,):
            raise TransformError("rotation must be 3x3 and translation length 3", stage="pose")
        if not (np.all(np.isfinite(rot)) and np.all(np.isfinite(trans))):
            raise TransformError("transform contains non-finite values", stage="pose")
        if not np.allclose(rot @ rot.T, np.eye(3), atol=1e-6):
            raise TransformError("rotation matrix is not orthonormal", stage="pose")
        if abs(float(np.linalg.det(rot)) - 1.0) > 1e-6:
            raise TransformError("rotation matrix determinant must be +1", stage="pose")
        rows = [tuple(float(v) for v in row) for row in rot]
        rotation_tuple = (
            (float(rows[0][0]), float(rows[0][1]), float(rows[0][2])),
            (float(rows[1][0]), float(rows[1][1]), float(rows[1][2])),
            (float(rows[2][0]), float(rows[2][1]), float(rows[2][2])),
        )
        return RigidTransform(
            rotation=rotation_tuple,
            translation=(float(trans[0]), float(trans[1]), float(trans[2])),
        )

    @staticmethod
    def from_euler(roll_deg: float, pitch_deg: float, yaw_deg: float, translation: tuple[float, float, float] = (0.0, 0.0, 0.0), order: str = "zyx") -> RigidTransform:
        if order != "zyx":
            raise TransformError("only zyx intrinsic order is supported", stage="pose")
        r = math.radians(roll_deg)
        p = math.radians(pitch_deg)
        y = math.radians(yaw_deg)
        cr, sr = math.cos(r), math.sin(r)
        cp, sp = math.cos(p), math.sin(p)
        cy, sy = math.cos(y), math.sin(y)
        rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
        return RigidTransform.from_arrays(rz @ ry @ rx, np.asarray(translation, dtype=np.float64))

    def rotation_array(self) -> np.ndarray:
        return np.asarray(self.rotation, dtype=np.float64)

    def translation_array(self) -> np.ndarray:
        return np.asarray(self.translation, dtype=np.float64)

    def matrix(self) -> np.ndarray:
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = self.rotation_array()
        matrix[:3, 3] = self.translation_array()
        return matrix

    def compose(self, other: RigidTransform) -> RigidTransform:
        rotation = self.rotation_array() @ other.rotation_array()
        translation = self.rotation_array() @ other.translation_array() + self.translation_array()
        return RigidTransform.from_arrays(rotation, translation)

    def inverse(self) -> RigidTransform:
        rotation = self.rotation_array().T
        translation = -rotation @ self.translation_array()
        return RigidTransform.from_arrays(rotation, translation)

    def apply(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64)
        result: np.ndarray = pts @ self.rotation_array().T + self.translation_array()
        return result

    def is_close(self, other: RigidTransform, tolerance: float = 1e-9) -> bool:
        return bool(np.allclose(self.matrix(), other.matrix(), atol=tolerance))
