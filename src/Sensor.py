import numpy as np

def _skew(v):
    return np.array([[0,     -v[2],  v[1]],
                     [v[2],   0,    -v[0]],
                     [-v[1],  v[0],  0   ]], dtype=float)

def _exp_so3(phi):
    """Rodrigues' formula: exp([phi]_x)."""
    theta = np.linalg.norm(phi)
    if theta < 1e-12:
        # first-order for very small rotations
        return np.eye(3) + _skew(phi)
    K = _skew(phi / theta)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)

class Sensor:
    def __init__(self, name, standard_deviation_degrees=0, rng=None):
        self.name = name
        self.sd = np.deg2rad(standard_deviation_degrees)
        self.rng = np.random.default_rng() if rng is None else rng

    @staticmethod
    def euler_to_rotation_matrix(euler_xyz):
        """XYZ intrinsic Euler to rotation matrix."""
        rx, ry, rz = euler_xyz
        cx, sx = np.cos(rx), np.sin(rx)
        cy, sy = np.cos(ry), np.sin(ry)
        cz, sz = np.cos(rz), np.sin(rz)
        Rx = np.array([[1, 0, 0],
                       [0, cx, -sx],
                       [0, sx,  cx]])
        Ry = np.array([[ cy, 0, sy],
                       [  0, 1,  0],
                       [-sy, 0, cy]])
        Rz = np.array([[cz, -sz, 0],
                       [sz,  cz, 0],
                       [ 0,   0, 1]])
        return Rz @ Ry @ Rx

    def generate_observation(self, body_euler_angles, true_unit_vector):
        """
        Returns the true direction in the BODY frame (sensor aligned with body),
        rotated by a small random angle. Output is a unit vector.
        """
        v_true = np.asarray(true_unit_vector, dtype=float)
        v_true /= np.linalg.norm(v_true)

        # World (LGCV) -> body rotation
        R_body_lgcv = self.euler_to_rotation_matrix(body_euler_angles).T

        # Express the true vector in the body (sensor) frame
        v_body_true = R_body_lgcv @ v_true

        # Small random rotation (radians) ~ N(0, sd^2 I)
        phi = self.rng.normal(0.0, self.sd, size=3)

        R_noise = _exp_so3(phi)
        v_body_noisy = R_noise @ v_body_true

        # Renormalise for numerical safety
        return v_body_noisy / np.linalg.norm(v_body_noisy)
