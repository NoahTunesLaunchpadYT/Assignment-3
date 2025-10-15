# Name: Noah West
# SID: 530494928

from Sensor import Sensor
from NLLS import NLLS
import numpy as np

# --- paste your Sensor class and helpers here ---

def main():
    # Body Euler angles: roll, pitch, yaw (radians). All zero as requested.
    body_euler_angles = np.array([0.0, 0.0, 0.0])

    # True direction in LGCV (any unit vector). Example: pointing along +X.
    reference_unit_vector_1 = np.array([1.0, 0.0, 0.0])
    reference_unit_vector_2 = np.array([0.0, 1.0, 0.0])
    reference_unit_vector_3 = np.array([0.0, 0.0, 1.0])

    # Create a few sensors with different pointing noise (degrees)
    sensors = [
        Sensor("ideal", standard_deviation_degrees=0.0, rng=np.random.default_rng(42), reference_unit_vector=reference_unit_vector_1),
        Sensor("mild_noise", standard_deviation_degrees=0.2, rng=np.random.default_rng(43), reference_unit_vector=reference_unit_vector_2),
        Sensor("noisier", standard_deviation_degrees=1.0, rng=np.random.default_rng(44), reference_unit_vector=reference_unit_vector_3),
    ]

    # Generate an observation from each sensor
    observations = [
        sensors[0].generate_observation(body_euler_angles),
        sensors[1].generate_observation(body_euler_angles),
        sensors[2].generate_observation(body_euler_angles),
    ]

    # Estimate attitude
    initial_guess_euler = np.array([0.0, 0.0, 0.0])
    nlls = NLLS(tolerance_rad=1e-6)
    attitude_euler = nlls.run(observations, sensors, initial_guess_euler)

    print("\nEstimated body Euler angles (radians):", attitude_euler)
    print("True body Euler angles (radians):", body_euler_angles)

if __name__ == "__main__":
    main()
