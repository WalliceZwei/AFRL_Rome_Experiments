import numpy as np
from scipy.optimize import least_squares
from RayMath import wrap
from KalmanFilter import h


# Motion Factor (Computes how much the states obey a constant-velo model)
def motion_residual(x1, x2, dt):

    pred = np.array(
        [
            x1[0] + x1[3] * dt,
            x1[1] + x1[4] * dt,
            x1[2] + x1[5] * dt,
            x1[3],
            x1[4],
            x1[5],
        ]
    )

    return x2 - pred


# Error Terms for the ls solver
# states[0] is the current solution


def residuals(
    params,
    measurements,
    cameras,
    prior_state,
    dt,
    motion_sigma,
    measurement_sigma,
    prior_sigma,
):

    residuals = []

    # (window_size, 6) for the params (the outputted "hidden" states)
    # (window_size, 2*num_cameras) for the measurements ([az0, el0, az1, el1])

    states = params.reshape(len(measurements), 6)

    # Prior residual
    residuals.extend((states[0] - prior_state) / prior_sigma)

    # Motion residuals
    for i in range(len(states) - 1):
        rm = motion_residual(states[i], states[i + 1], dt)
        residuals.extend(rm / motion_sigma)

    # Measurement residuals
    for state, measurement in zip(states, measurements):
        pred = h(state, cameras)
        res = measurement - pred
        res[0::2] = wrap(res[0::2])
        res[1::2] = wrap(res[1::2])
        residuals.extend(res / measurement_sigma)

    return np.array(residuals)


def optimize_window(
    states,
    measurements,
    cameras,
    dt=0.1,
    motion_sigma=0.5,
    measurement_sigma=np.deg2rad(2.0),
    prior_sigma=1.0,
):
    """
    states:
        shape (N,6)
    measurements:
        length N
    """

    prior_state = states[0].copy()

    result = least_squares(
        residuals,
        states.ravel(),
        method="trf",
        loss="huber",
        args=(
            measurements,
            cameras,
            prior_state,
            dt,
            motion_sigma,
            measurement_sigma,
            prior_sigma,
        ),
    )

    return result.x.reshape(-1, 6)
