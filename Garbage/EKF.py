import numpy as np


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# EKF
def h(x, cameras):
    px, py, pz = x[:3]
    z = []

    for cx, cy, cz in cameras:
        dx = px - cx
        dy = py - cy
        dz = pz - cz

        az = np.arctan2(dx, dy)  # YOUR CONVENTION
        el = np.arctan2(dz, np.sqrt(dx * dx + dy * dy))

        z.extend([az, el])

    return np.array(z)


def H_camera(dx, dy, dz, eps=1e-9):
    rho2 = dx * dx + dy * dy + eps
    rho = np.sqrt(rho2)
    r2 = rho2 + dz * dz + eps

    H = np.zeros((2, 3))

    # azimuth = atan2(dx, dy)
    H[0, 0] = dy / rho2
    H[0, 1] = -dx / rho2
    H[0, 2] = 0.0

    # elevation
    H[1, 0] = -(dx * dz) / (rho * r2)  # rho · r²
    H[1, 1] = -(dy * dz) / (rho * r2)
    H[1, 2] = rho / r2

    return H


def H_jacobian(x, cameras):
    px, py, pz = x[:3]
    H_all = []

    for cx, cy, cz in cameras:
        dx = px - cx
        dy = py - cy
        dz = pz - cz

        H_cam = H_camera(dx, dy, dz)

        H_block = np.zeros((2, 6))
        H_block[:, :3] = H_cam

        H_all.append(H_block)

    return np.vstack(H_all)


def EKFStep(A, Q, R, P, x, y, cameras, resid_flag=False):

    # -------- Predict --------
    x_pred = A @ x
    P_pred = A @ P @ A.T + Q

    # -------- Measurement --------
    z_pred = h(x_pred, cameras)
    H = H_jacobian(x_pred, cameras)

    # innovation
    residual = y - z_pred

    # wrap angles (critical)
    residual[0::2] = wrap(residual[0::2])  # azimuths
    residual[1::2] = wrap(residual[1::2])  # elevations

    if resid_flag:
        return residual

    # -------- Update --------
    S = H @ P_pred @ H.T + R
    d2 = residual.T @ np.linalg.solve(S, residual)
    w = min(1.0, 12.0 / d2) ** 2
    K = P_pred @ H.T @ np.linalg.inv(S)  # Kalman gain
    K *= w

    x_new = x_pred + K @ residual

    P_new = (np.eye(len(x)) - K @ H) @ P_pred

    return P_new, x_new
