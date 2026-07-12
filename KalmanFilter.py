import numpy as np
from scipy.stats import chi2
import numpy as np


def create_A(dt: float, tau: float) -> np.ndarray:
    """
    Singer model state transition matrix.
    Acceleration decays toward zero with time constant tau instead of
    persisting indefinitely (tau -> inf recovers the pure CA model).
    """
    alpha = 1.0 / max(tau, 1e-6)
    adt = alpha * dt

    if adt < 1e-6:
        # tau -> inf: falls back exactly to standard constant-acceleration model
        a_vel, a_pos, a_acc = dt, 0.5 * dt * dt, 1.0
    else:
        e = np.exp(-adt)
        a_pos = (adt - 1 + e) / (alpha**2)
        a_vel = (1 - e) / alpha
        a_acc = e

    A = np.eye(9)
    for k in range(3):
        A[k, 3 + k] = dt
        A[k, 6 + k] = a_pos
        A[3 + k, 6 + k] = a_vel
        A[6 + k, 6 + k] = a_acc
    return A


# def create_A(dt: float) -> np.ndarray:
#     h = 0.5 * dt * dt
#     return np.array(
#         [
#             [1, 0, 0, dt, 0, 0, h, 0, 0],
#             [0, 1, 0, 0, dt, 0, 0, h, 0],
#             [0, 0, 1, 0, 0, dt, 0, 0, h],
#             [0, 0, 0, 1, 0, 0, dt, 0, 0],
#             [0, 0, 0, 0, 1, 0, 0, dt, 0],
#             [0, 0, 0, 0, 0, 1, 0, 0, dt],
#             [0, 0, 0, 0, 0, 0, 1, 0, 0],
#             [0, 0, 0, 0, 0, 0, 0, 1, 0],
#             [0, 0, 0, 0, 0, 0, 0, 0, 1],
#         ],
#         dtype=float,
#     )

H_DEFAULT = np.array(
    [
        [1, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0, 0, 0],
    ],
    dtype=float,
)


def create_Q(var: float, dt: float) -> np.ndarray:
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt2 * dt2
    dt5 = dt4 * dt
    ppp = dt5 / 20 * var
    ppv = dt4 / 8 * var
    ppa = dt3 / 6 * var
    pvv = dt3 / 3 * var
    pva = dt2 / 2 * var
    paa = dt * var

    Q = np.zeros((9, 9))
    for k in range(3):
        Q[k, k] = ppp
        Q[k, 3 + k] = ppv
        Q[k, 6 + k] = ppa
        Q[3 + k, k] = ppv
        Q[3 + k, 3 + k] = pvv
        Q[3 + k, 6 + k] = pva
        Q[6 + k, k] = ppa
        Q[6 + k, 3 + k] = pva
        Q[6 + k, 6 + k] = paa

    return Q


R_DEFAULT = np.array([[200.0, 0.0, 0.0], [0.0, 200.0, 0.0], [0.0, 0.0, 200.0]])
P_DEFAULT = np.diag(
    [200.0, 200.0, 200.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0]
)
X_DEFAULT = np.zeros(9, dtype=float)

# Use a_prev and a from x_k-1|k-1 and x_k|k

# jerk = (acc - acc_prev) / dt
# jerk_norm = np.linalg.norm(jerk)


def update_Qvar(
    a_prev,
    a,
    dt,
    sigma_a2_prev,
    beta=0.02,
    eps=1e-6,
):
    jerk = (a - a_prev) / max(dt, eps)
    jerk_norm = np.linalg.norm(jerk)
    target_sigma_a2 = 1.0 + jerk_norm
    sigma_a2 = (1 - beta) * sigma_a2_prev + beta * target_sigma_a2
    return float(sigma_a2)


def update_R(R, innovation, alpha=0.03):
    innov_cov = np.outer(innovation, innovation)
    R_new = (1 - alpha) * R + alpha * innov_cov
    return R_new


class KalmanFilter:
    def __init__(self, P0=P_DEFAULT, R0=R_DEFAULT, sigma_a2=5.0, tau=2.0):
        self.tau = tau
        self.A = create_A(
            1.0, self.tau
        )  # default dt=1.0, will be updated in KalmanStep
        self.sigma_a2 = sigma_a2
        self.Q = create_Q(
            self.sigma_a2, 1.0
        )  # default dt=1.0, will be updated in KalmanStep
        self.R = R0
        self.P = P0
        self.x = X_DEFAULT.copy()
        self.H = H_DEFAULT
        self.initialized = False
        self.missed_count = 0
        # Initialization tracks
        self.age = 0
        self.hits = 0

    def predict(self, y, dt):
        if not self.initialized:
            self.initialized = True
            self.x = np.concatenate([y.copy(), np.zeros(6)])
            return self.P, self.x

        self.A = create_A(dt, self.tau)
        self.Q = create_Q(self.sigma_a2, dt)
        x_pred = self.A @ self.x
        P_pred = self.A @ self.P @ self.A.T + self.Q

        return P_pred, x_pred

    def innovation(self, y, dt):
        P_pred, x_pred = self.predict(y, dt)
        residual = y - self.H @ x_pred
        S = self.H @ P_pred @ self.H.T + self.R
        d2 = residual.T @ np.linalg.solve(S, residual)
        return residual, S, d2, P_pred, x_pred

    def update(self, y, dt):
        residual, S, _, P_pred, x_pred = self.innovation(y, dt)
        a_prev = self.x[6:9]
        K = P_pred @ self.H.T @ np.linalg.inv(S)
        x_new = x_pred + K @ residual
        P_new = (np.eye(len(self.P)) - K @ self.H) @ P_pred
        a_new = x_new[6:9]
        self.sigma_a2 = update_Qvar(a_prev, a_new, dt, self.sigma_a2)
        self.R = update_R(self.R, residual)
        self.x = x_new
        self.P = P_new

        return self.P, self.x

    def gate(self, y, dt, GATE_THRESHOLD=12.0):
        _, _, d2, _, _ = self.innovation(y, dt)
        return d2 < GATE_THRESHOLD

    def confidence_ellipsoid(self, confidence=0.90):
        P_pos = self.P[:3, :3]
        chi2_value = chi2.ppf(confidence, df=3)
        vals, vecs = np.linalg.eigh(P_pos)
        axes = np.sqrt(chi2_value * vals)
        return axes, vecs

    def confidence_radius(self, confidence=0.90):
        P_pos = self.P[:3, :3]
        # Convert confidence level to chi-square critical value (3 dimensions)
        chi2_value = chi2.ppf(confidence, df=3)
        vals = np.linalg.eigvalsh(P_pos)
        return np.sqrt(chi2_value * vals.max())
