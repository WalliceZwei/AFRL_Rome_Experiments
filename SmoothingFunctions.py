import numpy as np
from scipy import interpolate
from scipy.interpolate import CubicSpline, UnivariateSpline, splprep, splev
from skmisc.loess import loess
from skimage.restoration import denoise_tv_chambolle

class SmoothingSpline1D:
    def __init__(self, t, y, lam=1.0):
        self.t = np.asarray(t, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.n = len(t)
        self.lam = lam

        self._fit()

    def _fit(self):
        n = self.n
        t = self.t
        y = self.y
        lam = self.lam

        # Build second-difference matrix D (n-2 x n rows)
        D = np.zeros((n - 2, n))
        for i in range(n - 2):
            dt1 = t[i + 1] - t[i]
            dt2 = t[i + 2] - t[i + 1]
            D[i, i] = 1.0 / dt1
            D[i, i + 1] = -1.0 / dt1 - 1.0 / dt2
            D[i, i + 2] = 1.0 / dt2

        # Normal equations: (I + lam * D^T D) c = y
        A = np.eye(n) + lam * (D.T @ D)
        self.coeff = np.linalg.solve(A, y)

    def eval(self, t_new):
        cs = CubicSpline(self.t, self.coeff)
        return cs(np.asarray(t_new, dtype=float))


def CustomSpline(x_list, y_list, z_list, t_list, lam=10):
    valid = (
        np.isfinite(x_list)
        & np.isfinite(y_list)
        & np.isfinite(z_list)
        & np.isfinite(t_list)
    )
    x_list = x_list[valid]
    y_list = y_list[valid]
    z_list = z_list[valid]
    t_list = t_list[valid]
    total_frames = int((t_list[-1] - t_list[0]) / (1 / 60))

    sx = SmoothingSpline1D(t_list, x_list, lam)
    sy = SmoothingSpline1D(t_list, y_list, lam)
    sz = SmoothingSpline1D(t_list, z_list, lam)

    t_fine = np.linspace(t_list[0], t_list[-1], total_frames)

    x_smooth = sx.eval(t_fine)
    y_smooth = sy.eval(t_fine)
    z_smooth = sz.eval(t_fine)
    return x_smooth, y_smooth, z_smooth


def BasicCubicSpline(x_list, y_list, z_list, t_list):
    valid = (
        np.isfinite(x_list)
        & np.isfinite(y_list)
        & np.isfinite(z_list)
        & np.isfinite(t_list)
    )
    x_list = x_list[valid]
    y_list = y_list[valid]
    z_list = z_list[valid]
    t_list = t_list[valid]
    total_frames = int((t_list[-1] - t_list[0]) / (1 / 60))
    cs_x = CubicSpline(t_list, x_list)
    cs_y = CubicSpline(t_list, y_list)
    cs_z = CubicSpline(t_list, z_list)
    t_fine = np.linspace(t_list[0], t_list[-1], total_frames)
    return cs_x(t_fine), cs_y(t_fine), cs_z(t_fine)

def TVCubicSpline(x_list, y_list, z_list, t_list, weight=0.1):

    valid = (
        np.isfinite(x_list)
        & np.isfinite(y_list)
        & np.isfinite(z_list)
        & np.isfinite(t_list)
    )

    x_list = x_list[valid]
    y_list = y_list[valid]
    z_list = z_list[valid]
    t_list = t_list[valid]

    # IMPORTANT: TV denoising is done per coordinate
    x_d = denoise_tv_chambolle(x_list, weight=weight)
    y_d = denoise_tv_chambolle(y_list, weight=weight)
    z_d = denoise_tv_chambolle(z_list, weight=weight)

    # cubic splines on denoised signal
    cs_x = CubicSpline(t_list, x_d)
    cs_y = CubicSpline(t_list, y_d)
    cs_z = CubicSpline(t_list, z_d)

    total_frames = int((t_list[-1] - t_list[0]) / (1 / 60))
    t_fine = np.linspace(t_list[0], t_list[-1], total_frames)

    return cs_x(t_fine), cs_y(t_fine), cs_z(t_fine)


def SmoothSpline(x_list, y_list, z_list, t_list, lam=1):
    valid = (
        np.isfinite(x_list)
        & np.isfinite(y_list)
        & np.isfinite(z_list)
        & np.isfinite(t_list)
    )
    x_list = x_list[valid]
    y_list = y_list[valid]
    z_list = z_list[valid]
    t_list = t_list[valid]
    total_frames = int((t_list[-1] - t_list[0]) / (1 / 60))
    cs_x = UnivariateSpline(t_list, x_list, s=lam * len(t_list))
    cs_y = UnivariateSpline(t_list, y_list, s=lam * len(t_list))
    cs_z = UnivariateSpline(t_list, z_list, s=lam * len(t_list))
    t_fine = np.linspace(t_list[0], t_list[-1], total_frames)
    return cs_x(t_fine), cs_y(t_fine), cs_z(t_fine)


def LOESS(x_list, y_list, z_list, t_list, frac=0.3):
    valid = (
        np.isfinite(x_list)
        & np.isfinite(y_list)
        & np.isfinite(z_list)
        & np.isfinite(t_list)
    )
    x_list = x_list[valid]
    y_list = y_list[valid]
    z_list = z_list[valid]
    t_list = t_list[valid]
    total_frames = int((t_list[-1] - t_list[0]) / (1 / 60))
    t_fine = np.linspace(t_list[0], t_list[-1], total_frames)

    def predict(vals):
        l = loess(t_list, vals)
        l.model.degree = 2  # 1 = linear (default), 2 = quadratic
        l.model.span = frac  # equivalent to bandwidth/frac
        l.fit()
        return l.predict(t_fine).values

    return predict(x_list), predict(y_list), predict(z_list)


def SmoothSplineParametric(x_list, y_list, z_list, t_list, lam=1):
    valid = (
        np.isfinite(x_list)
        & np.isfinite(y_list)
        & np.isfinite(z_list)
        & np.isfinite(t_list)
    )
    x_list, y_list, z_list, t_list = (
        x_list[valid],
        y_list[valid],
        z_list[valid],
        t_list[valid],
    )

    # splprep requires at least k+1 points (k=3 by default, so min 4)
    if len(t_list) < 4:
        raise ValueError(f"Not enough valid points: {len(t_list)}")

    # splprep requires no duplicate parameter values
    _, unique_idx = np.unique(t_list, return_index=True)
    x_list, y_list, z_list, t_list = (
        x_list[unique_idx],
        y_list[unique_idx],
        z_list[unique_idx],
        t_list[unique_idx],
    )

    # splprep requires no duplicate points in space (consecutive identical xyz)
    pts = np.stack([x_list, y_list, z_list], axis=1)
    not_duplicate = np.ones(len(pts), dtype=bool)
    not_duplicate[1:] = np.any(pts[1:] != pts[:-1], axis=1)
    x_list, y_list, z_list, t_list = (
        x_list[not_duplicate],
        y_list[not_duplicate],
        z_list[not_duplicate],
        t_list[not_duplicate],
    )

    total_frames = int((t_list[-1] - t_list[0]) / (1 / 60))
    t_fine = np.linspace(0, 1, total_frames)  # splprep uses 0-1 parametric u, not t

    tck, u = splprep([x_list, y_list, z_list], s=lam * len(t_list))
    x_out, y_out, z_out = splev(t_fine, tck)
    return x_out, y_out, z_out





