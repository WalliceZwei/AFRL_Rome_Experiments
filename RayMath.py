import numpy as np

# p0 + t*d = q0 + s*e

def ray_intersection_3d(p0, d, q0, e, eps=1e-9):
    """
    Find the closest point between two 3D rays.
    p0 + t*d and q0 + s*e
    Returns the midpoint of the closest approach segment.
    """
    d = d / np.linalg.norm(d)
    e = e / np.linalg.norm(e)

    r = p0 - q0
    a = d @ d  # always 1 if normalized
    b = d @ e
    c = e @ e  # always 1 if normalized
    f = d @ r
    g = e @ r

    denom = a * c - b * b  # 0 if parallel

    if abs(denom) < eps:
        # Parallel rays — closest point along p0+t*d to q0
        t = f / a
        s = 0.0
    else:
        t = (b * g - c * f) / denom
        s = (a * g - b * f) / denom

    if t < 0 or s < 0:
        return None, np.inf

    closest_on_p = p0 + t * d
    closest_on_q = q0 + s * e

    return (closest_on_p + closest_on_q) / 2, np.linalg.norm(
        closest_on_p - closest_on_q
    )

# theta = np.deg2rad(0.156)
# theta = np.deg2rad(1.5)

def cone_intersection_center(
    p0,
    d,
    theta1,
    q0,
    e,
    theta2,
    eps=1e-9,
):
    """
    Compute overlap between two conical beams.

    Beam 1:
        apex p0
        axis d
        half-angle theta1 (radians)

    Beam 2:
        apex q0
        axis e
        half-angle theta2 (radians)

    Returns
    -------
    center : np.ndarray
        Midpoint of closest approach between ray axes.

    separation : float
        Distance between closest points on the ray axes.

    intersects : bool
        Whether the cones overlap at the closest approach.

    r1_local : float
        Cone-1 radius at closest point.

    r2_local : float
        Cone-2 radius at closest point.
    """

    p0 = np.asarray(p0, dtype=float)
    q0 = np.asarray(q0, dtype=float)

    d = np.asarray(d, dtype=float)
    e = np.asarray(e, dtype=float)

    d /= np.linalg.norm(d)
    e /= np.linalg.norm(e)

    r = p0 - q0

    a = np.dot(d, d)
    b = np.dot(d, e)
    c = np.dot(e, e)
    f = np.dot(d, r)
    g = np.dot(e, r)

    denom = a * c - b * b

    if abs(denom) < eps:
        t = max(0.0, -f / a)
        s = 0.0
    else:
        t = (b * g - c * f) / denom
        s = (a * g - b * f) / denom

        t = max(0.0, t)
        s = max(0.0, s)

    closest_on_p = p0 + t * d
    closest_on_q = q0 + s * e

    separation = np.linalg.norm(closest_on_p - closest_on_q)

    center = (closest_on_p + closest_on_q) / 2.0

    # Cone radii at closest approach
    r1_local = t * np.tan(theta1)
    r2_local = s * np.tan(theta2)

    intersects = separation <= (r1_local + r2_local)

    return (
        center,
        separation,
        intersects,
        r1_local,
        r2_local,
    )

# Two rays that almost intersect at (1, 1, 1)
p0 = np.array([0.0, 0.0, 0.0])
d = np.array([1.0, 1.0, 1.0])

q0 = np.array([1.0, 0.0, 0.0])  # slight offset to prevent exact intersection
e = np.array([-1.0, 1.0, 0.9])

point, dist = ray_intersection_3d(p0, d, q0, e)
# print(f"Closest point: {point}")
# print(f"Distance between rays at closest approach: {dist:.6f}")
