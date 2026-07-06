import numpy as np
from RayMath import cone_intersection_center
from sklearn.covariance import MinCovDet
from itertools import combinations

# points is a (N,3) array


# def geometric_median(points, eps=1e-6, max_iter=100):
#     points = np.asarray(points, dtype=float)

#     y = points.mean(axis=0)

#     for _ in range(max_iter):
#         diff = points - y
#         dist = np.linalg.norm(diff, axis=1)

#         # if we hit a data point exactly
#         zero_idx = np.where(dist < eps)[0]
#         if len(zero_idx) > 0:
#             return points[zero_idx[0]]

#         weights = 1.0 / (dist + eps)

#         y_new = np.sum(points * weights[:, None], axis=0) / np.sum(weights)

#         if np.linalg.norm(y_new - y) < eps:
#             return y_new

#         y = y_new


#     return y

def geometric_median(points, eps=1e-6, max_iter=100):
    points = np.asarray(points, dtype=float)

    y = points.mean(axis=0)

    for _ in range(max_iter):
        distances = np.linalg.norm(points - y, axis=1)
        if not np.any(distances >= eps):
            return y

        w = 1 / (distances + eps)

        y_new = np.sum(points * w[:, None], axis=0) / np.sum(w)

        if np.linalg.norm(y_new - y) < eps:
            return y_new

        y = y_new

    return y

# def multiplecameras_3dpoint(cameras, cameras_rays):
#     candidates = []
#     weights = []

#     for i, j in combinations(range(len(cameras)), 2):
#         p0 = cameras[i]
#         d = cameras_rays[i]
#         q0 = cameras[j]
#         e = cameras_rays[j]

#         intersection, _, intersects, _, _ = cone_intersection_center(
#             p0, d, np.deg2rad(1.0), q0, e, np.deg2rad(1.0)
#         )
#         if intersects:
#             candidates.append(intersection)
#             weights.append(np.linalg.norm(p0 - q0))

#     if len(candidates) == 0:
#         return None

#     candidates = np.asarray(candidates)

#     if len(candidates) < 3:
#         return np.mean(candidates, axis=0)

#     return weighted_geometric_median(candidates, weights)


# mcd = MinCovDet(support_fraction=0.6).fit(intersections)
# center = mcd.location_

# chi2 confidence sphere
# dists_mahal = mcd.mahalanobis(intersections)
# mask_95 = dists_mahal < chi2.ppf(0.95, df=3)
# threshold = 2.5 * np.sqrt(np.trace(mcd.covariance_) / 3)


# let's use about 100???

# # give a numpy array (#cameras, 3) of cameras
# def RANSAC(cameras, cameras_rays, iterations=100):
#     for i in range(iterations):
#         random_indices = np.random.choice(cameras.shape[0], size=2, replace=False)
#         c1 = cameras[random_indices[0]]
#         c1_ray = cameras_rays[random_indices[0]]
#         c2 = cameras[random_indices[1]]
#         c2_ray = cameras_rays[random_indices[1]]

#         intersection_point =  ray_intersection_3d(c1, c1_ray, c2, c2_ray)

#         inliers =
#         pass

# import itertools

# # Suppose 'cameras' has 15 elements, and you need pairs (N=2)
# # itertools.combinations generates every unique pair deterministically
# best_inliers = 0
# best_model = None

# for c1, c2 in itertools.combinations(cameras, 2):
#     # 1. Fit your model using c1 and c2
#     model = fit_geometry(c1, c2)

#     # 2. Evaluate consensus against the rest of the dataset
#     inliers = count_inliers(model, cameras)

#     # 3. Track the champion
#     if inliers > best_inliers:
#         best_inliers = inliers
#         best_model = model
