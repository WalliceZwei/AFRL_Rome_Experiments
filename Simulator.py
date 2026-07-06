import numpy as np
from DataAssociation import MultipleCameraDataAssociation
from scipy.spatial.transform import Rotation
from RayMath import cone_intersection_center
from itertools import combinations

# Inherent "Noise" Components
# GPS Data is once per second (1 Hz) and is +- 5 m for horizontal, +- 10m for vertical
# Azimuth is probably like +- 3-5 degrees
# Confidence Reticle is adjustable, ignore it for now
# Assume stationary cameras for now, and tracking error is absorbed into azimuth/pitch

# in degrees
azimutherror = 2 * (np.pi / 180)  # 2 degrees in radians
pitcherror = 2 * (np.pi / 180)  # 2 degrees in radians

# gps error (x,y,z)

gps_xerror = 2
gps_yerror = 2
gps_zerror = 3.5

mean = np.array([0.0, 0.0, 0.0])
variance = np.array([gps_xerror**2, gps_yerror**2, gps_zerror**2])
cov_matrix = np.diag(variance)

mean_angle = np.array([0.0, 0.0])
variance_angle = np.array([azimutherror**2, pitcherror**2])
cov_matrix_angle = np.diag(variance_angle)


def compute_rmse(predicted, truth):
    predicted = np.array(predicted)
    truth = np.array(truth)

    rmse_list = []

    for i in range(predicted.shape[1]):
        rmse = np.sqrt(np.mean((predicted[:, i] - truth[:, i]) ** 2))
        rmse_list.append(float(rmse))

    return rmse_list


def single_path_ray_noiser(cameras, path_point):

    true_rays = path_point - cameras
    true_rays /= np.linalg.norm(true_rays, axis=1, keepdims=True)

    noise_components = np.random.multivariate_normal(
        mean=[0.0, 0.0, 0.0],
        cov=np.diag(
            [
                azimutherror**2,
                azimutherror**2,
                pitcherror**2,
            ]
        ),
        size=len(cameras),
    )
    rotations = Rotation.from_rotvec(noise_components)
    noisy_rays = rotations.apply(true_rays)

    return noisy_rays

def single_path_candidate_generator(cameras, cameras_rays):
    candidates = []
    radius_list = []
    intersecting_cameras = []
    for i, j in combinations(range(len(cameras)), 2):
        p0 = cameras[i]
        d = cameras_rays[i]
        q0 = cameras[j]
        e = cameras_rays[j]

        intersection, _, intersects, r1, r2 = cone_intersection_center(
            p0, d, np.deg2rad(3.0), q0, e, np.deg2rad(3.0)
        )
        if intersects:
            candidates.append(intersection)
            intersecting_cameras.append((i, j))
            radius_list.append(float(r1 + r2))

    return np.asarray(candidates), radius_list, intersecting_cameras


# true_drone_path_list is a list of functions that take time as input and output 3D position
# Assume two drone paths for now, but can be extended to N paths with some modifications to data association and candidate generation

# scanning_camera_path_list: list of callables t -> (3,) world position to look at
# These are independent of the drone paths — could be a search pattern, lawnmower, etc.

def multiple_paths(
    true_camera_pos_list,
    noisy_camera_pos_list,
    camera_path_assignments,
    true_path_point_list,
):
    # Regular Cameras
    num_paths = len(np.unique(camera_path_assignments))
    all_rays = np.zeros_like(true_camera_pos_list, dtype=float)
    for p in range(num_paths):
        inds = np.where(camera_path_assignments == p)[0]
        rays = single_path_ray_noiser(
            true_camera_pos_list[inds],
            true_path_point_list[p],
        )
        all_rays[inds] = rays

    all_candidates, all_radii, all_intersections = single_path_candidate_generator(
        noisy_camera_pos_list,
        all_rays,
    )
    return all_candidates, all_intersections, all_radii

# scanning_camera_path_list: list of callables t -> (3,) world position to look at
# These are independent of the drone paths — could be a search pattern, lawnmower, etc.

def simulator(
    true_camera_pos_list,
    camera_path_assignments,
    true_drone_path_list,
    totaltime,
    hz,
    hits=6,
    age=9,
    TENTATIVE_GATE_THRESHOLD=9.0,
    GATE_THRESHOLD=15.0,
    velocity_lam=0.0,
):

    truth = []
    predicted_drone_path = []
    noisy_drone_path = []
    time_stamps = []
    noisy_camera_pos_list = np.zeros_like(true_camera_pos_list)
    dt = 0
    initialized = False
    data_association = None

    for time_step in range(int(totaltime // (1 / hz))):
        time = (1 / hz) * time_step
        true_path_point_list = [path_func(time) for path_func in true_drone_path_list]
        dt += 1 / hz
        if time_step % hz == 0:
            samples = np.random.multivariate_normal(
                mean=mean, cov=cov_matrix, size=len(true_camera_pos_list)
            )
            noisy_camera_pos_list = true_camera_pos_list + samples

        candidates, intersecting_cameras, radius_list = multiple_paths(
            true_camera_pos_list,
            noisy_camera_pos_list,
            camera_path_assignments,
            true_path_point_list,
        )

        if len(candidates) > 0:
            if not initialized:
                initialized = True
                data_association = MultipleCameraDataAssociation(
                    intersecting_cameras,
                    len(true_camera_pos_list),
                    candidates,
                    radius_list,
            )
            else:
                data_association.update_tracks(
                    intersecting_cameras,
                    candidates,
                    radius_list,
                    dt,
                    hits=hits,
                    age=age,
                    TENTATIVE_GATE_THRESHOLD=TENTATIVE_GATE_THRESHOLD,
                    GATE_THRESHOLD=GATE_THRESHOLD,
                    velocity_lam=velocity_lam,
                )
            time_stamps.append(time)
            noisy_drone_path.append(candidates)
            predicted_drone_path.append(data_association.get_track_positions())
            truth.append(true_path_point_list)
            dt = 0

    return predicted_drone_path, noisy_drone_path, time_stamps
