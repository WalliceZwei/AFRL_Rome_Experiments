import numpy as np
from KalmanFilter import KalmanFilter
from sklearn.cluster import DBSCAN

# tracks are the x_pred found in the Kalman Filter, which are the predicted states before measurement update

# This is multiple camera data association (nearest neighbor with gating)
# Give it an initial set of measurements

# For each initial measurement, also give the radius data (r1+r2), which we use for clustering (modified DBSCAN)
# radius_data is a list of floats, same length as initial_measurements

# Remember to do per track dt


def cluster_min(measurements):
    """Return the measurement closest to all others (medoid)."""
    if len(measurements) == 1:
        return measurements[0]
    dists = np.linalg.norm(measurements[:, None, :] - measurements[None, :, :], axis=-1)
    return measurements[np.argmin(dists.sum(axis=1))]


def modified_dbscan_clustering(initial_measurements, radius_data, min_samples=1):
    """
    initial_measurements : list of np.ndarray
        Initial 3D position measurements.
    radius_data : list of float
        Radius data (r1 + r2) for each initial measurement.
    min_samples : int
        DBSCAN min_samples parameter.
    """
    N = len(initial_measurements)
    D = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            p1, p2 = initial_measurements[i], initial_measurements[j]
            r1, r2 = radius_data[i], radius_data[j]
            d_ij = np.linalg.norm(p1 - p2)
            D[i, j] = D[j, i] = 0.0 if d_ij < (r1 + r2) else 20.0
    clusters = DBSCAN(eps=1.0, min_samples=min_samples, metric="precomputed").fit(D)
    return clusters


def outlier_filtering(
    used_camera_list, intersecting_cameras, measurements, cluster_indices
):

    measurements = np.asarray(measurements)
    cluster_measurements = measurements[cluster_indices]
    filtered_measurements = []
    filtered_indices = []

    for i, cluster_idx in enumerate(cluster_indices):
        ind1, ind2 = intersecting_cameras[cluster_idx]
        if used_camera_list[ind1] == 0 and used_camera_list[ind2] == 0:
            filtered_measurements.append(cluster_measurements[i])
            filtered_indices.append(cluster_idx)

    for cluster_idx in filtered_indices:
        ind1, ind2 = intersecting_cameras[cluster_idx]
        used_camera_list[ind1] += 1
        used_camera_list[ind2] += 1

    return filtered_measurements, filtered_indices, used_camera_list


# For each intersection, we need a list of tuples, the cameras used to intersect
class MultipleCameraDataAssociation:
    """Any function with _ before it is a private function, while without it, it is a public function"""

    def __init__(
        self, intersecting_cameras, camera_num, initial_measurements, radius_data
    ):
        self.camera_num = camera_num
        # self.clusters = modified_dbscan_clustering(initial_measurements, radius_data)
        self.KF_tracks = []
        self.tentative_tracks = []
        # self._cluster_and_track(intersecting_cameras, initial_measurements)

    def _cluster_and_track(self, intersecting_cameras, initial_measurements, dt=1.0):
        unique_clusters = np.unique(self.clusters.labels_)
        cluster_sizes = [np.sum(self.clusters.labels_ == c) for c in unique_clusters]
        sorted_clusters = [
            c for _, c in sorted(zip(cluster_sizes, unique_clusters), reverse=True)
        ]
        self.used_camera_list = [0] * self.camera_num
        for cluster in sorted_clusters:
            cluster_indices = np.where(self.clusters.labels_ == cluster)[0]
            filtered_measurements, _, self.used_camera_list = outlier_filtering(
                self.used_camera_list,
                intersecting_cameras,
                initial_measurements,
                cluster_indices,
            )
            if len(filtered_measurements) > 0:
                KF = KalmanFilter()
                KF.update(cluster_min(np.array(filtered_measurements)), dt)
                self.tentative_tracks.append(KF)

    # Remember to penalize velocity directions as well
    def _compute_association_matrix(
        self,
        measurements,
        dt,
        tracks,
        GATE_THRESHOLD=15.0,
        lam=0.0,
    ):
        association_matrix = np.full((len(measurements), len(tracks)), np.inf)
        for i, measurement in enumerate(measurements):
            for j, KF in enumerate(tracks):
                if KF.gate(measurement, dt, GATE_THRESHOLD):
                    pos_residual, _, distance, _, x_pred = KF.innovation(
                        measurement, dt
                    )
                    # Velo Check
                    vel = x_pred[3:6]
                    if np.linalg.norm(vel) > 0.1:
                        vel_dir = vel / np.linalg.norm(vel)
                        residual_dir = pos_residual / (
                            np.linalg.norm(pos_residual) + 1e-9
                        )
                        alignment = np.abs(np.dot(vel_dir, residual_dir))
                        vel_penalty = (1 - alignment) * lam
                    else:
                        vel_penalty = 0.0
                    association_matrix[i, j] = distance + vel_penalty
        return association_matrix

    def _outlier_filter_setup(
        self, valid_mask, intersecting_cameras, measurements, radius_data
    ):
        unassigned = np.where(~valid_mask)[0]
        previously_assigned = np.where(valid_mask)[0]
        for i in previously_assigned:
            ind1, ind2 = intersecting_cameras[i]
            self.used_camera_list[ind1] += 1
            self.used_camera_list[ind2] += 1
        filtered_measurements, filtered_idx, _ = outlier_filtering(
            self.used_camera_list, intersecting_cameras, measurements, unassigned
        )
        return (
            filtered_measurements,
            [radius_data[i] for i in filtered_idx],
            [intersecting_cameras[i] for i in filtered_idx],
        )

    # They should bound P (to not be too much)
    def _delete_lost_tracks(self, max_missed, max_trace_P=1e6):
        self.KF_tracks = [
            KF
            for KF in self.KF_tracks
            if KF.missed_count <= max_missed and np.trace(KF.P) < max_trace_P
        ]

    def _update_current_tracks(self, measurements, dt, GATE_THRESHOLD=15.0, lam=0.0):
        if len(self.KF_tracks) == 0:
            return np.zeros(len(measurements), dtype=bool)

        measurements = np.array(measurements)
        association_matrix = self._compute_association_matrix(
            measurements, dt, self.KF_tracks, GATE_THRESHOLD=GATE_THRESHOLD, lam=lam
        )
        assigned_track = np.argmin(association_matrix, axis=1)
        valid_mask = np.min(association_matrix, axis=1) < np.inf

        for j, KF in enumerate(self.KF_tracks):
            assigned_to_j = (assigned_track == j) & valid_mask
            if np.any(assigned_to_j):
                cluster_measurements = measurements[assigned_to_j]
                KF.update(cluster_min(cluster_measurements), dt)
                KF.missed_count = 0
            else:
                KF.missed_count += 1

        return valid_mask

    def _diagnostics(self, f_measurements, g_measurements):
        # print([KF.missed_count for KF in self.KF_tracks])
        # print([KF.P for KF in self.KF_tracks])
        # print([KF.R for KF in self.KF_tracks])
        print([KF.confidence_ellipsoid() for KF in self.KF_tracks])
        # print(
        #     "the total amount of tentative tracks created is"
        #     + str(self.tentative_tracks)
        # )
        # print("The length of f_measurements is" + str(len(f_measurements)))
        # print("The length of filtered_measurements is" + str(len(g_measurements)))

    def _update_tentative_tracks(
        self, measurements, dt, hit_threshold=6, age_threshold=9, GATE_THRESHOLD=9.0
    ):
        if len(self.tentative_tracks) == 0:
            return np.zeros(len(measurements), dtype=bool)
        measurements = np.asarray(measurements)

        association_matrix = self._compute_association_matrix(
            measurements, dt, self.tentative_tracks, GATE_THRESHOLD=GATE_THRESHOLD
        )
        assigned_track = np.argmin(association_matrix, axis=1)
        valid_mask = np.min(association_matrix, axis=1) < np.inf
        still_tentative = []

        for j, KF in enumerate(self.tentative_tracks):
            assigned_to_j = (assigned_track == j) & valid_mask
            KF.age += 1
            if np.any(assigned_to_j):
                cluster_measurements = measurements[assigned_to_j]
                KF.update(cluster_min(cluster_measurements), dt)
                KF.missed_count = 0
                KF.hits += 1
            else:
                KF.missed_count += 1
            if KF.hits >= hit_threshold and KF.age <= age_threshold:
                self.KF_tracks.append(KF)
            elif KF.age < age_threshold:
                still_tentative.append(KF)

        self.tentative_tracks = still_tentative
        return valid_mask

    # The user tunes hit_threshold, age_threshold, GATE_THRESHOLD, velocity_lam

    def update_tracks(
        self,
        intersecting_cameras,
        measurements,
        radius_data,
        dt,
        hits=6,
        age=9,
        TENTATIVE_GATE_THRESHOLD=9.0,
        GATE_THRESHOLD=15.0,
        velocity_lam=0.0,
    ):
        v_mask = self._update_current_tracks(
            measurements, dt, GATE_THRESHOLD=GATE_THRESHOLD, lam=velocity_lam
        )
        self.used_camera_list = [0] * self.camera_num
        f_measurements, f_radius_data, f_intersecting_cameras = (
            self._outlier_filter_setup(
                v_mask, intersecting_cameras, measurements, radius_data
            )
        )

        valid_mask = self._update_tentative_tracks(
            f_measurements,
            dt,
            GATE_THRESHOLD=TENTATIVE_GATE_THRESHOLD,
            hit_threshold=hits,
            age_threshold=age,
        )
        self.used_camera_list = [0] * self.camera_num
        g_measurements, g_radius_data, g_intersecting_cameras = (
            self._outlier_filter_setup(
                valid_mask, f_intersecting_cameras, f_measurements, f_radius_data
            )
        )
        if len(g_measurements) > 0:
            self.clusters = modified_dbscan_clustering(g_measurements, g_radius_data)
            # print(self.clusters.labels_)  # print statement
            self._cluster_and_track(g_intersecting_cameras, g_measurements)
        self._diagnostics(f_measurements, g_measurements)
        # experimental
        self._delete_lost_tracks(max_missed=5)

    def get_track_positions(self):
        """Extracts the 3D positions of all current Kalman Filter tracks."""
        if not self.KF_tracks:
            return np.empty((0, 3))
        return np.array([KF.x[:3] for KF in self.KF_tracks])

    # add/register new cameras to the Kalman Filter
