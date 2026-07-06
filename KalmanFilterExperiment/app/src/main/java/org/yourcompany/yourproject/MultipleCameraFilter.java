package org.yourcompany.yourproject;

import java.util.List;

import org.ejml.simple.SimpleMatrix;

public interface MultipleCameraFilter {

    /**
     * Update all tracks (confirmed and tentative) with a new set of
     * measurements.
     *
     * @param intersectingCameras list of camera-index pairs for each
     * measurement
     * @param measurements 3D position measurements from camera intersections
     * @param radiusData search radius per measurement for clustering
     * @param dt time delta since last update
     */
    void updateTracks(
            List<int[]> intersectingCameras,
            List<SimpleMatrix> measurements,
            double[] radiusData,
            double dt
    );

    /**
     * Returns the current confirmed track positions as an N×3 matrix (x, y, z
     * per row). Returns an empty 0×3 matrix if no tracks are confirmed yet.
     */
    SimpleMatrix getTrackPositions();
}
