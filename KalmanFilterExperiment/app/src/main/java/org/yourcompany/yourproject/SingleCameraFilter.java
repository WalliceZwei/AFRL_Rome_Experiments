package org.yourcompany.yourproject;

import org.ejml.simple.SimpleMatrix;

public interface SingleCameraFilter {

    /**
     * Incorporates a new measurement and advances the filter state forward by
     * dt seconds.
     *
     * @param y the 3D position measurement (3×1 matrix)
     * @param dt time delta since the last update, in seconds
     */
    void update(SimpleMatrix y, double dt);

    /**
     * Returns the current 3D position estimate.
     *
     * @return a 3×1 matrix containing [x, y, z]
     */
    SimpleMatrix getPos();

    /**
     * Returns the current 3D velocity estimate.
     *
     * @return a 3×1 matrix containing [vx, vy, vz]
     */
    SimpleMatrix getVelo();

    /**
     * Returns the full internal state vector of the filter.
     *
     * @return the state as a column matrix; layout is implementation-defined
     */
    SimpleMatrix getState();

    /**
     * Returns whether a given measurement is close enough to this track's
     * predicted state to be considered a valid association candidate.
     *
     * @param y the 3D position measurement (3×1 matrix)
     * @param dt time delta since the last update, in seconds
     * @param gateThreshold maximum allowable distance metric
     * (implementation-defined)
     * @return true if the measurement falls within the gate, false otherwise
     */
    boolean gate(SimpleMatrix y, double dt, double gateThreshold);
}
