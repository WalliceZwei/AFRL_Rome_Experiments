package org.yourcompany.yourproject;

import org.ejml.simple.SimpleMatrix;

public class ModelConfig {

    public static final SimpleMatrix P_DEFAULT = new SimpleMatrix(new double[][]{
        {200.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 200.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 200.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 1000.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, 1000.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.0, 1000.0}
    });
    public static final SimpleMatrix R_DEFAULT = new SimpleMatrix(new double[][]{
        {200.0, 0.0, 0.0},
        {0.0, 200.0, 0.0},
        {0.0, 0.0, 200.0}
    });
    public final double sigmaA2Init;
    // adaptive noise update rates
    public final double qAdaptBeta;
    public final double rAdaptAlpha;
    // gating
    public final double trackGateThreshold;
    public final double tentativeGateThreshold;
    public final int hitThreshold;
    public final int ageThreshold;
    public final int maxMissed;

    // initial covariances
    public final SimpleMatrix P0;
    public final SimpleMatrix R0;

    /**
     * Creates a fully configured ModelConfig with explicit values for all
     * parameters. For most use cases, prefer {@link #defaults()} unless
     * specific tuning is required.
     *
     * <p>
     * Example:
     * <pre>{@code
     * ModelConfig cfg = new ModelConfig(
     *         5.0,   // sigmaA2Init
     *         0.05,  // qAdaptBeta
     *         0.02,  // rAdaptAlpha
     *         15.0,  // trackGateThreshold
     *         9.0,   // tentativeGateThreshold
     *         6,     // hitThreshold
     *         9,     // ageThreshold
     *         10,    // maxMissed
     *         ModelConfig.P_DEFAULT,
     *         ModelConfig.R_DEFAULT
     * );
     * }</pre>
     *
     * @param sigmaA2Init initial process noise variance for acceleration
     * @param qAdaptBeta learning rate for adaptive process noise updates (0–1)
     * @param rAdaptAlpha learning rate for adaptive measurement noise updates
     * (0–1)
     * @param trackGateThreshold Mahalanobis distance squared threshold for
     * confirmed tracks
     * @param tentativeGateThreshold Mahalanobis distance squared threshold for
     * tentative tracks
     * @param hitThreshold number of hits required to promote a tentative track
     * to confirmed
     * @param ageThreshold maximum age in cycles before a tentative track is
     * discarded
     * @param maxMissed maximum consecutive missed detections before a confirmed
     * track is dropped
     * @param P0 initial state covariance matrix (6×6)
     * @param R0 initial measurement noise covariance matrix (3×3)
     */
    public ModelConfig(
            double sigmaA2Init,
            double qAdaptBeta,
            double rAdaptAlpha,
            double trackGateThreshold,
            double tentativeGateThreshold,
            int hitThreshold,
            int ageThreshold,
            int maxMissed,
            SimpleMatrix P0,
            SimpleMatrix R0
    ) {
        this.sigmaA2Init = sigmaA2Init;
        this.qAdaptBeta = qAdaptBeta;
        this.rAdaptAlpha = rAdaptAlpha;
        this.trackGateThreshold = trackGateThreshold;
        this.tentativeGateThreshold = tentativeGateThreshold;
        this.ageThreshold = ageThreshold;
        this.hitThreshold = hitThreshold;
        this.maxMissed = maxMissed;
        this.P0 = P0;
        this.R0 = R0;
    }

    /**
     * Returns a ModelConfig populated with default tuning parameters suitable
     * for most tracking scenarios. Uses {@link #P_DEFAULT} and
     * {@link #R_DEFAULT} for initial covariances.
     *
     * <p>
     * Example:
     * <pre>{@code
     * ModelConfig cfg = ModelConfig.defaults();
     * }</pre>
     *
     * @return a ModelConfig with default values
     */
    public static ModelConfig defaults() {
        return new ModelConfig(
                5.0,
                0.05,
                0.02,
                15.0,
                9.0,
                6,
                9,
                10,
                P_DEFAULT,
                R_DEFAULT
        );
    }
}
