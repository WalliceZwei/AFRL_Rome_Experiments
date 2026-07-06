package org.yourcompany.yourproject;
import org.ejml.simple.SimpleMatrix;

public class KalmanFilter implements SingleCameraFilter {

    private static final SimpleMatrix H_DEFAULT = new SimpleMatrix(new double[][]{
        {1.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 1.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 1.0, 0.0, 0.0, 0.0}
    });

    private static SimpleMatrix createA(double dt) {
        return new SimpleMatrix(new double[][]{
            {1.0, 0.0, 0.0, dt, 0.0, 0.0},
            {0.0, 1.0, 0.0, 0.0, dt, 0.0},
            {0.0, 0.0, 1.0, 0.0, 0.0, dt},
            {0.0, 0.0, 0.0, 1.0, 0.0, 0.0},
            {0.0, 0.0, 0.0, 0.0, 1.0, 0.0},
            {0.0, 0.0, 0.0, 0.0, 0.0, 1.0}
        });
    }

    private static SimpleMatrix createQ(double var, double dt) {

        double dt2 = dt * dt;
        double dt3 = dt2 * dt;
        double dt4 = dt2 * dt2;

        return new SimpleMatrix(new double[][]{
            {dt4 / 4 * var, 0, 0, dt3 / 2 * var, 0, 0},
            {0, dt4 / 4 * var, 0, 0, dt3 / 2 * var, 0},
            {0, 0, dt4 / 4 * var, 0, 0, dt3 / 2 * var},
            {dt3 / 2 * var, 0, 0, dt2 * var, 0, 0},
            {0, dt3 / 2 * var, 0, 0, dt2 * var, 0},
            {0, 0, dt3 / 2 * var, 0, 0, dt2 * var}
        });
    }

    private static class PredictionResult {

        SimpleMatrix PPred;
        SimpleMatrix xPred;

        PredictionResult(SimpleMatrix PPred, SimpleMatrix xPred) {
            this.PPred = PPred;
            this.xPred = xPred;
        }
    }

    public static class InnovationResult {

        SimpleMatrix residual;
        SimpleMatrix S;
        double d2;
        SimpleMatrix PPred;
        SimpleMatrix xPred;

        InnovationResult(SimpleMatrix residual,
                SimpleMatrix S,
                double d2,
                SimpleMatrix PPred,
                SimpleMatrix xPred) {
            this.residual = residual;
            this.S = S;
            this.d2 = d2;
            this.PPred = PPred;
            this.xPred = xPred;
        }
    }

    private final ModelConfig cfg;
    private double sigma_a2;
    private SimpleMatrix R;
    private SimpleMatrix P;  // covariance
    private SimpleMatrix x;  // state
    private int missedCount = 0;
    private int hits = 0;
    private int age = 0;
    private boolean initialized = false;

    private void updateQ(SimpleMatrix v_prev, SimpleMatrix v, double dt, double beta) {
        SimpleMatrix acc = v.minus(v_prev).divide(dt);
        double accNorm = acc.normF();
        double targetSigmaA2 = (1.0 + accNorm);
        this.sigma_a2 = (1.0 - beta) * sigma_a2 + beta * targetSigmaA2;
    }

    private void updateR(SimpleMatrix residual, double alpha) {
        SimpleMatrix innov_cov = residual.mult(residual.transpose());
        this.R = R.scale(1.0 - alpha).plus(innov_cov.scale(alpha));
    }

    /**
     * Creates a new KalmanFilter initialized with the provided model
     * configuration. Sets the initial process noise variance, measurement noise
     * covariance, and state covariance from the configuration. The filter state
     * is uninitialized until the first call to step
     *
     * @param cfg model configuration containing initial covariance matrices and
     * adaptive filter tuning parameters
     */
    public KalmanFilter(ModelConfig cfg) {
        this.cfg = cfg;
        this.sigma_a2 = cfg.sigmaA2Init;
        this.R = cfg.R0;
        this.P = cfg.P0;
    }

    private PredictionResult predict(SimpleMatrix y, double dt) {
        if (!initialized) {
            x = new SimpleMatrix(6, 1);
            x.insertIntoThis(0, 0, y);
            initialized = true;
            return new PredictionResult(P, x);
        }
        SimpleMatrix A = createA(dt);
        SimpleMatrix Q = createQ(sigma_a2, dt);
        SimpleMatrix PPred = A.mult(P).mult(A.transpose()).plus(Q);
        SimpleMatrix xPred = A.mult(x);
        return new PredictionResult(PPred, xPred);
    }

    public InnovationResult innovation(SimpleMatrix y, double dt) {
        PredictionResult pred = predict(y, dt);
        SimpleMatrix residual = y.minus(H_DEFAULT.mult(pred.xPred));
        SimpleMatrix S = H_DEFAULT.mult(pred.PPred).mult(H_DEFAULT.transpose()).plus(R);
        // d² = rᵀ S⁻¹ r
        SimpleMatrix SinvResidual = S.solve(residual);
        double d2 = residual.transpose().dot(SinvResidual);
        return new InnovationResult(residual, S, d2, pred.PPred, pred.xPred
        );
    }

    public void update(SimpleMatrix y, double dt) {

        InnovationResult result = innovation(y, dt);
        if (result.xPred == x && x.getNumRows() == 6 && age == 0) {
            return;
        }
        SimpleMatrix vPrev = x.extractMatrix(3, 6, 0, 1);
        SimpleMatrix K = result.PPred.mult(H_DEFAULT.transpose()).mult(result.S.invert());
        SimpleMatrix xNew = result.xPred.plus(K.mult(result.residual));
        SimpleMatrix I = SimpleMatrix.identity(6);
        SimpleMatrix PNew = I.minus(K.mult(H_DEFAULT)).mult(result.PPred);
        SimpleMatrix vNew = xNew.extractMatrix(3, 6, 0, 1);

        updateQ(vPrev, vNew, dt, cfg.qAdaptBeta);
        updateR(result.residual, cfg.rAdaptAlpha);
        x = xNew;
        P = PNew;
    }

    public SimpleMatrix getCovariance() {
        return P;
    }

    public SimpleMatrix getState() {
        return x;
    }

    public SimpleMatrix getPos() {
        return x.extractMatrix(0, 3, 0, 1);
    }

    public SimpleMatrix getVelo() {
        return x.extractMatrix(3, 6, 0, 1);
    }

    public int getMissedCount() {
        return missedCount;
    }

    public int getAge() {
        return age;
    }

    public int getHits() {
        return hits;
    }

    public void setMissedCount(int numMissed) {
        missedCount = numMissed;
    }

    public void incrementAge() {
        age += 1;
    }

    public void incrementHits() {
        hits += 1;
    }

    public boolean gate(SimpleMatrix y, double dt, double gateThreshold) {
        InnovationResult result = innovation(y, dt);
        return result.d2 < gateThreshold;
    }
}
