package org.yourcompany.yourproject;

import java.util.ArrayList;
import java.util.List;

import org.ejml.simple.SimpleMatrix;

import smile.clustering.DBSCAN;
import smile.math.distance.Distance;

public class MathHelpers {

    public static SimpleMatrix clusterMin(List<SimpleMatrix> measurements) {
        int n = measurements.size();
        if (n == 1) {
            return measurements.get(0);
        }
        double bestDist = Double.POSITIVE_INFINITY;
        int best = 0;
        for (int i = 0; i < n; i++) {
            SimpleMatrix p = measurements.get(i);
            double total = 0;
            for (int j = 0; j < n; j++) {
                total += p.minus(measurements.get(j)).normF();
            }
            if (total < bestDist) {
                bestDist = total;
                best = i;
            }
        }
        return measurements.get(best);
    }

    public static class Measurement {

        public SimpleMatrix position;
        public double radius;

        public Measurement(SimpleMatrix position, double radius) {
            this.position = position;
            this.radius = radius;
        }
    }

    private static List<Measurement> createMeasurements(
            List<SimpleMatrix> initialMeasurements,
            double[] radiusData) {
        List<Measurement> measurements = new ArrayList<>(initialMeasurements.size());
        for (int i = 0; i < initialMeasurements.size(); i++) {
            measurements.add(new Measurement(initialMeasurements.get(i), radiusData[i]));
        }
        return measurements;
    }

    public static int[] modifiedDBSCANClustering(
            List<SimpleMatrix> initialMeasurements,
            double[] radiusData) {
        List<Measurement> measurements = createMeasurements(initialMeasurements, radiusData);
        Measurement[] data = measurements.toArray(new Measurement[0]);
        Distance<Measurement> distance = (a, b) -> {
            double euclidean = a.position.minus(b.position).normF();
            return euclidean < (a.radius + b.radius) ? 0.0 : 20.0;
        };
        DBSCAN<Measurement> model = DBSCAN.fit(data, distance, 1, 1.0);
        return model.y;
    }
}
