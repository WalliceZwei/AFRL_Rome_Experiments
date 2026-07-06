package org.yourcompany.yourproject;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Set;

import org.ejml.simple.SimpleMatrix;
import static org.yourcompany.yourproject.MathHelpers.clusterMin;
import static org.yourcompany.yourproject.MathHelpers.modifiedDBSCANClustering;

public class MultipleCameraDataAssociation implements MultipleCameraFilter {

    private final ModelConfig cfg;
    private int cameraNum;
    private List<KalmanFilter> KFTracks = new ArrayList<>();
    private List<KalmanFilter> tentativeKFTracks = new ArrayList<>();

    private static class FilterResult {

        List<SimpleMatrix> measurements;
        List<Integer> indices;
        int[] usedCameraList;

        FilterResult(List<SimpleMatrix> x, List<Integer> y, int[] z) {
            this.measurements = x;
            this.indices = y;
            this.usedCameraList = z;
        }
    }

    /**
     * Creates a new DataAssociation tracker and performs an initial clustering
     * pass to seed tentative tracks from the first set of measurements.
     *
     * @param cfg model configuration (gate thresholds, missed count limits,
     * etc.)
     * @param cameraNum total number of cameras in the system
     * @param intersectingCameras list of camera-index pairs [i, j]
     * corresponding to each measurement
     * @param initialMeasurements initial 3D position measurements derived from
     * camera intersections
     * @param radiusData per-measurement search radius used for DBSCAN
     * clustering
     */
    public MultipleCameraDataAssociation(ModelConfig cfg, int cameraNum, List<int[]> intersectingCameras,
            List<SimpleMatrix> initialMeasurements, double[] radiusData) {
        this.cfg = cfg;
        this.cameraNum = cameraNum;
        clusterAndTrack(intersectingCameras, initialMeasurements, radiusData, 1.0);
    }

    private void clusterAndTrack(
            List<int[]> intersectingCameras,
            List<SimpleMatrix> initialMeasurements,
            double[] radiusData,
            double dt
    ) {
        int[] clusters = modifiedDBSCANClustering(initialMeasurements, radiusData);
        Set<Integer> uniqueClusters = new HashSet<>();
        for (int l : clusters) {
            uniqueClusters.add(l);
        }
        List<Integer> sortedClusters = new ArrayList<>(uniqueClusters);
        Collections.sort(sortedClusters, (a, b) -> {
            int sizeA = 0, sizeB = 0;
            for (int l : clusters) {
                if (l == a) {
                    sizeA++;
                }
                if (l == b) {
                    sizeB++;
                }
            }
            return Integer.compare(sizeB, sizeA);
        });
        int[] usedCameraList = new int[cameraNum];
        for (int cluster : sortedClusters) {
            List<Integer> idxList = new ArrayList<>();
            for (int i = 0; i < clusters.length; i++) {
                if (clusters[i] == cluster) {
                    idxList.add(i);
                }
            }
            int[] originalIdx = new int[idxList.size()];
            for (int i = 0; i < idxList.size(); i++) {
                originalIdx[i] = idxList.get(i);
            }
            FilterResult res = outlierFiltering(
                    usedCameraList,
                    intersectingCameras,
                    initialMeasurements,
                    originalIdx
            );
            usedCameraList = res.usedCameraList;
            if (!res.measurements.isEmpty()) {
                SimpleMatrix best = clusterMin(res.measurements);
                KalmanFilter kf = new KalmanFilter(this.cfg);
                kf.update(best, dt);
                tentativeKFTracks.add(kf);
            }
        }
    }

//    intersectingCameras is a list of tuples (forced)
    private FilterResult outlierFiltering(
            int[] usedCameraList,
            List<int[]> intersectingCameras,
            List<SimpleMatrix> measurements,
            int[] clusterIdx
    ) {
        List<SimpleMatrix> filteredMeasurements = new ArrayList<>();
        List<Integer> filteredIndices = new ArrayList<>();
        for (int clusterPoint : clusterIdx) {
            int[] cams = intersectingCameras.get(clusterPoint);
            int ind1 = cams[0];
            int ind2 = cams[1];
            if (usedCameraList[ind1] == 0 && usedCameraList[ind2] == 0) {
                filteredIndices.add(clusterPoint);
                filteredMeasurements.add(measurements.get(clusterPoint));
            }
        }
        for (int clusterPoint : filteredIndices) {
            int[] cams = intersectingCameras.get(clusterPoint);
            usedCameraList[cams[0]]++;
            usedCameraList[cams[1]]++;
        }
        return new FilterResult(filteredMeasurements, filteredIndices, usedCameraList);
    }

    private FilterResult outlierFilterSetup(
            boolean[] validMask,
            List<int[]> intersectingCameras,
            List<SimpleMatrix> measurements,
            int[] usedCameraList
    ) {
        List<Integer> unassigned = new ArrayList<>();
        for (int i = 0; i < validMask.length; i++) {
            if (validMask[i]) {
                int[] cams = intersectingCameras.get(i);
                usedCameraList[cams[0]]++;
                usedCameraList[cams[1]]++;
            } else {
                unassigned.add(i);
            }
        }
        int[] unassignedArray = new int[unassigned.size()];
        for (int i = 0; i < unassigned.size(); i++) {
            unassignedArray[i] = unassigned.get(i);
        }
        return outlierFiltering(
                usedCameraList,
                intersectingCameras,
                measurements,
                unassignedArray
        );
    }

    private SimpleMatrix computeAssociationMatrix(
            List<SimpleMatrix> measurements,
            List<KalmanFilter> tracks,
            double dt,
            double GATE_THRESHOLD
    ) {
        int M = measurements.size();
        int N = tracks.size();
        SimpleMatrix associationMatrix = new SimpleMatrix(M, N);
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                KalmanFilter KF = tracks.get(j);
                SimpleMatrix y = measurements.get(i);
                if (KF.gate(y, dt, GATE_THRESHOLD)) {
                    KalmanFilter.InnovationResult result = KF.innovation(y, dt);
                    associationMatrix.set(i, j, result.d2);
                } else {
                    associationMatrix.set(i, j, Double.POSITIVE_INFINITY);
                }
            }
        }
        return associationMatrix;
    }

    private void deleteLostTracks() {
        Iterator<KalmanFilter> it = KFTracks.iterator();
        while (it.hasNext()) {
            KalmanFilter kf = it.next();
            if (kf.getMissedCount() > cfg.maxMissed) {
                it.remove();
            }
        }
    }

    private boolean[] updateCurrentTracks(
            List<SimpleMatrix> measurements,
            double dt,
            double gateThreshold
    ) {
        if (KFTracks.isEmpty()) {
            return new boolean[measurements.size()];
        }
        SimpleMatrix associationMatrix = computeAssociationMatrix(measurements, KFTracks,
                dt, gateThreshold);
        int M = measurements.size();
        int N = KFTracks.size();
        int[] assignedTrack = new int[M];
        boolean[] validMask = new boolean[M];

        for (int i = 0; i < M; i++) {
            double best = Double.POSITIVE_INFINITY;
            int bestTrack = -1;
            for (int j = 0; j < N; j++) {
                double d = associationMatrix.get(i, j);
                if (d < best) {
                    best = d;
                    bestTrack = j;
                }
            }
            assignedTrack[i] = bestTrack;
            validMask[i] = best < Double.POSITIVE_INFINITY;
        }
        for (int j = 0; j < N; j++) {
            List<SimpleMatrix> clusterMeasurements = new ArrayList<>();
            for (int i = 0; i < M; i++) {
                if (validMask[i] && assignedTrack[i] == j) {
                    clusterMeasurements.add(measurements.get(i));
                }
            }
            KalmanFilter kf = KFTracks.get(j);
            if (!clusterMeasurements.isEmpty()) {
                kf.update(clusterMin(clusterMeasurements), dt);
                kf.setMissedCount(0);
            } else {
                kf.setMissedCount(kf.getMissedCount() + 1);
            }
        }
        return validMask;
    }

    private boolean[] updateTentativeTracks(
            List<SimpleMatrix> measurements,
            double dt,
            int hitThreshold,
            int ageThreshold,
            double gateThreshold
    ) {
        if (tentativeKFTracks.isEmpty()) {
            return new boolean[measurements.size()];
        }
        SimpleMatrix associationMatrix = computeAssociationMatrix(
                measurements,
                tentativeKFTracks,
                dt,
                gateThreshold
        );

        int M = measurements.size();
        int N = tentativeKFTracks.size();

        int[] assignedTrack = new int[M];
        boolean[] validMask = new boolean[M];

        for (int i = 0; i < M; i++) {
            double best = Double.POSITIVE_INFINITY;
            int bestTrack = -1;

            for (int j = 0; j < N; j++) {
                double d = associationMatrix.get(i, j);
                if (d < best) {
                    best = d;
                    bestTrack = j;
                }
            }

            assignedTrack[i] = bestTrack;
            validMask[i] = best < Double.POSITIVE_INFINITY;
        }

        List<KalmanFilter> stillTentative = new ArrayList<>();

        for (int j = 0; j < N; j++) {
            KalmanFilter kf = tentativeKFTracks.get(j);
            kf.incrementAge();
            List<SimpleMatrix> clusterMeasurements = new ArrayList<>();

            for (int i = 0; i < M; i++) {
                if (validMask[i] && assignedTrack[i] == j) {
                    clusterMeasurements.add(measurements.get(i));
                }
            }

            if (!clusterMeasurements.isEmpty()) {
                kf.update(clusterMin(clusterMeasurements), dt);
                kf.setMissedCount(0);
                kf.incrementHits();
            } else {
                kf.setMissedCount(kf.getMissedCount() + 1);
            }
            if (kf.getHits() >= hitThreshold && kf.getAge() <= ageThreshold) {
                KFTracks.add(kf);
            } else if (kf.getAge() < ageThreshold) {
                stillTentative.add(kf);
            }
        }
        tentativeKFTracks = stillTentative;
        return validMask;
    }

    public void updateTracks(
            List<int[]> intersectingCameras,
            List<SimpleMatrix> measurements,
            double[] radiusData,
            double dt
    ) {

        int hits = cfg.hitThreshold;
        int age = cfg.ageThreshold;
        double tentativeGateThreshold = cfg.tentativeGateThreshold;
        double gateThreshold = cfg.trackGateThreshold;
        boolean[] validMask = updateCurrentTracks(measurements, dt, gateThreshold);
        int[] usedCameraList = new int[cameraNum];
        FilterResult filtered = outlierFilterSetup(
                validMask,
                intersectingCameras,
                measurements,
                usedCameraList
        );
        List<Double> filteredRadius = new ArrayList<>();
        List<int[]> filteredCameras = new ArrayList<>();
        for (int idx : filtered.indices) {
            filteredRadius.add(radiusData[idx]);
            filteredCameras.add(intersectingCameras.get(idx));
        }
        boolean[] tentativeMask = updateTentativeTracks(
                filtered.measurements,
                dt,
                hits,
                age,
                tentativeGateThreshold
        );
        usedCameraList = new int[cameraNum];
        double[] filteredRadiusArray = new double[filteredRadius.size()];
        for (int i = 0; i < filteredRadius.size(); i++) {
            filteredRadiusArray[i] = filteredRadius.get(i);
        }
        FilterResult filtered2 = outlierFilterSetup(
                tentativeMask,
                filteredCameras,
                filtered.measurements,
                usedCameraList
        );
        List<Double> finalRadius = new ArrayList<>();
        List<int[]> finalCameras = new ArrayList<>();
        for (int idx : filtered2.indices) {
            finalRadius.add(filteredRadiusArray[idx]);
            finalCameras.add(filteredCameras.get(idx));
        }
        if (!filtered2.measurements.isEmpty()) {
            double[] finalRadiusArray = new double[finalRadius.size()];
            for (int i = 0; i < finalRadius.size(); i++) {
                finalRadiusArray[i] = finalRadius.get(i);
            }
            clusterAndTrack(finalCameras, filtered2.measurements, finalRadiusArray, dt);
        }
        deleteLostTracks();
    }

    public SimpleMatrix getTrackPositions() {
        int N = KFTracks.size();
        if (N == 0) {
            return new SimpleMatrix(0, 3);
        }
        SimpleMatrix out = new SimpleMatrix(N, 3);
        for (int i = 0; i < N; i++) {
            SimpleMatrix pos = KFTracks.get(i).getPos();
            out.setRow(i, 0, pos.get(0), pos.get(1), pos.get(2));
        }
        return out;
    }
}
