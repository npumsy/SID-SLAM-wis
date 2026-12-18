
#include "../../include/trackingFrontEnd.h"
#include "../../utils/SIDProf.h"
#include "../../include/SensorFusion.h"
#include "../../include/StereoDepth.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

void IDNav::TrackingFrontEnd::trackFrame(){
    try {

        {
        SIDProf::Scoped _sp("trk_init");
        initTracking();
        // 3 fps constant-velocity prediction of the initial pose (guarded by dt range).
        predictTrackedPose();
        motionEstimator->getSpeedEstimate(speed, speedCovInv, trackedFrame->grayImgTs);
        }

        const Pose predictedPose = trackedFrame->pose;
        {
        SIDProf::Scoped _sp("trk_trackfeat");
        pointSelector->trackFeatures(trackedFrame, keyframesForTracking, refKeyframe_hc, speed);
        }

        bool poseRejected = false;
        // With sparse keyframes the reference can be up to ~10 frames / 3 m away;
        // when only a marginal fraction of its features matched, the photometric
        // tracker is about to fail its inlier gate. Skip it and use the (accurate
        // IMU/wheel/star) predicted pose through the fallback path instead of
        // triggering a handled Tracker exception.
        static const float trackerMinFeatureRatio = [](){
            const char* e = std::getenv("SID_TRACKER_MIN_RATIO");
            const double v = e ? std::atof(e) : 0.0;   // 0 = always run the tracker
            return (v > 0.0 && v <= 1.0) ? float(v) : 0.0f;
        }();
        const bool trackerWeak = pointSelector->trackFeaturesSuccesful &&
                pointSelector->lastTrackFeaturesRatioRefKey < trackerMinFeatureRatio;
        if (pointSelector->trackFeaturesSuccesful && !trackerWeak) {
            SIDProf::Scoped _sp("trk_ceres");
            if (SensorFusion::instance().c1Mode()) {
                // C1 depth anchor queries the current stereo pair for the matched
                // features inside the tracker's sensor prior (thread-local guard).
                // Gated to C1 so the mode-2 (delivered C2) path is unchanged.
                StereoDepth::Guard stereoGuard;
                if(hasLastTrackedPose_){
                    tracker->setPrevAcceptedPose(lastTrackedPose_.ts,
                                                 lastTrackedPose_.twc,
                                                 lastTrackedPose_.Rwc);
                }
                tracker->trackFrame(trackedFrame, keyframesForTracking, refKeyframe_hc,
                                    trackedFrame->pose, speed, speedCovInv);
            } else {
                tracker->trackFrame(trackedFrame, keyframesForTracking, refKeyframe_hc,
                                    trackedFrame->pose, speed, speedCovInv);
            }
            if (std::getenv("SID_PRED_DEBUG") && hasLastTrackedPose_) {
                const double step = (trackedFrame->pose.twc - lastTrackedPose_.twc).norm();
                const mat3 dR = lastTrackedPose_.Rwc.transpose() * trackedFrame->pose.Rwc;
                std::vector<double> zs;
                for (auto& pt : *tracker->get_hgpForTracking()) {
                    if (!pt) continue;
                    zs.push_back(trackedFrame->pose.Rcw.row(2).dot(
                                     Eigen::Vector3d(pt->X[0], pt->Y[0], pt->Z[0]))
                                 + trackedFrame->pose.tcw[2]);
                }
                std::sort(zs.begin(), zs.end());
                const double zmed = zs.empty() ? -1.0 : zs[zs.size()/2];
                std::cout << "[TRK] frameId=" << trackedFrame->frameId
                          << " ok=" << int(tracker->isTrackingSuccessful())
                          << " step=" << step
                          << " rot=" << Eigen::AngleAxisd(dR).angle()
                          << " hgp=" << tracker->get_numHgpInliers_refKey()
                          << "/" << tracker->get_numHgpAvailable_refKey()
                          << " ft=" << tracker->get_numFtInliers_refKey()
                          << "/" << tracker->get_numFtAvailable_refKey()
                          << " zmed=" << zmed
                          << " zmin=" << (zs.empty() ? -1.0 : zs.front())
                          << " photoErr=" << tracker->photoErrorMean
                          << " ratio=" << tracker->inliersRatio
                          << " dres=" << tracker->depthResMedian
                          << "/" << tracker->depthResCount
                          << " t=" << trackedFrame->pose.twc.transpose() << std::endl;
            }
            if (tracker->isTrackingSuccessful() && !validateTrackedPose(predictedPose)) {
                poseRejected = true;
                // Fall back to the sensor/constant-velocity predicted pose.
                trackedFrame->pose.copyPoseFrom(predictedPose);
            }
        }

        if (pointSelector->trackFeaturesSuccesful && !trackerWeak &&
            tracker->isTrackingSuccessful() && !poseRejected &&
            motionEstimator->kinematicModelHolds(trackedFrame->pose)//&&
                ) {

            {
            SIDProf::Scoped _sp("trk_succeed");
            trackingSucceed();
            pointSelector->retrackFeatures(trackedFrame, keyframesForTracking);
            getRelativePoseToReferenceKeyframe();
            updateTrackingInformation();
            }

            bool needKf = false;
            {
            SIDProf::Scoped _sp("trk_needkf");
            needKf = needNewKeyframe();
            }
            if (needKf) {
                ++numKeyframesCreatedWithInformation;
                pointSelector->retrackFeatures(trackedFrame, keyframesLocalWindow);
                if(!addKeyframe(trackedFrame)){
                    throw TrackingFrontEnd::TrackingFrontEndFail{"[TrackingFrontEnd](addKeyframe)"};
                }
            }
        } else if (SensorFusion::instance().imuEnabled()) {
            // C2: the sensor prior (IMU rotation + wheel path + star heading) is
            // accurate per step. Rather than emergency-tracking/re-tracking with a
            // 3 m photometric baseline, accept the predicted pose for this frame
            // and re-anchor with a fresh keyframe.
            predictionFallbackTracking();
            return;
        } else {
            emergencyTracking();
            return;
        }

        {
        SIDProf::Scoped _sp("trk_post");
        triggerLoops();

        selectReferenceKeyframe();
        getTrackingMap();
        getKeyframesForTracking();
        finishTracking();
        }
    }
    catch (const TrackingFrontEnd::TrackingFrontEndFail &t) {
        static int numExceptions{0};
        ++numExceptions;
        std::cout << LIGTH_RED_COUT << "    [TrackingFrontEnd] exception (#"<< numExceptions<<"): "<<t.errorMessage() << RESET_COUT << endl;
        relocalizationMode = true;
    }
}

std::mutex addKeyframeMutex;
bool IDNav::TrackingFrontEnd::addKeyframe(typeFrame frameToAdd_){

    initAddKeyframe();
    //////////////////////////////////////////////////////////////////
    typeFrame newKeyframe = createKeyframeFromFrame(frameToAdd_,numKeyframesCreated);
    {
        SIDProf::Scoped _sp("akf_extractpts");
        if(!pointSelector->extractPoints(newKeyframe, keyframesLocalWindow)){
            return false;
        }
        // Drop points with invalid depth/plane state. A fraction of the grid points
        // have no valid stereo depth; their 3D coordinates can be non-finite or
        // absurdly large (up to 1e96 in the worst case), make the window BA
        // ill-conditioned, and differ between runs (uninitialized state), which is
        // also a source of nondeterminism.
        auto invalidPt = [](const typePt& p) {
            if (!p) return true;
            const double x = p->X[0], y = p->Y[0], z = p->Z[0];
            return !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)
                || std::fabs(x) > 1e4 || std::fabs(y) > 1e4 || std::fabs(z) > 1e4;
        };
        auto dropInvalid = [&](vecPt& v) {
            v.erase(std::remove_if(v.begin(), v.end(), invalidPt), v.end());
        };
        dropInvalid(newKeyframe->hgp);
        dropInvalid(newKeyframe->hgp0);
        dropInvalid(newKeyframe->hgpInf);
        newKeyframe->features.erase(
            std::remove_if(newKeyframe->features.begin(), newKeyframe->features.end(),
                           [](const typeFt& f) {
                               if (!f) return true;
                               const double x = f->X[0], y = f->Y[0], z = f->Z[0];
                               return !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)
                                   || std::fabs(x) > 1e4 || std::fabs(y) > 1e4 || std::fabs(z) > 1e4;
                           }),
            newKeyframe->features.end());
    }
    newKeyframe->cam = cameraWindowOptimization;
    //////////////////////////////////////////////////////////////////
    tracker->resetSettings();
    motionEstimator->reset(speed,speedCovInv);
    //addKeyframeToLcd(newKeyframe);
    //////////////////////////////////////////////////////////////////

    const std::lock_guard<std::mutex> lock(addKeyframeMutex);

    if(!sequentialWindowOptimization){
        // Background-thread path (SID_ONLINE_WO=1): wait until the previous window
        // optimization has released the shared map.
        stopWindowOptimization = true;
        {
        SIDProf::Scoped _sp("akf_wait");
        while((!windowOptimizationFinished)||(prepareWindowOptimizationInProgress)) usleep(1000);
        }
    }

    newKeyframe->pose.copyPoseFrom(frameToAdd_->pose);
    updateFeatureObservations(newKeyframe);
    addKeyframeToWindow(newKeyframe);
    addKeyframeToLcd(newKeyframe);
    finishAddKeyframe(newKeyframe);

    windowOptimizer->resetOptimization();

    if(sequentialWindowOptimization){
        // Deterministic, race-free local window BA on the tracking thread. There is
        // no concurrent access to keyframe poses / map points, and the solve uses a
        // fixed iteration cap (no wall-clock limit, no next-keyframe truncation), so
        // identical input always yields an identical trajectory.
        static const bool woDisabled = [](){
            const char* e = std::getenv("SID_WO_DISABLE");
            return e && e[0] == '1';
        }();
        if(woDisabled){
            // diagnostic: no prepare, no solve (avoids prepare's map side effects)
            trackedFrame->pose.copyPoseFrom(newKeyframe->pose);
            recordTrackedPose(newKeyframe);
            return true;
        }
        prepareWindowOptimizationInProgress = true;
        windowOptimizer->prepareOptimization(keyframesToOptimize,"iterativeOptimization");
        prepareWindowOptimizationInProgress = false;
        runWindowOptimizationSolve();
        windowOptimizer->updateVariables();
        windowOptimizer->updateGlobalObservations(obs_hgp,obs_features);
        // Keep the predicting frame and the velocity snapshot consistent with the
        // post-BA keyframe pose (the async path did this at the next KF boundary).
        trackedFrame->pose.copyPoseFrom(newKeyframe->pose);
        recordTrackedPose(newKeyframe);
    } else {
        stopWindowOptimization = false;
        newWindowToOptimize = true;
        usleep(1000);
    }
    return true;
}

void IDNav::TrackingFrontEnd::runWindowOptimizationSolve(){
    static const bool woSkip = [](){
        const char* e = std::getenv("SID_WO_SKIP");
        return e && e[0] == '1';
    }();
    if(woSkip) return;
    // Underconstrained windows (sparse keyframes leave only a few dozen shared
    // projections over the whole window) produce noisy pose corrections that
    // destabilize the trajectory. Only run the BA when it has enough constraints;
    // otherwise the accurate C2 sensor-prior tracking carries the estimate.
    // Default 500 projections; SID_WO_MIN_PROJ=0 disables the gate.
    static const int woMinProj = [](){
        const char* e = std::getenv("SID_WO_MIN_PROJ");
        const long v = e ? std::atol(e) : 500;
        return (v > 0) ? (int)v : 0;
    }();
    if(woMinProj > 0 && windowOptimizer->getNumProjections() < size_t(woMinProj)){
        SIDProf::addGlobal("wo_skipped_underconstrained", 1.0);
        return;
    }
    if(std::getenv("SID_WO_DIGEST")){
        std::cerr << "[WO-DIGEST] PROB kf=" << keyframesToOptimize.size() << " "
                  << windowOptimizer->debugProblemDigest() << std::endl;
    }
    int woIters = windowOptimizationIterations;   // default 100 (SID_WO_ITERS overrides)
    if(const char* e = std::getenv("SID_WO_ITERS")){
        const long v = std::atol(e);
        if(v > 0) woIters = int(v);
    }
    static const bool woSingle = [](){
        const char* e = std::getenv("SID_WO_SINGLE");
        return (e && (e[0] == '1'));   // default: 2-iteration chunks
    }();
    // Ceres max_solver_time_in_seconds; large value disables time-based termination
    // (a 5 ms/500 ms cap previously made the iteration count timing-dependent).
    const double kNoTimeLimit = 1.0e6;

    if(woSingle){
        windowOptimizer->optimize(woIters, kNoTimeLimit);
    } else {
        for(int done = 0; done < woIters; done += 2){
            windowOptimizer->optimize(2, kNoTimeLimit);
            if(windowOptimizer->isOptimizationConverged()) break;
        }
    }
    if(std::getenv("SID_WO_DIGEST")){
        // Raw solve increments (before updateVariables) + Ceres cost/termination.
        std::cerr << "[WO-DIGEST] SOLVE " << windowOptimizer->debugSolveDigest() << std::endl;
    }
}

void IDNav::TrackingFrontEnd::windowOptimization(){
    // Background path only (SID_ONLINE_WO=1); not used in the default build.
    // Block until the tracking thread has a window ready to optimize.
    while(!newWindowToOptimize){
        usleep(1000);
    }
    newWindowToOptimize = false;

    SIDProf::ScopedGlobal _sp("wo_total");
    prepareWindowOptimizationInProgress = true;
    { SIDProf::ScopedGlobal _sp2("wo_prepare");
      windowOptimizer->prepareOptimization(keyframesToOptimize,"iterativeOptimization"); }
    prepareWindowOptimizationInProgress = false;
    usleep(1000);

    windowOptimizationFinished = false;
    {
    SIDProf::ScopedGlobal _sp3("wo_optimize");
    runWindowOptimizationSolve();
    // A keyframe arriving during the solve is queued: addKeyframe() sets
    // stopWindowOptimization and then blocks on windowOptimizationFinished, so the
    // shared map is only mutated here after the fixed budget has completed.
    while(!stopWindowOptimization){ usleep(100); }
    }
    { SIDProf::ScopedGlobal _sp4("wo_update");
    windowOptimizer->updateVariables();
    windowOptimizer->updateGlobalObservations(obs_hgp,obs_features);

    setRelativePoseToReferenceKeyframe();
    }

    windowOptimizationFinished = true;
    usleep(1000);
}

bool IDNav::TrackingFrontEnd::needNewKeyframe(){
    if(!refKeyframe_hc || !refKeyframe) return true;
    // 3 fps keyframe criterion, baked-in defaults (env overrides kept for tuning):
    //   primary: FOV overlap with reference keyframe <= 1/3,
    //            wheel path length (or visual translation fallback) >= 3 m,
    //            frame gap >= 10 frames  -> ~1 KF per 6-10 frames.
    //   secondary: native information-loss criterion, additionally rate limited
    //            (SID_KF_INFO_MIN_GAP, default 10).
    //   hard minimum interval: >= 3 frames (SID_KF_HARD_MIN_GAP) applies to every
    //            trigger, so no criterion can fire every ~2 frames.
    static const double minOverlap = [](){
        const char* e = std::getenv("SID_KF_MIN_OVERLAP");
        return e ? std::atof(e) : (1.0/3.0);
    }();
    static const double minDist = [](){
        const char* e = std::getenv("SID_KF_MIN_DIST");
        return e ? std::atof(e) : 3.0;
    }();
    static const int maxFrameGap = [](){
        const char* e = std::getenv("SID_KF_MAX_GAP");
        const long v = e ? std::atol(e) : 10;
        return (int)v;
    }();
    static const int infoMinGap = [](){
        const char* e = std::getenv("SID_KF_INFO_MIN_GAP");
        const long v = e ? std::atol(e) : 10;  // secondary: never denser than the 10-frame target
        return (int)v;
    }();
    static const int hardMinGap = [](){
        const char* e = std::getenv("SID_KF_HARD_MIN_GAP");
        const long v = e ? std::atol(e) : 3;
        return (v >= 2) ? (int)v : 3;
    }();
    static const double legacyMaxDt = [](){
        const char* e = std::getenv("SID_MAX_KF_DT");
        return e ? std::atof(e) : -1.0;
    }();

    const int frameGap = (trackedFrame->frameId > refKeyframe->frameId)
                         ? int(trackedFrame->frameId - refKeyframe->frameId) : 0;
    if(frameGap <= 0) return false;
    // Hard minimum interval applies to all triggers (info-loss included).
    if(frameGap < hardMinGap) return false;
    const int effectiveGap = (maxFrameGap >= hardMinGap) ? maxFrameGap : hardMinGap;
    const int effectiveInfoGap = (infoMinGap >= hardMinGap) ? infoMinGap : hardMinGap;

    auto fire = [&](const char* reason){
        ++keyframeTriggerCounts[reason];
        ++numKeyframesWindowOptimizationCreated;
        return true;
    };

    // 1) FOV overlap: fraction of reference image rays still inside current image
    {
        const dataType fx = trackedFrame->cam->getFocalLengthX();
        const dataType fy = trackedFrame->cam->getFocalLengthY();
        const dataType cx = trackedFrame->cam->getCentrePointX();
        const dataType cy = trackedFrame->cam->getCentrePointY();
        const dataType w = dataType(trackedFrame->cam->get_w(0));
        const dataType h = dataType(trackedFrame->cam->get_h(0));
        const mat3 Rrel = trackedFrame->pose.Rcw * refKeyframe->pose.Rwc; // ref cam -> cur cam
        int inside = 0;
        const int N = 8;
        for(int sy = 0; sy <= N; ++sy){
            const dataType v = (dataType(sy) / N) * (h - 1.0);
            for(int sx = 0; sx <= N; ++sx){
                const dataType u = (dataType(sx) / N) * (w - 1.0);
                const vec3 dref((u - cx) / fx, (v - cy) / fy, 1.0);
                const vec3 dcur = Rrel * dref;
                if(dcur(2) <= 1e-9) continue;
                const dataType up = fx * dcur(0) / dcur(2) + cx;
                const dataType vp = fy * dcur(1) / dcur(2) + cy;
                if(up >= 0.0 && up < w && vp >= 0.0 && vp < h) ++inside;
            }
        }
        const double overlap = double(inside) / double((N + 1) * (N + 1));
        if(overlap <= minOverlap){
            SIDProf::addGlobal("kf_overlap", 1.0);
            return fire("overlap");
        }
    }

    // 2) Distance since last keyframe: wheel path length, else visual translation
    {
        double dist = 0.0;
        bool haveDist = false;
        SensorFusion& sf = SensorFusion::instance();
        if(sf.wheelEnabled()){
            double len = 0.0;
            if(sf.pathLength(refKeyframe->pose.ts, trackedFrame->pose.ts, len) && std::isfinite(len)){
                dist = len;
                haveDist = true;
            }
        }
        if(!haveDist){
            dist = (trackedFrame->pose.twc - refKeyframe->pose.twc).norm();
        }
        if(dist >= minDist){
            SIDProf::addGlobal("kf_dist", 1.0);
            return fire("dist");
        }
    }

    // 3) Frame gap guard
    if(frameGap >= effectiveGap){
        SIDProf::addGlobal("kf_gap", 1.0);
        return fire("gap");
    }
    if(legacyMaxDt > 0.0 && (trackedFrame->grayImgTs - refKeyframe->grayImgTs) > legacyMaxDt){
        SIDProf::addGlobal("kf_dt", 1.0);
        return fire("dt");
    }

    // 4) Secondary native information-loss criterion (rate limited)
    if(frameGap >= effectiveInfoGap && !thereIsEnoughInformationForTracking()){
        SIDProf::addGlobal("kf_info", 1.0);
        return fire("info");
    }

    // 5) Tracking-quality guard: with sparse keyframes the photometric tracker's
    //    inlier ratio degrades towards the 0.50 failure floor over the interval.
    //    Insert the next keyframe while tracking is still healthy instead of
    //    letting it fall into emergencyTracking() (which adds an unplanned KF).
    static const double qualityMin = [](){
        const char* e = std::getenv("SID_KF_QUALITY");
        const double v = e ? std::atof(e) : 0.70;
        return (v > 0.0 && v <= 1.0) ? v : 0.70;
    }();
    if(tracker && tracker->inliersRatio < qualityMin){
        SIDProf::addGlobal("kf_quality", 1.0);
        return fire("quality");
    }
    return false;
}