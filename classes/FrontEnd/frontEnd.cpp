
#include "../../include/trackingFrontEnd.h"
#include "../../include/SensorFusion.h"
#include "../../utils/SIDProf.h"
#include <cmath>
#include <cstdlib>

namespace {
double wrapAnglePredict(double a) {
    const double pi = 3.14159265358979323846;
    while (a > pi) a -= 2.0 * pi;
    while (a < -pi) a += 2.0 * pi;
    return a;
}
} // namespace

bool IDNav::TrackingFrontEnd::loadImage(Mat& rgbImg_, dataType& grayImgTs_,
                                        Mat& depthImage_, dataType& validDepth_,
                                        size_t& id_,
                                        Mat& maskImg_){
#ifdef COUT_COMPLETE_PIPELINE
    cout << "\n"<< endl;
#endif
    processImageProfiler.begin();
    Mat grayImg_;
    bool loadImageSucceed;
    {
    SIDProf::Scoped _sp("ld_frame");
    loadImageSucceed =  trackedFrame->loadImage(rgbImg_, grayImg_ , grayImgTs_, depthImage_,  validDepth_, id_, maskImg_);
    }

    // Precomputed features injected by runner pipeline: adopt keypoints/descriptors
    // and skip creating the AKAZE nonlinear scale space on the tracking thread.
    bool usedInjected = false;
#ifdef ACTIVE_FEATURES
    if(hasPrecomputedFeatures){
        trackedFrame->keypoints = std::move(injectedKeypoints);
        trackedFrame->descriptorsObject = injectedDescriptors;
        trackedFrame->isDescriptorComputed.assign(trackedFrame->keypoints.size(), true);
        injectedKeypoints.clear();
        injectedDescriptors.release();
        hasPrecomputedFeatures = false;
        usedInjected = true;
    }
    if(!usedInjected){
    SIDProf::Scoped _sp("ld_akaze_space");
    // Create_Nonlinear_Scale_Space converts 8U input directly into evolution_[0].Lt.
    pointSelector->akazeEvolution->Create_Nonlinear_Scale_Space(grayImg_);
    }
#endif

    // Create Resolution Pyramid
    {
    SIDProf::Scoped _sp("ld_pyr");
    trackedFrame->grayImgG.clear();
    Mat Mat_gray_temporal;
    for(size_t iPyr{0}; iPyr < trackedFrame->cam->getNumPyrLevelsUsed(); ++iPyr){
        resize(grayImg_, Mat_gray_temporal, Size(trackedFrame->cam->get_w(iPyr),trackedFrame->cam->get_h(iPyr)));
        trackedFrame->grayImgG.push_back(Mat_gray_temporal.clone());

    }
    }

    processImageProfiler.end();

    return loadImageSucceed;
}

bool IDNav::TrackingFrontEnd::initFrontEnd(){
   if(trackedFrame->keypoints.empty()){
       pointSelector->extractKeypoints(trackedFrame->keypoints);
   }
   if(!addKeyframe(trackedFrame)){
       return false;
   }
   getTrackingMap();
   getKeyframesForTracking();
   return true;
}

void IDNav::TrackingFrontEnd::initAddKeyframe(){
    addKeyframeProfiler.begin();
}

void IDNav::TrackingFrontEnd::updateFeatureObservations(typeFrame& newKeyframe_){
#ifdef COUT_COMPLETE_PIPELINE
    cout << "            updateFeatureObservations()" <<  endl;
#endif

    for(typeFt& ft: newKeyframe_->features){
        for(auto& [keyId,keyframe_hc]: keyframesLocalWindow){
            auto it = keyframe_hc->observations.find(ft);
            if(it != keyframe_hc->observations.end()){
                (*keyframes)[keyId]->observations.insert({it->first,it->second});
            }
        }
    }

    unordered_map<typeFt,KeyPoint> observationsTmp{newKeyframe_->observations};
    newKeyframe_->observations.clear();
    typeFrame keyframe;
    typeFt ft;
    for(auto& [keyId,keyframe_hc]: keyframesLocalWindow){
        keyframe = (*keyframes)[keyId];
        for(typeFt& ft_hc: keyframe_hc->features){
            auto it = observationsTmp.find(ft_hc);
            if(it != observationsTmp.end()){
                ft = keyframe->features[ft_hc->id];
                ft->matchedKeyPtIndex = ft_hc->matchedKeyPtIndex;
                newKeyframe_->observations.insert({ft,it->second});
            }
        }
    }
}

void IDNav::TrackingFrontEnd::addKeyframeToWindow(typeFrame& newKeyframe_){
#ifdef COUT_COMPLETE_PIPELINE
    cout << "        [TrackingFrontend] addKeyframeToWindow() "<< endl;
#endif

    if(keyframes->empty()){
        keyframes->insert({newKeyframe_->keyId,newKeyframe_});
        keyframesToOptimize.insert({newKeyframe_->keyId,newKeyframe_});
        setNewKeyframeAsReferenceKeyframe(newKeyframe_);
        return;
    }
    // Add newkeyframe to keyframes
    keyframes->insert({newKeyframe_->keyId,newKeyframe_});
    newKeyframe_->refKeyId = refKeyframe->keyId;

    // Force connection between newkeyframe and the previous refKeyframe
    connectFrames(refKeyframe,newKeyframe_);

    // Try to connect newkeyframe with keyframes connected to the previous refKeyframe
    for(auto [idKey,cov]: refKeyframe->keyframes){
        connectFramesConditioned((*keyframes)[idKey],newKeyframe_);
    }
    for(auto [idKey,cov]: refKeyframe->keyframes){
        typeFrame keyframe = (*keyframes)[idKey];
        for(auto [idKey_,cov_]: keyframe->keyframes){
            connectFramesConditioned((*keyframes)[idKey_],newKeyframe_);
        }
    }

    keyframesToOptimize.clear();
    IDNav::TrackingFrontEnd::get_N_covisibleKeyframes_toOptimize(
            keyframesToOptimize, newKeyframe_, maxKeyframeDistance, minVisiblePointsRatio, numKeyframesWindowOptimization);

    for(auto [keyId_i,keyframe_i]: keyframesToOptimize){
        for(auto [keyId_j,keyframe_j]: keyframesToOptimize){
            connectFramesConditioned(keyframe_i, keyframe_j);
        }
    }

    setNewKeyframeAsReferenceKeyframe(newKeyframe_);

}

void IDNav::TrackingFrontEnd::setNewKeyframeAsReferenceKeyframe(typeFrame& newKeyframe_){

    static int numKeyframes{0};
    ++numKeyframes;
#ifdef COUT_COMPLETE_PIPELINE
    cout << "            setReferenceKeyframe() = " << numKeyframes << " , keyId = " << newKeyframe_->keyId << " , frameId = " << newKeyframe_->frameId <<  endl;
#endif
    refKeyframe = newKeyframe_;
    Rrel_refKeyframe = mat3::Identity();
    trel_refKeyframe = vec3::Zero();
    Rrel_previousFrame_refKeyframe = mat3::Identity();
    trel_previousFrame_refKeyframe = vec3::Zero();
    switchedKeyframe = false;
    createdNewKeyframe = true;
}

void IDNav::TrackingFrontEnd::connectFrames(typeFrame& frame1_, typeFrame& frame2_){

    if(frame1_->keyId == frame2_->keyId) return;
    if(frame1_->keyframes.find(frame2_->keyId) != frame1_->keyframes.end()) return;

    mat4 Tji{mat4::Identity()};
    Tji.block<3,3>(0,0) = frame2_->pose.Rwc * frame1_->pose.Rcw;
    Tji.block<3,1>(0,3) = frame2_->pose.Rwc * frame1_->pose.tcw + frame2_->pose.twc;

    float covRatio = frame1_->getCovisibilityRatio(frame2_);
    Covisibility cov1(Tji, covRatio);
    frame1_->keyframes.insert({frame2_->keyId,cov1});

    covRatio = frame2_->getCovisibilityRatio(frame1_);
    Covisibility cov2(Tji.inverse(), covRatio);
    frame2_->keyframes.insert({frame1_->keyId,cov2});

}

void IDNav::TrackingFrontEnd::connectFramesConditioned(typeFrame& frame1_, typeFrame& frame2_){

    if(frame1_->keyId == frame2_->keyId) return;
    if(frame1_->keyframes.find(frame2_->keyId) != frame1_->keyframes.end()) return;

    mat4 Tji{mat4::Identity()};
    Tji.block<3,3>(0,0) = frame2_->pose.Rwc * frame1_->pose.Rcw;
    Tji.block<3,1>(0,3) = frame2_->pose.Rwc * frame1_->pose.tcw + frame2_->pose.twc;

    float covRatio = frame1_->getCovisibilityRatio(frame2_);
    Covisibility cov1(Tji, covRatio);
    if((cov1.distance < maxKeyframeDistance)&&(cov1.inliersRatio > minVisiblePointsRatio)) {
        frame1_->keyframes.insert({frame2_->keyId, cov1});
        covRatio = frame2_->getCovisibilityRatio(frame1_);
        Covisibility cov2(Tji.inverse(), covRatio);
        frame2_->keyframes.insert({frame1_->keyId, cov2});
    }

}

void IDNav::TrackingFrontEnd::connectFrames(const typeFrame& frame1, const typeFrame& frame2, mat4& Tji){

    if(frame1->keyId == frame2->keyId) return;
    if(frame1->keyframes.find(frame2->keyId) != frame1->keyframes.end()) return;

    float covRatio = frame1->getCovisibilityRatio(frame2);
    Covisibility cov1(Tji, covRatio);
    frame1->keyframes.insert({frame2->keyId,cov1});

    covRatio = frame2->getCovisibilityRatio(frame1);
    Covisibility cov2(Tji.inverse(), covRatio);
    frame2->keyframes.insert({frame1->keyId,cov2});
}

void IDNav::TrackingFrontEnd::initTracking(){
    trackingProfiler.begin();
    static int emergencyTracksTotal{0};
    static int emergencyTracks{0};
    if(tracker->emergencySettings){
//#ifdef COUT_COMPLETE_PIPELINE
        ++emergencyTracksTotal;
        ++emergencyTracks;
        cout <<LIGTH_RED_COUT << "    [TrackingFrontend] Emergency tracking activated " << RESET_COUT <<  endl;
        cout <<"        Consecutive emergency tracks = " << emergencyTracks << RESET_COUT <<  endl;
        cout <<"        Total emergency tracks       = " << emergencyTracksTotal << RESET_COUT <<  endl;
//#endif
    }else{
        emergencyTracks = 0;
    }
}

void IDNav::TrackingFrontEnd::selectReferenceKeyframe(){
#ifdef COUT_COMPLETE_PIPELINE
    cout << "    [TrackingFrontend] selectReferenceKeyframe()"<< endl;
#endif
#ifdef COMPLETE_PROFILING
    selectReferenceKeyframeProfiler.begin();
#endif

    if(createdNewKeyframe) return;

    vecFt feat_aux;
    vecPt hgp_aux;
    int numVisiblePoints;
    float ratioVisibility;
    dataType distance;
    dataType minDistance = 0.9*refKeyframe_hc->distanceToFrame(trackedFrame);
    size_t indexRefKeyframe{refKeyframe_hc->keyId};
    for(auto& [idKey, cov]: keyframesLocalWindow){
        auto keyframe = keyframesLocalWindow[idKey];
        keyframe->getVisiblePointsIn(trackedFrame, hgp_aux,feat_aux);
        numVisiblePoints = int(hgp_aux.size() + feat_aux.size());
        ratioVisibility = float(numVisiblePoints)/float(keyframe->hgp.size() + keyframe->features.size());
        if(ratioVisibility > 0.0){
            distance = keyframe->distanceToFrame(trackedFrame);
            if(distance < minDistance){
                minDistance = distance;
                indexRefKeyframe = idKey;
            }
        }
    }

    if(refKeyframe->keyId != indexRefKeyframe){
        auto nextRefKeyframe = (*keyframes)[indexRefKeyframe];
        refKeyframe ->trackingInformationBitsMax =  0.5*(refKeyframe ->trackingInformationBitsMax + nextRefKeyframe->trackingInformationBitsMax);
        nextRefKeyframe->trackingInformationBitsMax = refKeyframe->trackingInformationBitsMax;

        refKeyframe = nextRefKeyframe;
        refKeyframe_hc = keyframesLocalWindow[indexRefKeyframe];

        updateTrackingInformationThreshold();

        switchedKeyframe = true;
    }

    getRelativePoseToReferenceKeyframe();
#ifdef COMPLETE_PROFILING
    selectReferenceKeyframeProfiler.end();
#endif
}

void IDNav::TrackingFrontEnd::getRelativePoseToReferenceKeyframe(){
#ifdef COUT_COMPLETE_PIPELINE
    cout << "        getRelativePoseToReferenceKeyframe()" << endl;
#endif

    Rrel_refKeyframe = trackedFrame->pose.Rwc*refKeyframe_hc->pose.Rcw;
    trel_refKeyframe = trackedFrame->pose.Rwc*refKeyframe_hc->pose.tcw + trackedFrame->pose.twc;

    if(previousFrame != nullptr){
        Rrel_previousFrame_refKeyframe = previousFrame->pose.Rwc*refKeyframe_hc->pose.Rcw;
        trel_previousFrame_refKeyframe = previousFrame->pose.Rwc*refKeyframe_hc->pose.tcw + previousFrame->pose.twc;
    }

    // Normalize rotation to avoid numerical error failures
    //vec3 v{},w{};
    //log_lie(v,w,trel_refKeyframe,Rrel_refKeyframe);
    //exp_lie(trel_refKeyframe,Rrel_refKeyframe,v,w);
}

void IDNav::TrackingFrontEnd::setRelativePoseToReferenceKeyframe(){
#ifdef COUT_COMPLETE_PIPELINE
    cout << "        setRelativePoseToReferenceKeyframe()" << endl;
#endif
    {
        mat3 Rwc = Rrel_refKeyframe*refKeyframe->pose.Rwc;
        vec3 twc = Rrel_refKeyframe*refKeyframe->pose.twc + trel_refKeyframe;
        trackedFrame->pose.set_T_wc(twc, Rwc);
        if(previousFrame != nullptr){
            Rwc = Rrel_previousFrame_refKeyframe*refKeyframe->pose.Rwc;
            twc = Rrel_previousFrame_refKeyframe*refKeyframe->pose.twc + trel_previousFrame_refKeyframe;
            previousFrame->pose.set_T_wc(twc, Rwc);
            updateStoredPose(previousFrame);
        }
        updateStoredPose(trackedFrame);
    }
}

void IDNav::TrackingFrontEnd::getKeyframesForTracking(){
#ifdef COUT_COMPLETE_PIPELINE
    cout << "    [TrackingFrontend] getKeyframesForTracking()"<< endl;
#endif
#ifdef COMPLETE_PROFILING
    getKeyframesForTrackingProfiler.begin();
#endif

    int numKeyframesForTracking = 5;//2 + float(pointSelector->numPointsToExtract)/float(pointSelector->numPointsToSelectWithInformation);
    // The sparse-KF policy places keyframes up to ~3 m (and up to 10 frames)
    // apart; with the old 2.0 m covisibility radius the newest keyframes were
    // rejected here, leaving tracking with a stale reference and causing periodic
    // "Very few inliers" failures / emergency keyframes. Use a radius that spans
    // the keyframe spacing (default 5 m, SID_TRK_KF_DIST overrides).
    static const double trackingKfDist = [](){
        const char* e = std::getenv("SID_TRK_KF_DIST");
        const double v = e ? std::atof(e) : 5.0;
        return (v > 0.0) ? v : 5.0;
    }();
    get_N_covisibleKeyframes(keyframesForTracking,refKeyframe_hc,trackedFrame,keyframesLocalWindow,
                             refKeyframe_hc->keyframes,trackingKfDist,0.1, numKeyframesForTracking);

#ifdef COMPLETE_PROFILING
    getKeyframesForTrackingProfiler.end();
#endif
}

void IDNav::TrackingFrontEnd::getTrackingMap(){
#ifdef COMPLETE_PROFILING
    getMapProfiler.begin();
#endif
    std::mutex mMutex;
    unique_lock<mutex> lock(mMutex);
    {
        if(switchedKeyframe){
#ifdef COUT_COMPLETE_PIPELINE
            cout << "    [TrackingFrontend] getTrackingMap(): switchedKeyframe" << endl;
#endif
            for(auto& [keyId,cov]: refKeyframe_hc->keyframes){
                if(keyframesLocalWindow.find(keyId) == keyframesLocalWindow.end()){
                    typeFrame keyframe_i = (*keyframes)[keyId];
                    typeFrame keyframeTmp = hardCopyFrame(keyframe_i);
                    keyframeTmp->cam = cameraTracking;
                    keyframesLocalWindow.insert({keyId,keyframeTmp});
                }
            }
            unordered_map<size_t,typeFrame> keyframesLocalWindow_aux{keyframesLocalWindow};
            for(auto& [keyId,keyframe]: keyframesLocalWindow_aux){
                if((refKeyframe->keyframes.find(keyId) == refKeyframe->keyframes.end())&&(refKeyframe->keyId != keyId)){
                    keyframesLocalWindow.erase(keyId);
                }
            }
        }

        if((createdNewKeyframe)||(triggeredLoop)){
#ifdef COUT_COMPLETE_PIPELINE
            cout << "    [TrackingFrontend] getTrackingMap(): createdNewKeyframe" << endl;
#endif
            keyframesLocalWindow.clear();

            refKeyframe_hc = hardCopyFrame(refKeyframe);
            refKeyframe_hc->cam = cameraTracking;
            keyframesLocalWindow[refKeyframe_hc->keyId] = refKeyframe_hc;

            for(auto& [idKey,cov]: refKeyframe_hc->keyframes){
                typeFrame keyframeTmp = hardCopyFrame((*keyframes)[idKey]);
                keyframeTmp->cam = cameraTracking;
                keyframesLocalWindow[keyframeTmp->keyId] = keyframeTmp;
            }
        }
    }

    switchedKeyframe = false;
    createdNewKeyframe = false;
    triggeredLoop = false;

#ifdef COMPLETE_PROFILING
    getMapProfiler.end();
#endif
}

void IDNav::TrackingFrontEnd::bufferFrame(){
    previousFrame = IDNav::bufferFrame(trackedFrame);
    //previousFrame.reset(new Frame{trackedFrame});
}

void IDNav::TrackingFrontEnd::recordTrackedPose(const typeFrame& frame_){
    if(!frame_) return;
    const dataType ts = frame_->grayImgTs;
    if(hasLastTrackedPose_ && std::abs(ts - lastTrackedPose_.ts) < 1e-6){
        lastTrackedPose_.twc = frame_->pose.twc;
        lastTrackedPose_.Rwc = frame_->pose.Rwc;
        return;
    }
    if(hasLastTrackedPose_){
        // Robust body-forward speed sample (camera frame -> vehicle forward axis).
        // Recorded before the frame can be BA-adjusted (the duplicate-ts update above
        // does not add a sample), so window-BA pose corrections do not create speed
        // outliers. Only used by the C1 (IMU-only) visual-velocity predictor.
        SensorFusion& sf = SensorFusion::instance();
        const dataType dtH = ts - lastTrackedPose_.ts;
        if(sf.c1Mode() && (dtH > 0.05) && (dtH < 1.0)){
            const vec3 dCam = lastTrackedPose_.Rwc.transpose()
                            * (frame_->pose.twc - lastTrackedPose_.twc);
            const vec3 fwdCam = sf.Rcb * Eigen::Vector3d::UnitX();
            dataType vMeas = fwdCam.dot(dCam) / dtH;
            // During fast turns the matched-feature depth/translation evidence
            // degrades sharply; hold the previous speed instead of ingesting it.
            static const dataType turnGate = [](){
                const char* e = std::getenv("SID_C1_TURN_GATE");
                const double v = e ? std::atof(e) : 0.0;
                return (v > 0.0) ? dataType(v) : dataType(0.0);
            }();
            const mat3 dRStep = lastTrackedPose_.Rwc.transpose() * frame_->pose.Rwc;
            const bool fastTurn = (turnGate > 0.0) &&
                                  (Eigen::AngleAxisd(dRStep).angle() > turnGate);
            static const dataType maxAccel = [](){
                const char* e = std::getenv("SID_C1_ACCEL");
                const double v = e ? std::atof(e) : 1.5;   // rover longitudinal accel bound
                return (v > 0.0) ? dataType(v) : dataType(1.5);
            }();
            // Braking is bounded too: the rover cannot shed 1 m/s in one 0.33 s
            // frame. Sparse-feature frames during sharp turns report ~0 step and
            // would otherwise collapse the speed (then the position stalls).
            static const dataType maxDecel = [](){
                const char* e = std::getenv("SID_C1_DECEL");
                const double v = e ? std::atof(e) : 1.5;   // default: symmetric with accel
                return (v > 0.0) ? dataType(v) : dataType(1.5);
            }();
            if(!hasVisualSpeedEma_){
                visualSpeedEma_ = vMeas;
                hasVisualSpeedEma_ = true;
            }else if(!fastTurn){
                // Unit-gain C-V (needed to bootstrap the stationary -> 1.4 m/s ramp)
                // but speed may only change within the rover's acceleration bounds.
                // Sparse-frame tracker outliers (0.5-0.8 m steps at dt=1/3 s) are
                // physically impossible speed changes and are clamped out.
                const dataType innov = vMeas - visualSpeedEma_;
                const dataType innovClamped = (innov > 0.0)
                    ? std::min(innov, maxAccel * dtH)
                    : std::max(innov, -maxDecel * dtH);
                visualSpeedEma_ += innovClamped;
            }
        }
        prevTrackedPose_ = lastTrackedPose_;
        hasPrevTrackedPose_ = true;
    }
    lastTrackedPose_.ts = ts;
    lastTrackedPose_.twc = frame_->pose.twc;
    lastTrackedPose_.Rwc = frame_->pose.Rwc;
    hasLastTrackedPose_ = true;
}

void IDNav::TrackingFrontEnd::updateStoredPose(const typeFrame& frame_){
    if(!frame_ || !hasLastTrackedPose_) return;
    const dataType ts = frame_->grayImgTs;
    if(std::abs(ts - lastTrackedPose_.ts) < 1e-6){
        lastTrackedPose_.twc = frame_->pose.twc;
        lastTrackedPose_.Rwc = frame_->pose.Rwc;
    }
    if(hasPrevTrackedPose_ && std::abs(ts - prevTrackedPose_.ts) < 1e-6){
        prevTrackedPose_.twc = frame_->pose.twc;
        prevTrackedPose_.Rwc = frame_->pose.Rwc;
    }
}

IDNav::dataType IDNav::TrackingFrontEnd::visualForwardSpeed(){
    // Diagnostic only: fixed-speed oracle seed (SID_ORACLE_SPEED, m/s). Used to
    // check whether the visual tracker's cost agrees with a correct-sized step.
    static const double oracle = [](){
        const char* e = std::getenv("SID_ORACLE_SPEED");
        return e ? std::atof(e) : 0.0;
    }();
    if(oracle > 0.0) return dataType(oracle);
    return hasVisualSpeedEma_ ? visualSpeedEma_ : 0.0;
}

void IDNav::TrackingFrontEnd::predictTrackedPose(){
    if(std::getenv("SID_NO_PREDICT")) return;
    if(!hasLastTrackedPose_ || !trackedFrame) return;
    const dataType tsCur = trackedFrame->grayImgTs;
    if(std::abs(tsCur - lastTrackedPose_.ts) < 1e-6) return;
    const dataType dtCur = tsCur - lastTrackedPose_.ts;
    // The base pose is trackedFrame->pose (previous frame pose, kept consistent with
    // the optimized keyframe world frame by setRelativePoseToReferenceKeyframe()).
    const vec3 base_t = trackedFrame->pose.twc;
    const mat3 base_R = trackedFrame->pose.Rwc;
    const double t0 = lastTrackedPose_.ts;
    const double t1 = tsCur;
    vec3 twcPred = base_t;
    mat3 RwcPred = base_R;
    bool predicted = false;

    // 6-DoF sensor odometry prior: IMU gyro preintegrated rotation (body frame) +
    // wheel path length along body forward x + optional star absolute heading.
    // T_wc_new = T_wc_prev * (camera-body extrinsics + sensor delta); full model
    // matches the C2 window factors in OptimizerCeres.
    SensorFusion& sf = SensorFusion::instance();
    // Rover nonholonomic motion model (same assumption as the C2 wheel branch,
    // which pushes the body along its x axis): the visual constant-velocity
    // translation may only have a component along the vehicle's forward axis, so
    // the camera-frame velocity is projected onto R_cb * e_x. Without this, the
    // weakly-observable lateral direction (textureless far terrain) accumulates a
    // self-reinforcing lateral velocity: each step the predictor seeds a lateral
    // offset, the photometric tracker confirms it, and the next velocity estimate
    // grows it (C1 divergence: 0.45 m/frame forward -> 1.4 m/frame sideways).
    const vec3 forwardCam = sf.Rcb * Eigen::Vector3d::UnitX();
    // Mid-interval rotation for the constant-velocity displacement, matching the
    // wheel branch's arc integration (otherwise a turn is integrated as a straight
    // chord along the pre-turn heading).
    auto midRotation = [](const mat3& R0, const mat3& R1) -> mat3 {
        const mat3 Rrel = R0.transpose() * R1;
        Eigen::AngleAxisd aa(Rrel);
        return Eigen::AngleAxisd(0.5 * aa.angle(), aa.axis()).toRotationMatrix();
    };
    if (sf.imuEnabled() && dtCur > 0.0 && dtCur < 3.0 && !std::getenv("SID_PRED_VISUAL")) {
        Eigen::Matrix3d dR;
        if (sf.imuRotationDelta(t0, t1, dR)) {
            RwcPred = base_R * sf.Rcb * dR * sf.Rbc;
            if (sf.starEnabled()) {
                double psiAbs0 = 0.0;
                if (!sf.deltaInitialized() && sf.lookupPsi(t0, psiAbs0)) {
                    const double delta = wrapAnglePredict(sf.yawFromRwc(base_R) - psiAbs0);
                    sf.initDelta(delta);
                    std::cout << "[SensorFusion] star world-yaw delta anchored by frontend at "
                              << delta << " (anchor t=" << t0 << ")" << std::endl;
                }
                double psiAbs1 = 0.0;
                if (sf.deltaInitialized() && sf.lookupPsi(t1, psiAbs1)) {
                    const double target = psiAbs1 + sf.deltaYaw();
                    const double dpsi = wrapAnglePredict(target - sf.yawFromRwc(RwcPred));
                    Eigen::Matrix3d Rz = Eigen::AngleAxisd(dpsi, Eigen::Vector3d::UnitZ()).toRotationMatrix();
                    RwcPred = sf.Rwg.transpose() * Rz * sf.Rwg * RwcPred;
                }
            }
            double len = 0.0;
            if (sf.wheelEnabled() && sf.pathLength(t0, t1, len)) {
                const Eigen::Vector3d p_wb0 = base_t + base_R * sf.tcb;
                const Eigen::Matrix3d Rwb0 = base_R * sf.Rcb;
                const Eigen::Matrix3d Rwb1 = RwcPred * sf.Rcb;
                const Eigen::Matrix3d Rrel = Rwb0.transpose() * Rwb1;
                Eigen::AngleAxisd aa(Rrel);
                const Eigen::Matrix3d dRmid =
                    Eigen::AngleAxisd(0.5 * aa.angle(), aa.axis()).toRotationMatrix();
                const Eigen::Matrix3d RwbMid = Rwb0 * dRmid;
                const Eigen::Vector3d p_wb1 = p_wb0 + RwbMid * Eigen::Vector3d(len, 0.0, 0.0);
                twcPred = p_wb1 - RwcPred * sf.tcb;
                predicted = true;
            } else if (hasPrevTrackedPose_) {
                // No wheel sample for this interval: keep IMU/star rotation and
                // fall back to visual constant-velocity translation.
                const dataType dtHist = lastTrackedPose_.ts - prevTrackedPose_.ts;
                if ((dtHist > 0.05) && (dtHist < 1.0)) {
                    if (sf.c1Mode()) {
                        // C1: robust body-forward speed; the rover cannot move
                        // sideways, so only the along-track speed is used, and the
                        // displacement follows the mid-interval (arc) rotation.
                        const vec3 vBody = forwardCam * visualForwardSpeed();
                        twcPred = base_t + base_R * midRotation(base_R, RwcPred) * vBody * dtCur;
                    } else {
                        // Original behaviour (C2 wheel-gap fallback), kept verbatim.
                        const vec3 vBody = prevTrackedPose_.Rwc.transpose()
                                         * (lastTrackedPose_.twc - prevTrackedPose_.twc) / dtHist;
                        twcPred = base_t + base_R * vBody * dtCur;
                    }
                }
                predicted = true;
            } else {
                predicted = true;
            }
        }
    }

    if (!predicted && hasPrevTrackedPose_) {
        const dataType dtHist = lastTrackedPose_.ts - prevTrackedPose_.ts;
        // Only extrapolate on large-interval (e.g. 3 fps, dt~0.33 s) sequences and
        // clamp: skip prediction if either interval is outside [0.05, 1.0] s.
        if((dtHist > 0.05)&&(dtHist < 1.0)&&(dtCur > 0.05)&&(dtCur < 1.0)){
            // Camera-frame invariant constant-velocity deltas (robust to keyframe
            // world-frame adjustments from window BA).
            if (sf.c1Mode()) {
                // C1: robust along-track speed along the vehicle forward axis and
                // mid-interval (arc) translation.
                const vec3 vBody = forwardCam * visualForwardSpeed();
                const mat3 dRBody = prevTrackedPose_.Rwc.transpose() * lastTrackedPose_.Rwc;
                const dataType scale = dtCur/dtHist;
                Eigen::AngleAxisd aa(dRBody);
                const mat3 Rstep = Eigen::AngleAxisd(aa.angle()*scale, aa.axis()).toRotationMatrix();
                RwcPred = base_R * Rstep;
                twcPred = base_t + base_R * midRotation(base_R, RwcPred) * vBody * dtCur;
            } else {
                // Original behaviour (mode 0 / C2 no-IMU-interval path), verbatim.
                const vec3 vBody = prevTrackedPose_.Rwc.transpose()
                                 * (lastTrackedPose_.twc - prevTrackedPose_.twc) / dtHist;
                const mat3 dRBody = prevTrackedPose_.Rwc.transpose() * lastTrackedPose_.Rwc;
                const dataType scale = dtCur/dtHist;
                Eigen::AngleAxisd aa(dRBody);
                const mat3 Rstep = Eigen::AngleAxisd(aa.angle()*scale, aa.axis()).toRotationMatrix();
                RwcPred = base_R * Rstep;
                twcPred = base_t + base_R * vBody * dtCur;
            }
        }
    }
    static const bool predDebug = std::getenv("SID_PRED_DEBUG") != nullptr;
    if (predDebug) {
        const mat3 dRrel = base_R.transpose() * RwcPred;
        const double predStep = (twcPred - base_t).norm();
        const double predRot = Eigen::AngleAxisd(dRrel).angle();
        std::cout << "[PRED] ts=" << tsCur << " frameId=" << trackedFrame->frameId
                  << " predicted=" << int(predicted)
                  << " predStep=" << predStep << " predRot=" << predRot
                  << " base=" << base_t.transpose()
                  << " pred=" << twcPred.transpose() << std::endl;
    }
    trackedFrame->pose.set_T_wc(twcPred, RwcPred);
    trackedFrame->pose.ts = tsCur;
}

bool IDNav::TrackingFrontEnd::validateTrackedPose(const Pose& predictedPose_){
    if(!trackedFrame) return false;
    const Pose& p = trackedFrame->pose;
    const double tsCur = trackedFrame->grayImgTs;
    if(hasLastTrackedPose_){
        const double dt = tsCur - lastTrackedPose_.ts;
        if((dt > 0.02)&&(dt < 3.0)){
            const double dist = (p.twc - lastTrackedPose_.twc).norm();
            const mat3 dRrel = lastTrackedPose_.Rwc.transpose() * p.Rwc;
            const double ang = Eigen::AngleAxisd(dRrel).angle();
            // Kinematic sanity: vehicle speed <= ~3 m/s; 3 fps -> ~1.5 m max step.
            const double maxStep = std::max(1.0, 3.0*dt) + 0.5;
            if((dist > maxStep)||(ang > 0.7)){
                std::cout << LIGTH_RED_COUT << "    [TrackingFrontend] pose rejected (kinematic): step="
                          << dist << " m rot=" << ang << " rad dt=" << dt << RESET_COUT << std::endl;
                return false;
            }
            SensorFusion& sf = SensorFusion::instance();
            if(sf.imuEnabled()){
                Eigen::Matrix3d dR;
                if(sf.imuRotationDelta(lastTrackedPose_.ts, tsCur, dR)){
                    const mat3 Rwb_prev = lastTrackedPose_.Rwc * sf.Rcb;
                    const mat3 Rwb_pred = Rwb_prev * dR;
                    const mat3 Rwb_cur = p.Rwc * sf.Rcb;
                    const double eImu = Eigen::AngleAxisd(Rwb_pred.transpose()*Rwb_cur).angle();
                    if(eImu > 0.5){
                        std::cout << LIGTH_RED_COUT << "    [TrackingFrontend] pose rejected (IMU): err="
                                  << eImu << " rad" << RESET_COUT << std::endl;
                        return false;
                    }
                }
            }
            if(sf.wheelEnabled()){
                double len = 0.0;
                if(sf.pathLength(lastTrackedPose_.ts, tsCur, len)){
                    const vec3 pwb_prev = lastTrackedPose_.twc + lastTrackedPose_.Rwc * sf.tcb;
                    const vec3 pwb_cur = p.twc + p.Rwc * sf.tcb;
                    const double distBody = (pwb_cur - pwb_prev).norm();
                    const double tol = std::max(0.5, len + 0.3);
                    if(std::abs(distBody - len) > tol){
                        std::cout << LIGTH_RED_COUT << "    [TrackingFrontend] pose rejected (wheel): d="
                                  << distBody << " m wheel=" << len << " m" << RESET_COUT << std::endl;
                        return false;
                    }
                }
            }
            if(sf.starEnabled() && sf.deltaInitialized()){
                double psiAbs = 0.0;
                if(sf.lookupPsi(tsCur, psiAbs)){
                    const double eStar = wrapAnglePredict(sf.yawFromRwc(p.Rwc) - sf.deltaYaw() - psiAbs);
                    if(std::fabs(eStar) > 0.5){
                        std::cout << LIGTH_RED_COUT << "    [TrackingFrontend] pose rejected (star): err="
                                  << eStar << " rad" << RESET_COUT << std::endl;
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

void IDNav::TrackingFrontEnd::finishAddKeyframe(std::shared_ptr<IDNav::Frame>& newKeyframe){
    previousFrame = nullptr;
    Rrel_previousFrame_refKeyframe = mat3::Identity();
    trel_previousFrame_refKeyframe = vec3::Zero();

    numTrackedFrames = 0;
    trackingInformationBitsVector.clear();

    // Release useless data
    for(size_t iPyr{newKeyframe->grayImgG.size() -1 }; iPyr > 0; --iPyr){
        newKeyframe->grayImgG[iPyr].release();
        newKeyframe->grayImgG.erase(newKeyframe->grayImgG.begin() + iPyr);
    }
#ifdef GEO_DEPTH_OPTIMIZATION

#else
    newKeyframe->depthImg.release();
#endif

    //newKeyframe->keypoints.clear();
    newKeyframe->featuresForLC.clear();
    newKeyframe->grayImgDist.release();

    if(trajectory.find(newKeyframe->frameId) != trajectory.end()){
        trajectory.find(newKeyframe->frameId)->second->setKeyframe(newKeyframe);
    }else{
        trajectory.insert({newKeyframe->frameId, make_shared<RelativePose>(newKeyframe,newKeyframe)});
    }

    recordTrackedPose(newKeyframe);
    addKeyframeProfiler.end();
}

void IDNav::TrackingFrontEnd::finishTracking(){
    trackedFrame->keypoints.clear();
    trackedFrame->descriptorsObject.release();
    trackedFrame->isDescriptorComputed.clear();
    trackingProfiler.end();

    if(!visualization) return;

    { // Just with visualization purposes.
        if(trackedFrame->frameId == refKeyframe_hc->frameId){
            KeyPoint keyPt0;
            for(typeFt& ft: refKeyframe_hc->features){
                trackedFrame->observations.insert({ft,keyPt0});
            }
        }
        for(auto& [idKey,keyframe_]: keyframesLocalWindow){
            for(typePt& pt: keyframe_->hgp){
                trackedFrame->XYZ_2_uv(pt);
            }
            for(typeFt& ft: keyframe_->features){
                trackedFrame->XYZ_2_uv(ft);
            }
        }
    }
}

void IDNav::TrackingFrontEnd::computeOpticalFlow(){
#ifdef ACTIVE_FEATURES
    { // Compute Optical Flow
        dataType opticalFlowMax{0.0};
        dataType opticalFlow{0.0};
        vecFt features_aux{};
        for(auto& [keyId,keyframe]: keyframesForTracking){
            keyframe->getVisibleFeaturesIn(trackedFrame,features_aux);
            for(typeFt& ft: features_aux){
                opticalFlow = sqrt(pow(ft->matchedKeypt->pt.x - ft->x0,2) + pow(ft->matchedKeypt->pt.y - ft->y0,2));
                if(opticalFlow > opticalFlowMax){
                    opticalFlowMax = opticalFlow;
                }
            }
        }
        pointSelector->setOpticalFlow(opticalFlowMax);
    }
#endif
}

void IDNav::TrackingFrontEnd::trackingSucceed(){
#ifdef COUT_COMPLETE_PIPELINE
    cout <<"    [TrackingFrontend]: " << LIGTH_GREEN_COUT << "Succesful tracking" << RESET_COUT <<endl;
#endif
#ifdef COMPLETE_PROFILING
    trackingSucceedProfiler.begin();
#endif

    saveFrameInTrajectory();
    recordTrackedPose(trackedFrame);
    computeOpticalFlow();
    bufferFrame();
    ++numTrackedFrames;

#ifdef COMPLETE_PROFILING
    trackingSucceedProfiler.end();
#endif
}
void IDNav::TrackingFrontEnd::get_N_covisibleKeyframes(unordered_map<size_t,typeFrame>& covKeyframes,
                                                       typeFrame& refKeyframe_,
                                                       unordered_map<size_t,typeFrame>& keyframes_,
                                                       unordered_map<size_t,Covisibility>& keyframesCov_,
                                                       const dataType maxDistance_,
                                                       const dataType minVisiblePointsRatio_,
                                                       int maxCovKeyframes){

    //
    covKeyframes.clear();
    covKeyframes.insert({refKeyframe_->keyId,refKeyframe_});

    //
    unordered_map<size_t,Covisibility*> keyframesAux{};
    for(auto& [idKey,cov]: keyframesCov_){
        auto it = keyframes_.find(idKey);
        if(it != keyframes_.end()){
            if((cov.distance < maxDistance_)&&(cov.inliersRatio > minVisiblePointsRatio_)){
                keyframesAux.insert({idKey, &(cov)});
            }
        }
    }

    //
    dataType keyframeDistance{0.0};
    typeFrame windowKeyframe_i;
    vector<size_t>keyIds{};
    while((keyframeDistance < maxDistance_)&&(!keyframesAux.empty())){
        keyIds.clear();
        for(auto& [idKey,cov]: keyframesAux){
            if(covKeyframes.size() == maxCovKeyframes){
                keyframeDistance = maxDistance_;
                break;
            }
            if(cov->distance < keyframeDistance){
                covKeyframes.insert({idKey, keyframes_[idKey]});
                keyIds.push_back(idKey);
            }
        }
        for(size_t& idKey: keyIds){
            keyframesAux.erase(idKey);
        }
        keyframeDistance += (maxDistance_/100.0);
    }
}

void IDNav::TrackingFrontEnd::get_N_covisibleKeyframes_toOptimize(unordered_map<size_t,typeFrame>& covKeyframes,
                                                                  typeFrame& refKeyframe_,
                                                                  const dataType maxDistance_,
                                                                  const dataType minVisiblePointsRatio_,
                                                                  int maxCovKeyframes_){

    //
    covKeyframes.clear();
    covKeyframes.insert({refKeyframe_->keyId,refKeyframe_});
    unordered_map<size_t,typeFrame> covKeyframes_i{};

    // Geometric search around ref keyframe
    {
        map<size_t, Covisibility *> keyframesAux{};
        for (auto&[idKey, cov]: refKeyframe_->keyframes) {
            if ((cov.distance < maxDistance_) && (cov.inliersRatio > minVisiblePointsRatio_)) {
                keyframesAux.insert({idKey, &cov});
            }
        }
        if (keyframesAux.size() + covKeyframes.size() < maxCovKeyframes_) {
            for (auto&[idKey, cov]: keyframesAux) {
                covKeyframes.insert({idKey, (*keyframes)[idKey]});
                covKeyframes_i.insert({idKey, (*keyframes)[idKey]});
            }
        } else {
            int numKeyframesToAdd = maxCovKeyframes_ - covKeyframes.size();
            size_t keyId_i;
            for (int it{0}; it < numKeyframesToAdd; ++it) {
                double minDistance{10000.0};
                for (auto&[idKey, cov]: keyframesAux) {
                    if (cov->distance < minDistance) {
                        minDistance = cov->distance;
                        keyId_i = idKey;
                    }
                }
                covKeyframes.insert({keyId_i, (*keyframes)[keyId_i]});
                keyframesAux.erase(keyId_i);
            }
            return;
        }
    }

    if(covKeyframes_i.empty()){
        covKeyframes.insert({refKeyframe_->refKeyId,(*keyframes)[refKeyframe_->refKeyId]});
        covKeyframes_i.insert({refKeyframe_->refKeyId,(*keyframes)[refKeyframe_->refKeyId]});
    }

    //First breath search
    int numIt{0};
    while((covKeyframes.size() <maxCovKeyframes_)&&(numIt < numKeyframesWindowOptimization))
    {
        map<size_t, typeFrame> keyframesAux{};
        for (auto&[idKey, cov]: covKeyframes_i) {
            auto keyframe = (*keyframes)[idKey];
            size_t refKeyId = keyframe->refKeyId;
            if((keyframesAux.find(refKeyId) == keyframesAux.end())&&(covKeyframes.find(refKeyId) == covKeyframes.end())){
                keyframesAux.insert({refKeyId,(*keyframes)[refKeyId]});
            }
        }

        covKeyframes_i.clear();
        if (keyframesAux.size() + covKeyframes.size() < maxCovKeyframes_) {
            for (auto&[idKey, cov]: keyframesAux) {
                covKeyframes.insert({idKey, (*keyframes)[idKey]});
                covKeyframes_i.insert({idKey, (*keyframes)[idKey]});
            }
        } else {
            int numKeyframesToAdd = maxCovKeyframes_ - covKeyframes.size();
            size_t keyId_i;
            for (int it{0}; it < numKeyframesToAdd; ++it) {
                double minDistance{10000.0};
                double distance{};
                for (auto&[idKey, cov]: keyframesAux) {
                    distance = refKeyframe_->distanceToFrame((*keyframes)[idKey]);
                    if (distance < minDistance) {
                        minDistance = distance;
                        keyId_i = idKey;
                    }
                }
                covKeyframes.insert({keyId_i, (*keyframes)[keyId_i]});
                keyframesAux.erase(keyId_i);
            }
            return;
        }
        ++numIt;
    }

}

void IDNav::TrackingFrontEnd::get_N_covisibleKeyframes(unordered_map<size_t,typeFrame>& covKeyframes,
                                                       typeFrame& refKeyframe_,
                                                       typeFrame& trackedFrame_,
                                                       unordered_map<size_t,typeFrame>& keyframes_,
                                                       unordered_map<size_t,Covisibility>& keyframesCov_,
                                                       const double maxDistance_,
                                                       const double minVisiblePointsRatio_,
                                                       int maxCovKeyframes){

    //
    covKeyframes.clear();
    covKeyframes.insert({refKeyframe_->keyId,refKeyframe_});

    //
    unordered_map<size_t,Covisibility*> keyframesAux{};
    for(auto& [idKey,cov]: keyframesCov_){
        if((cov.distance < maxDistance_)&&(cov.inliersRatio > minVisiblePointsRatio_)){
            auto it = keyframes_.find(idKey);
            if(it != keyframes_.end()){
                keyframesAux.insert({idKey, &(cov)});
            }
        }
    }

    //
    dataType keyframeDistance{0.0};
    typeFrame windowKeyframe_i;
    vector<size_t>keyIds{};
    dataType distance;
    while((keyframeDistance < maxDistance_)&&(!keyframesAux.empty())){
        keyIds.clear();
        for(auto& [idKey,cov]: keyframesAux){
            if(covKeyframes.size() == maxCovKeyframes){
                keyframeDistance = maxDistance_;
                break;
            }
            distance = trackedFrame_->distanceToFrame(keyframes_[idKey]);
            if(distance < keyframeDistance){
                covKeyframes.insert({idKey, keyframes_[idKey]});
                keyIds.push_back(idKey);
            }
        }
        for(size_t& idKey: keyIds){
            keyframesAux.erase(idKey);
        }
        keyframeDistance += (maxDistance_/100.0);
    }
}

void IDNav::TrackingFrontEnd::performRelocalization(){
    triggerLoops();

    /*static bool first{true};
    if(!first) return;
    dataType distance{};
    dataType covisibilityRatio{};
    for(auto& [idKey,keyframe]: *keyframes){
        if(refKeyframe->keyId == idKey) continue;
        if(refKeyframe->keyframes.find(keyframe) == refKeyframe->keyframes.end()){
            distance = refKeyframe->distanceToFrame(keyframe);
            if(distance < 0.05){
                covisibilityRatio = refKeyframe->getCovisibilityRatio(keyframe);
                if(covisibilityRatio > 0.5){
                    if(refKeyframe->keyId - keyframe->keyId > 50){
                        cout << "Potential keyframe to relocalize "<< endl;
                        mat4 Tji;
                        cout << "distance 1 = "<< refKeyframe->distanceToFrame(keyframe) << endl;
                        ria->relocalizeFrame(keyframe,keyframesForTracking,refKeyframe,keyframe->pose,speed,speedCovInv,Tji);
                        if(ria->isTrackingSuccessful()){
                            conectFrames(refKeyframe,keyframe, Tji);
                            for(auto& [keyframe_relocalize,Tkj]: keyframe->keyframes){
                                mat4 Tki = Tkj * Tji;
                                conectFrames(refKeyframe, keyframe_relocalize,Tki);
                            }
                            poseGraphOptimizer->optimizePoseGraph(keyframes);
                            BA->resetOptimization();
                            BA->prepareOptimization(*keyframes,"iterativeOptimization");
                            BA->optimize(100);
                            cout << "distance 3 = "<< refKeyframe->distanceToFrame(keyframe) << endl;
                            first = false;
                        }
                    }

                }
            }
        }
    }*/
}

void IDNav::TrackingFrontEnd::setKeyframeCovisibility(const dataType& maxKeyframeDistance_ , const dataType& minVisiblePointsRatio_){
    maxKeyframeDistance = maxKeyframeDistance_;
    minVisiblePointsRatio = minVisiblePointsRatio_;
    // Sparse keyframes are up to ~3 m apart (and up to 10 frames), so the
    // covisibility-graph radius must be allowed to exceed the old 2.0 m cap.
    if(maxKeyframeDistance > 6.0)
        maxKeyframeDistance = 6.0;
    if(maxKeyframeDistance < 0.1)
        maxKeyframeDistance = 0.1;
    if(minVisiblePointsRatio > 1.0)
        minVisiblePointsRatio = 1.0;
    if(minVisiblePointsRatio < 0.0)
        minVisiblePointsRatio = 0.0;
}

void IDNav::TrackingFrontEnd::set_numKeyframesWindowOptimization(const int& numKeyframesWindowOptimization_){
    numKeyframesWindowOptimization = numKeyframesWindowOptimization_;
    if(numKeyframesWindowOptimization > 50) numKeyframesWindowOptimization = 50;
    if(numKeyframesWindowOptimization < 2) numKeyframesWindowOptimization = 2;
}

// SAVE TRAJECTORY FUNCTIONS

void IDNav::TrackingFrontEnd::saveFrameInTrajectory(){
#ifdef COUT_COMPLETE_PIPELINE
    cout << "    [TrackingFrontend] saveFrameInTrajectory()" << endl;
#endif
    {
        trajectory.insert({trackedFrame->frameId, make_shared<RelativePose>(trackedFrame,refKeyframe_hc)});
    }
}