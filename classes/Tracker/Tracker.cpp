//
// Created by font_al on 1/31/20.
//

#include "../../include/Tracker/Tracker.h"
#include "../../utils/informationFunctions.h"
#include "../../include/SensorFusion.h"
#include "../../include/PointSelector.h"
#include "../../utils/SIDProf.h"
#include <cmath>

void IDNav::Tracker::trackFrame(typeFrame& trackedFrame_, unordered_map<size_t,typeFrame>& keyframes_, typeFrame& refKeyframe_,
                            const Pose& pose0_ , const vec6& speed_, const mat6& speedCovInv_){
    try {

        trackFrameProfiler.begin();
        { SIDProf::Scoped _sp("ceres_init");
          setInitialState(trackedFrame_, keyframes_ , refKeyframe_, pose0_, speed_, speedCovInv_); }
        { SIDProf::Scoped _sp("ceres_coarse");
          tracking_ceres(1e-3, 3); }

        { SIDProf::Scoped _sp("ceres_setrefine");
          setRefineState(); }
        for(int it{0}; it < 2; ++it){
            { SIDProf::Scoped _sp("ceres_cov_erase");
              correctCovariancesFromResiduals()->eraseOutliers(); }
            { SIDProf::Scoped _sp("ceres_refine");
              refine_tracking_ceres(1e-2,1000); }
        }
        { SIDProf::Scoped _sp("ceres_cov_erase");
          correctCovariancesFromResiduals()->eraseOutliers(); }

        { SIDProf::Scoped _sp("ceres_check_finish");
          if(!checkTrackingSucceed()){
              // Quality rejection (low inlier ratio / high photometric error) is a
              // normal outcome under sparse keyframes, not an exception: the
              // frontend routes it to the sensor-prediction fallback.
              std::cout << LIGTH_RED_COUT << "    [Tracker] quality rejection (handled):"
                        << " inliers " << numHgpInliers_refKey + numFtInliers_refKey
                        << "/" << numHgpAvailable_refKey + numFtAvailable_refKey
                        << " ratio=" << inliersRatio << " < " << minInliersRatio
                        << RESET_COUT << std::endl;
              finishOptimization();
              resetOptimization();
              trackFrameProfiler.end();
              return;
          }
          finishOptimization(); }

        trackingSucceed = true;
        trackFrameProfiler.end();
        //*(covCorr_Log) << std::setprecision(16) << onlinePhotoCorr << " " << onlineReprojCorr << "\n";

        //*(covCorr_Log) << std::setprecision(16) << onlinePhotoCorr << "\n";

        return;
    }
    catch (const Tracker::TrackerFail &t) {
        static int numExceptions{0};
        ++numExceptions;
        std::cout << LIGTH_RED_COUT << "    [Tracker] exception (#"<< numExceptions<<"): "<<t.errorMessage() << RESET_COUT << endl;
        cout << LIGTH_RED_COUT << "        hgp inliers = " << numHgpInliers_refKey << "/" << numHgpAvailable_refKey << " = " << float(numHgpInliers_refKey)/float(numHgpAvailable_refKey)<< RESET_COUT << endl;
#ifdef ACTIVE_FEATURES
        cout << LIGTH_RED_COUT << "        ft inliers = " << numFtInliers_refKey << "/" <<  numFtAvailable_refKey << " = " << float(numFtInliers_refKey)/float(numFtAvailable_refKey)<< RESET_COUT << endl;
#endif
        cout << LIGTH_RED_COUT << "        point inliers = " << numHgpInliers_refKey +  numFtInliers_refKey << "/" <<  numHgpAvailable_refKey + numFtAvailable_refKey << " = " <<
             float(numHgpInliers_refKey + numFtInliers_refKey )/float(numHgpAvailable_refKey + numFtAvailable_refKey) << " < " << minInliersRatio<< RESET_COUT << endl;
        cout << LIGTH_RED_COUT << "        photo error mean = " << abs(photoErrorMean) << " < " << photoErrorMeanMax << RESET_COUT << endl;

        finishOptimization();
        resetOptimization();
        trackFrameProfiler.end();
    }
}

// This function initializes all variables for the optimization process
void IDNav::Tracker::setInitialState(typeFrame& trackedFrame_, unordered_map<size_t,typeFrame>& keyframes_, typeFrame& refKeyframe_,
                                    const Pose& pose0_ ,
                                    const vec6& speed_, const mat6& speedCovInv_ ){

    // Set Tracking members
    trackedFrame = trackedFrame_;
    refKeyframe = refKeyframe_;
    keyframes = keyframes_;

    // Cluster visible points respect their reference keyframe
    refKeyframe->hgp = refKeyframe->hgp0;

    hgpForTracking.clear();
    hgpForTrackingMap.clear();
    featuresForTracking.clear();
    featuresForTrackingMap.clear();

    unordered_map<size_t,typeFrame> keyframes_aux{};
    keyframes_aux.insert({refKeyframe->keyId,refKeyframe});
    clusterPoints( keyframes_aux);

    // Init point covariances
    initProjectionCovariances();
    ceresTracker->set_tstudent2(tstudent2_p_init, numDofPhoto, numDofReproj);

    // Save input state in case reset is needed
    saveInputState();

    // Set initial pose estimation
    trackedFrame->setPose(pose0_);

    // Set kinematic prior
    speedPrior = speed_;
    covInvPrior = speedCovInv_;

    // Set tracking state
    trackingSucceed = false;

    // Front-end joint tracking: build sensor prior against the reference keyframe.
    buildSensorPrior();
}

void IDNav::Tracker::buildSensorPrior(){
    sensorPrior_ = TrackerSensorPrior();
    SensorFusion& sf = SensorFusion::instance();
    if(!sf.imuEnabled()) return;
    // Front-end rotation-prior strength (env override for C1 tuning). The window BA
    // keeps imuInfo=200; the per-frame tracker benefits from a tighter rotation
    // prior because distant terrain makes rotation and forward translation nearly
    // ambiguous in the photometric cost.
    if(sf.c1Mode()){
        if(const char* e = std::getenv("SID_TRK_IMU_INFO")){
            const double v = std::atof(e);
            if(v > 0.0) sensorPrior_.imuInfo = v;
        }
        if(const char* e = std::getenv("SID_TRK_IMU_HUBER")){
            const double v = std::atof(e);
            if(v > 0.0) sensorPrior_.imuHuber = v;
        }
    }
    if(!trackedFrame || !refKeyframe) return;
    const double tRef = refKeyframe->grayImgTs;
    const double tCur = trackedFrame->grayImgTs;
    if(!(tCur > tRef)) return;
    const double dt = tCur - tRef;
    if(dt < 0.05 || dt > 10.0) return;
    const Pose& refPose = refKeyframe->pose;

    Eigen::Matrix3d dR;
    if(sf.imuRotationDelta(tRef, tCur, dR)){
        sensorPrior_.hasImu = true;
        sensorPrior_.Rwb_ref = refPose.Rwc * sf.Rcb;
        sensorPrior_.Rcb = sf.Rcb;
        sensorPrior_.dR = dR;
    }

    if(sf.wheelEnabled()){
        double len = 0.0;
        if(sf.pathLength(tRef, tCur, len)){
            sensorPrior_.hasWheel = true;
            sensorPrior_.pwb_ref = refPose.twc + refPose.Rwc * sf.tcb;
            sensorPrior_.tcb = sf.tcb;
            sensorPrior_.wheelLength = len;
        }
    }

    if(sf.starEnabled()){
        double psiAbs = 0.0;
        if(sf.lookupPsi(tCur, psiAbs) && sf.deltaInitialized()){
            sensorPrior_.hasStar = true;
            sensorPrior_.Rwg = sf.Rwg;
            sensorPrior_.starDelta = sf.deltaYaw();
            sensorPrior_.psiAbs = psiAbs;
        }
    }

    // C1 translation anchor: current-frame stereo depth of every matched keyframe
    // feature. The direct photometric term has a flat basin along the optical axis
    // (far/low-texture terrain), so the tracker accepts whatever along-track step
    // the predictor seeds; this residual measures the depth of the same physical
    // point with the *current* stereo pair and therefore observes forward motion
    // directly. Active only when no wheel path length is available (C1).
    if(sf.c1Mode()){
        if(const char* e = std::getenv("SID_C1_DEPTH_INFO")){
            const double v = std::atof(e); if(v > 0.0) sensorPrior_.depthInfo = v;
        }
        if(const char* e = std::getenv("SID_C1_DEPTH_HUBER")){
            const double v = std::atof(e); if(v > 0.0) sensorPrior_.depthHuber = v;
        }
        if(!std::getenv("SID_C1_NO_DEPTH")){
            auto addDepthObs = [&](double x, double y, double zc, double u, double v){
                float z = 0.f;
                const int iu = int(std::lround(u));
                const int iv = int(std::lround(v));
                if(!PointSelector::thereIsDepthKinect(z, iu, iv, trackedFrame->depthImg,
                                                      float(MAX_DEPTH_VALUE))) return;
                if(!(z > 0.3f)) return;
                TrackerSensorPrior::DepthObs obs;
                obs.Pw = Eigen::Vector3d(x, y, zc);
                obs.zMeas = double(z);
                sensorPrior_.depthObs.push_back(obs);
            };
            // Photometric patches: their u,v were projected with the predicted pose
            // by clusterPoints(); the same physical point re-measured by the current
            // stereo pair gives a dense along-track constraint.
            // Default: matched AKAZE features only. HGP patch depth (re-projected pixel,
// less reliable correspondence during turns) is opt-in via SID_C1_HGP_DEPTH=1.
            const bool useHgpDepth = (std::getenv("SID_C1_HGP_DEPTH") &&
                                      std::atoi(std::getenv("SID_C1_HGP_DEPTH")) == 1);
            if(useHgpDepth){
                for(auto& kv : clustered_hgpForTracking){
                    for(auto& pt : kv.second){
                        if(!pt) continue;
                        addDepthObs(pt->X[0], pt->Y[0], pt->Z[0], pt->u[0], pt->v[0]);
                    }
                }
            }
            // Matched AKAZE features (bearing-rich, fewer but less depth-noisy).
            for(auto& kv : clustered_featuresForTracking){
                for(auto& ft : kv.second){
                    if(!ft || !ft->matchedKeypt) continue;
                    addDepthObs(ft->X[0], ft->Y[0], ft->Z[0],
                                ft->matchedKeypt->pt.x, ft->matchedKeypt->pt.y);
                }
            }
            sensorPrior_.hasDepth = !sensorPrior_.depthObs.empty();
        }
    }
    // C1 rover nonholonomic inter-frame residual (no lateral/vertical slip).
    if(sf.c1Mode() && hasPrevPose_ && std::getenv("SID_C1_NO_NONHOLO") == nullptr){
        if(const char* e = std::getenv("SID_C1_NH_INFO")){
            const double v = std::atof(e); if(v > 0.0) sensorPrior_.nonholoInfo = v;
        }
        if(const char* e = std::getenv("SID_C1_NH_HUBER")){
            const double v = std::atof(e); if(v > 0.0) sensorPrior_.nonholoHuber = v;
        }
        const Eigen::Matrix3d RwbPrev = prevPoseRwc_ * sf.Rcb;
        const Eigen::Matrix3d RwbPred = trackedFrame->pose.Rwc * sf.Rcb;
        const Eigen::Matrix3d Rrel = RwbPrev.transpose() * RwbPred;
        Eigen::AngleAxisd aa(Rrel);
        const Eigen::Matrix3d dRmid =
            Eigen::AngleAxisd(0.5 * aa.angle(), aa.axis()).toRotationMatrix();
        sensorPrior_.hasNonholo = true;
        sensorPrior_.pwb_prev = prevPoseTwc_ + prevPoseRwc_ * sf.tcb;
        sensorPrior_.uAllowed = RwbPrev * dRmid * Eigen::Vector3d::UnitX();
    }
    // C1: correct the predicted pose with a robust 1-D forward step measured by the
    // stereo depths (before the photometric solve uses it as its initial guess).
    // The direct photometric cost has a flat along-track basin, so the tracker
    // cannot pull itself out of a bad seed; the stereo depth of the same physical
    // points is an independent, well-conditioned forward-motion measurement.
    static const double turnGate = [](){
        const char* e = std::getenv("SID_C1_TURN_GATE");
        const double v = e ? std::atof(e) : 0.0;   // rad/frame; 0 disables the gate
        return (v >= 0.0) ? v : 0.0;
    }();
    const double intervalRot = [&](){
        const Eigen::Matrix3d Rrel = (prevPoseRwc_ * sf.Rcb).transpose()
                                   * (trackedFrame->pose.Rwc * sf.Rcb);
        return Eigen::AngleAxisd(Rrel).angle();
    }();
    if(sf.c1Mode() && sensorPrior_.hasNonholo && sensorPrior_.hasDepth
       && !std::getenv("SID_C1_NO_DCORR")
       && !(turnGate > 0.0 && intervalRot > turnGate)){
        const Eigen::Matrix3d Rcw = trackedFrame->pose.Rcw;
        const Eigen::Vector3d tcw = trackedFrame->pose.tcw;
        const Eigen::Vector3d u = sensorPrior_.uAllowed.normalized();
        const double cu = (Rcw * u).z();
        double s = 0.0;
        if(std::fabs(cu) > 1e-3){
            for(int it = 0; it < 4; ++it){
                double num = 0.0, den = 0.0;
                for(const auto& o : sensorPrior_.depthObs){
                    const double z0 = (Rcw * o.Pw + tcw).z();
                    const double d0 = z0 - o.zMeas;
                    const double r = d0 - cu * s;
                    const double delta = 0.15 * std::max(o.zMeas, 0.5);
                    const double w = (std::fabs(r) <= delta) ? 1.0 : delta / std::fabs(r);
                    num += w * cu * d0;
                    den += w * cu * cu;
                }
                if(den < 1e-6) break;
                s = num / den;
            }
        }
        s = std::max(-0.6, std::min(0.8, s));
        if(std::isfinite(s) && std::fabs(s) > 1e-4){
            Pose p = trackedFrame->pose;
            p.set_T_wc(p.twc + u * s, p.Rwc);
            trackedFrame->pose.copyPoseFrom(p);
            if(std::getenv("SID_PRED_DEBUG")){
                std::cerr << "[SENSOR] depthCorr s=" << s << std::endl;
            }
        }
    }
    if(std::getenv("SID_PRED_DEBUG")){
        std::cerr << "[SENSOR] depthObs=" << sensorPrior_.depthObs.size()
                  << " nh=" << int(sensorPrior_.hasNonholo)
                  << " (wheel=" << int(sensorPrior_.hasWheel)
                  << " imu=" << int(sensorPrior_.hasImu) << ")" << std::endl;
    }
}

void IDNav::Tracker::clusterPoints(unordered_map<size_t,typeFrame>& keyframes_){
    clustered_hgpForTracking.clear();
    clustered_featuresForTracking.clear();
    numHgpAvailable = 0;
    numFtAvailable = 0;
    vecPt hgp_aux{};
    vecFt features_aux{};
    for(auto& [keyId,keyframe]: keyframes_){
        keyframe->getVisiblePointsIn(trackedFrame, hgp_aux, features_aux);

        for(typePt& pt: hgp_aux){
            clustered_hgpForTracking[keyframe].push_back(pt);
        }
        numHgpAvailable += hgp_aux.size();

        for(typeFt& ft: features_aux){
            clustered_featuresForTracking[keyframe].push_back(ft);
        }
        numFtAvailable += features_aux.size();
    }
}

void IDNav::Tracker::initProjectionCovariances(){
    dataType photoStd_ = trackedFrame->cam->get_imgPhotoStd();
    dataType geoInf_ = 1.0/trackedFrame->cam->get_imgGeoStd();
    dataType geoInf;
    for(auto&[keyframe, hgp]: clustered_hgpForTracking) {
        for(typePt& pt: hgp){
            pt->photoStd =  photoStd_;
            pt->photoStd0 =  pt->photoStd;
        }
    }
    for(auto&[keyframe, features]: clustered_featuresForTracking){
        for(typeFt& ft: features){
            geoInf = geoInf_*ft->minSize*2.0/(ft->keyPtRef.size + ft->matchedKeypt->size);
            ft->geoInf =  geoInf * mat2::Identity();
            ft->geoInf0 = ft->geoInf;
        }
    }
}

void IDNav::Tracker::saveInputState(){
    poseInput.copyPoseFrom(trackedFrame->pose);
    phScalar_input = trackedFrame->phScalar;
    phBias_input = trackedFrame->phBias;
}

void IDNav::Tracker::setRefineState(){
    if((emergencySettings)||(keyframes.size() < 3)){
        refKeyframe->hgp = refKeyframe->hgp0;
    }

    clusterPoints(keyframes);
    estimateCovariancesWithModel();
    ceresTracker->set_tstudent2(tstudent2_p_refine,numDofPhoto,numDofReproj);
}

void IDNav::Tracker::estimateCovariancesWithModel(){
    const dataType fx{trackedFrame->cam->getFocalLengthX()},fy{trackedFrame->cam->getFocalLengthY()};
    const CovCalibration* photoCal = trackedFrame->cam->get_photoDef2_param();
    const CovCalibration* geoCal = trackedFrame->cam->get_geoDef2_param();
    mat3 R{};

    for (auto &[keyframe,hgp] : clustered_hgpForTracking) {
        R = trackedFrame->pose.Rcw * keyframe->pose.Rwc;
        for(typePt& pt: hgp) {
            pt->photoStd = pt->estimatePhotoStd(fx,fy,R,photoCal);
            pt->photoStd0 = pt->photoStd;
        }
    }

    for (auto &[keyframe,features] : clustered_featuresForTracking) {
        R = trackedFrame->pose.Rcw * keyframe->pose.Rwc;
        for(typeFt& ft: features) {
            ft->geoInf = ft->estimateGeoInf(fx,fy,R,geoCal,*ft->matchedKeypt);
            ft->geoInf0 = ft->geoInf;
        }
    }
}
IDNav::Tracker* IDNav::Tracker::correctCovariancesFromResiduals(){
    dataType photoStdCorr{1.0},reprojStdCorr{1.0};
    estimateCovariancesFromResiduals(photoStdCorr, reprojStdCorr);

    for (auto &[keyframe, hgp]: clustered_hgpForTracking) {
        for (typePt &pt: hgp) {
            pt->photoStd = photoStdCorr * pt->photoStd0;
        }
    }

    for (auto &[keyframe,features] : clustered_featuresForTracking ) {
        for(typeFt& ft: features){
            ft->geoInf = ft->geoInf0/reprojStdCorr;
        }
    }
    return this;
}

void IDNav::Tracker::estimateCovariancesFromResiduals(dataType& photoStdOnline_, dataType& reprojStdOnline_) {

    photoStdOnline_ = 1.0;
    reprojStdOnline_ = 1.0;

    {
        vector<dataType> pixelPhotoErrors{};
        vector<vecX> patchPhotoErrors{};
        vecX e = vecX::Zero(PATCH_SIZE);
        vecPt visibleHgp{};
        for (typePt &pt: clustered_hgpForTracking[refKeyframe]) {
            trackedFrame->XYZ_2_uv(pt);
            if (trackedFrame->cam->isPointIn(pt)) {
                visibleHgp.push_back(pt);
                trackedFrame->extract_I_and_G_BilinInt(pt);
                trackedFrame->get_PhotometricError(e, pt, 0);
                patchPhotoErrors.push_back(e);
                for(int iPatch{0}; iPatch < pt->ptSize; ++iPatch){
                    pixelPhotoErrors.push_back(e(iPatch));
                }
            }
        }
        photoErrorMean = vectorMean(pixelPhotoErrors);

        double chi2Photo;
        int indexPt{0};
        vector<dataType> chi2Errors{};
        for(typePt& pt: visibleHgp){
            chi2Photo = (patchPhotoErrors[indexPt].array() - photoErrorMean).square().sum()/ pow(pt->photoStd0, 2);
            chi2Errors.push_back(chi2Photo);
            ++indexPt;
        }

        if (chi2Errors.size() > 40){
            std::sort (chi2Errors.begin(), chi2Errors.end());
            dataType testChi2 =  chi2Errors[int(tstudent2_p_refine*chi2Errors.size()/100.0)];
            dataType test50 =  chi2Errors[int(50.0*chi2Errors.size()/100.0)];
            dataType testChi2_est = tstudent2FromMedian(numDofPhoto,tstudent2_p_refine,test50) ;
            dataType correction_1 = sqrt(testChi2/tstudent2(numDofPhoto,tstudent2_p_refine));
            dataType correction_2 = sqrt(testChi2_est/tstudent2(numDofPhoto,tstudent2_p_refine));

            if(correction_2 > correction_1){
                photoStdOnline_ = correction_1;
            }else{
                photoStdOnline_ = correction_2;
            }
        }
        else photoStdOnline_ = 1.0;
        onlinePhotoCorr = photoStdOnline_;
    }

    {
        vector<dataType> chi2Errors{};
        vec2 e_geo_i = vec2::Zero();
        dataType chi2Reproj{};
        for (typeFt &ft: clustered_featuresForTracking[refKeyframe]) {
            trackedFrame->XYZ_2_uv(ft);
            e_geo_i(0) = ft->matchedKeypt->pt.x - ft->u[0];
            e_geo_i(1) = ft->matchedKeypt->pt.y - ft->v[0];
            chi2Reproj = e_geo_i.dot(ft->geoInf0 * ft->geoInf0 * e_geo_i);
            chi2Errors.push_back(chi2Reproj);
        }

        if (chi2Errors.size() > 40){
            std::sort (chi2Errors.begin(), chi2Errors.end());
            dataType testChi2 =  chi2Errors[int(tstudent2_p_refine*chi2Errors.size()/100.0)];
            dataType test50 =  chi2Errors[int(50.0*chi2Errors.size()/100.0)];
            dataType testChi2_est = tstudent2FromMedian(numDofReproj,tstudent2_p_refine,test50) ;
            dataType correction_1 = sqrt(testChi2/tstudent2(numDofReproj,tstudent2_p_refine));
            dataType correction_2 = sqrt(testChi2_est/tstudent2(numDofReproj,tstudent2_p_refine));

            if(correction_2 > correction_1){
                reprojStdOnline_ = correction_1;
            }else{
                reprojStdOnline_ = correction_2;
            }
        }
        else reprojStdOnline_ = 1.0;
        onlineReprojCorr = reprojStdOnline_;
    }
}

void IDNav::Tracker::eraseOutliers() {

    { // Erase photometric outliers
        hgpForTracking.clear();
        hgpForTrackingMap.clear();
        numHgpAvailable = 0;
        numHgpAvailable_refKey = 0;
        numHgpInliers_refKey = 0;

        dataType chi2Photo;
        vecX e = vecX::Zero(PATCH_SIZE);
        dataType photoThreshold = tstudent2(numDofPhoto,tstudent2_p_refine);
        for(auto& [keyframe,hgp]: clustered_hgpForTracking){
            for(typePt& pt: hgp){
                trackedFrame->XYZ_2_uv(pt);
                if (trackedFrame->cam->isPointIn(pt)) {
                    ++numHgpAvailable;
                    numHgpAvailable_refKey += (pt->idKey == refKeyframe->keyId);
                    trackedFrame->extract_I_and_G_BilinInt(pt);
                    trackedFrame->get_PhotometricError(e, pt, 0);

                    chi2Photo = (e.array()-photoErrorMean).square().sum() / pow(pt->photoStd, 2);

                    //*(covCorr_Log) << std::setprecision(16) << (e.array()-photoErrorMean).square().sum()/trackedFrame->cam->get_imgPhotoCov() << " " << chi2Photo << "\n";

                    if (chi2Photo < photoThreshold) {
                        hgpForTracking.push_back(pt);
                        hgpForTrackingMap.insert({pt, true});
                        numHgpInliers_refKey += (pt->idKey == refKeyframe->keyId);
                    }
                }
            }
        }
    }

    { // Erase reprojection outliers
        featuresForTracking.clear();
        featuresForTrackingMap.clear();
        numFtAvailable = 0;
        numFtAvailable_refKey = 0;
        numFtInliers_refKey = 0;
        vec2 e_geo_i = vec2::Zero();
        dataType reprojChi2{};
        dataType geothreshold = tstudent2(numDofReproj,tstudent2_p_refine);
        for (auto &[keyframe,features] : clustered_featuresForTracking ) {
            for(typeFt& ft: features){
                trackedFrame->XYZ_2_uv(ft);
                if(trackedFrame->cam->isPointIn(ft)){
                    ++numFtAvailable;
                    numFtAvailable_refKey += (keyframe->keyId == refKeyframe->keyId);
                    e_geo_i(0) = ft->matchedKeypt->pt.x - ft->u[0];
                    e_geo_i(1) = ft->matchedKeypt->pt.y - ft->v[0];
                    reprojChi2 = e_geo_i.dot(ft->geoInf*ft->geoInf*e_geo_i);

                    if(reprojChi2 < geothreshold){
                        featuresForTracking.push_back(ft);
                        featuresForTrackingMap.insert({ft,true});
                        numFtInliers_refKey += (keyframe->keyId == refKeyframe->keyId);
                    }
                }
            }
        }
    }
}

void IDNav::Tracker::finishOptimization(){
    // C1 depth-anchor diagnostics at the final pose.
    depthResMedian = 0.0;
    depthResCount = 0;
    if(sensorPrior_.hasDepth && trackedFrame){
        std::vector<double> rs;
        rs.reserve(sensorPrior_.depthObs.size());
        for(const auto& o : sensorPrior_.depthObs){
            const Eigen::Vector3d pc = trackedFrame->pose.Rcw * o.Pw + trackedFrame->pose.tcw;
            if(pc.z() > 0.1 && o.zMeas > 0.1) rs.push_back(std::log(pc.z() / o.zMeas));
        }
        depthResCount = int(rs.size());
        if(!rs.empty()){
            std::nth_element(rs.begin(), rs.begin() + rs.size()/2, rs.end());
            depthResMedian = rs[rs.size()/2];
        }
    }
    trackedFrame->set_photo_parameters(0.0,0.0);
    speedPrior = vec6::Zero();
    covInvPrior = mat6::Zero();
    clustered_hgpForTracking.clear();
    clustered_featuresForTracking.clear();

    // Erase ouliers from trackedFeatures and observations
    trackedFrame->observations.clear();
    for(auto& [keId,keyframe]: keyframes){
        for(typeFt& ft: keyframe->features){
            if(featuresForTrackingMap.find(ft) != featuresForTrackingMap.end()){
                trackedFrame->observations.insert({ft,*ft->matchedKeypt});
           }
        }
    }

    trackedFrame->cam->setResolution(0);
    refKeyframe->hgp = refKeyframe->hgpInf;
}

bool IDNav::Tracker::checkTrackingSucceed(){

    // Check inliers ratio
    size_t numPointsAvailable = numHgpAvailable_refKey + numFtAvailable_refKey;
    size_t numInliers = numHgpInliers_refKey + numFtInliers_refKey;
    inliersRatio = float(numInliers)/float(numPointsAvailable);
    inliersRatio_hgp = float(numHgpInliers_refKey)/float(numHgpAvailable_refKey);
    inliersRatio_features = float(numFtInliers_refKey)/float(numFtAvailable_refKey);
    if(inliersRatio < minInliersRatio){
        return false;
    }

    if(abs(photoErrorMean) > photoErrorMeanMax){
        return false;
    }

    // Check kinematic prior
    //vec6 speed_i = poseInput.relativeMovement(trackedFrame->pose);
    //if((speed_i-speed_).transpose()*speedCovInv_*(speed_i-speed_)  > 0.352){
    //    throw Tracker::TrackingErrorFail{"Tracking ceres: FAILED",0,0,0,0};
    //}
    return true;
}

void IDNav::Tracker::resetOptimization(){
    trackedFrame->pose.set_T_cw(poseInput.tcw,poseInput.Rcw);
    trackedFrame->set_photo_parameters(phScalar_input,phBias_input);
    trackedFrame->cam->patchSize = PATCH_SIZE;
    trackedFrame->cam->setResolution(0);
    trackedFrame->observations.clear();

    for (auto &[keyframe,hgp] : clustered_hgpForTracking ) {
        for (typePt &pt: hgp) {
            keyframe->uv_2_XYZ(pt);
        }
    }

    // Tracking state
    trackingSucceed = false;

    // Tracking members
    trackedFrame.reset();
    refKeyframe.reset();
    keyframes.clear();

    // Map members
    hgpForTracking.clear();
    clustered_hgpForTracking.clear();
    hgpForTrackingMap.clear();
    featuresForTracking.clear();
    clustered_featuresForTracking.clear();
    featuresForTrackingMap.clear();
    numHgpAvailable = 0;
    numFtAvailable = 0;

    // Input variables
    poseInput = Pose();
    phScalar_input = 0.0;
    phBias_input = 0.0;

    // Kinematic prior
    speedPrior = vec6::Zero();
    covInvPrior = mat6::Zero();
}

bool IDNav::Tracker::isTrackingSuccessful(){
    return trackingSucceed;
}

void IDNav::Tracker::computeTrackingHessian(mat6& totalHessian_){

    int numHgp{0};
    int numHgp_refKey;
    mat6 totalHessian_hgp = mat6::Zero();
    {
        mat16 dI_dx{};
        for(auto&[keyId, keyframe]: keyframes){
            int numHgp_i{0};
            for(typePt& pt: keyframe->hgp){
                if(hgpForTrackingMap.find(pt) != hgpForTrackingMap.end()){
                    trackedFrame->compute_inf_ph_poseJacobian(pt,dI_dx);
                    totalHessian_hgp += dI_dx.transpose() * dI_dx;
                    ++numHgp_i;
                }
            }
            numHgp += numHgp_i;
            if(keyId == refKeyframe->keyId){
                numHgp_refKey = numHgp_i;
            }
        }
    }

    int numFt{0};
    int numFt_refKey;
    mat6 totalHessian_features = mat6::Zero();
    {
        row26 duv_dx{};
        for(auto&[keyId, keyframe]: keyframes){
            int numFt_i{0};
            for(typeFt& ft: keyframe->features){
                if(featuresForTrackingMap.find(ft) != featuresForTrackingMap.end()){
                    trackedFrame->computeInformativeGeoJacobian(ft,duv_dx);
                    totalHessian_features += duv_dx.transpose() * duv_dx;
                    ++numFt_i;
                }
            }
            numFt += numFt_i;
            if(keyId == refKeyframe->keyId){
                numFt_refKey = numFt_i;
            }
        }
    }

    totalHessian_ = (numHgp_refKey + numFt_refKey)*(totalHessian_hgp + totalHessian_features)/(numHgp + numFt);
}


