//
// Created by afontan on 7/6/21.
//
#include "../../include/Tracker/CeresTracker.h"
#include "../../utils/SIDProf.h"


void IDNav::CeresTracker::estimatePoseCoarse(vecPt& hgpForTracking_, vecFt& featuresForTracking_,
                                             typeFrame& trackedFrame_, dataType poseGuess_ [6]) const {

    Pose pose0{trackedFrame_->pose};

    ceres::Problem::Options problemOptions;
    auto *eval_function = new CeresTracker::evaluationCallbackPose(trackedFrame_, &pose0, poseGuess_);
    problemOptions.evaluation_callback = eval_function;
    ceres::Problem problemPose{problemOptions};

    for (typePt & pt: hgpForTracking_) {
        ceres::CostFunction *cost_function = new PhotometricReprojectionErrorCoarse(pt, trackedFrame_);
        problemPose.AddResidualBlock(cost_function, new ceres::CauchyLoss(tstudentTh_patch), poseGuess_);
    }

    for (typeFt& ft: featuresForTracking_) {
        ceres::CostFunction *cost_function = new CeresTracker::GeometricReprojectionError(ft, trackedFrame_);
        problemPose.AddResidualBlock(cost_function, new ceres::CauchyLoss(tstudentTh_reproj), poseGuess_);
    }

    ceres::Solver::Summary poseSummary{};
    ceres::Solve(solverCoarsePoseOptions, &problemPose, &poseSummary);
    if(SIDProf::enabled()){
        SIDProf::addGlobal("coarse_iter", double(poseSummary.iterations.size()));
        SIDProf::addGlobal(poseSummary.termination_type == ceres::CONVERGENCE ? "coarse_conv" : "coarse_other", 1.0);
    }
    trackedFrame_->pose.copyPoseFrom(pose0);

    delete eval_function;
}

void IDNav::CeresTracker::estimatePose(vecPt& hgpForTracking_, vecFt& featuresForTracking_, typeFrame& trackedFrame_,
                                       dataType updatePose_ [6],
                                       const TrackerSensorPrior* sensorPrior_) const{

    Pose pose0{trackedFrame_->pose};

    ceres::Problem::Options problemOptions;
    auto *eval_function = new CeresTracker::evaluationCallbackPose(trackedFrame_, &pose0, updatePose_);
    problemOptions.evaluation_callback = eval_function;
    ceres::Problem problemPose{problemOptions};

    for (typePt & pt: hgpForTracking_) {
        ceres::CostFunction *cost_function = new PhotometricReprojectionError(pt, trackedFrame_);
        problemPose.AddResidualBlock(cost_function, new ceres::CauchyLoss(tstudentTh_patch), updatePose_);
    }

    for (typeFt& ft: featuresForTracking_) {
        ceres::CostFunction *cost_function = new CeresTracker::GeometricReprojectionError(ft, trackedFrame_);
        problemPose.AddResidualBlock(cost_function, new ceres::CauchyLoss(tstudentTh_reproj), updatePose_);
    }

    // Front-end joint tracking: sensor residuals on the current pose (same weights /
    // Huber deltas as the window BA C2 factors; disabled in mode<=0 since prior is empty).
    if(sensorPrior_){
        if(sensorPrior_->hasImu){
            ImuRotCostFixedRef* f = new ImuRotCostFixedRef();
            f->Rcw0 = pose0.Rcw;
            f->tcw0 = pose0.tcw;
            f->Rwb_ref = sensorPrior_->Rwb_ref;
            f->Rcb = sensorPrior_->Rcb;
            f->dR = sensorPrior_->dR;
            f->sqrtInfo = std::sqrt(sensorPrior_->imuInfo);
            ceres::CostFunction* cost =
                new ceres::NumericDiffCostFunction<ImuRotCostFixedRef, ceres::CENTRAL, 3, 6>(f);
            problemPose.AddResidualBlock(cost, new ceres::HuberLoss(sensorPrior_->imuHuber), updatePose_);
        }
        if(sensorPrior_->hasWheel){
            WheelPathCostFixedRef* f = new WheelPathCostFixedRef();
            f->Rcw0 = pose0.Rcw;
            f->tcw0 = pose0.tcw;
            f->pwb_ref = sensorPrior_->pwb_ref;
            f->tcb = sensorPrior_->tcb;
            f->length = sensorPrior_->wheelLength;
            f->sqrtInfo = std::sqrt(sensorPrior_->wheelInfo);
            ceres::CostFunction* cost =
                new ceres::NumericDiffCostFunction<WheelPathCostFixedRef, ceres::CENTRAL, 1, 6>(f);
            problemPose.AddResidualBlock(cost, new ceres::HuberLoss(sensorPrior_->wheelHuber), updatePose_);
        }
        if(sensorPrior_->hasStar){
            StarYawCost* f = new StarYawCost();
            f->Rcw0 = pose0.Rcw;
            f->tcw0 = pose0.tcw;
            f->Rwg = sensorPrior_->Rwg;
            f->delta = sensorPrior_->starDelta;
            f->psiAbs = sensorPrior_->psiAbs;
            f->sqrtInfo = std::sqrt(sensorPrior_->starInfo);
            ceres::CostFunction* cost =
                new ceres::NumericDiffCostFunction<StarYawCost, ceres::CENTRAL, 1, 6>(f);
            problemPose.AddResidualBlock(cost, new ceres::HuberLoss(sensorPrior_->starHuber), updatePose_);
        }
        if(sensorPrior_->hasNonholo){
            NonholoCostFixedRef* f = new NonholoCostFixedRef();
            f->Rcw0 = pose0.Rcw;
            f->tcw0 = pose0.tcw;
            f->tcb = sensorPrior_->tcb;
            f->pwbPrev = sensorPrior_->pwb_prev;
            f->u = sensorPrior_->uAllowed.normalized();
            f->sqrtInfo = std::sqrt(sensorPrior_->nonholoInfo);
            ceres::CostFunction* cost =
                new ceres::NumericDiffCostFunction<NonholoCostFixedRef, ceres::CENTRAL, 3, 6>(f);
            problemPose.AddResidualBlock(cost, new ceres::HuberLoss(sensorPrior_->nonholoHuber), updatePose_);
        }
        // C1 stereo depth/scale anchor (forward-translation observability).
        if(sensorPrior_->hasDepth){
            for(const auto& obs : sensorPrior_->depthObs){
                DepthCostFixedRef* f = new DepthCostFixedRef();
                f->Rcw0 = pose0.Rcw;
                f->tcw0 = pose0.tcw;
                f->Pw = obs.Pw;
                f->zMeas = obs.zMeas;
                f->sqrtInfo = std::sqrt(sensorPrior_->depthInfo);
                ceres::CostFunction* cost =
                    new ceres::NumericDiffCostFunction<DepthCostFixedRef, ceres::CENTRAL, 1, 6>(f);
                problemPose.AddResidualBlock(cost, new ceres::HuberLoss(sensorPrior_->depthHuber), updatePose_);
            }
        }
    }

    ceres::Solver::Summary poseSummary{};
    ceres::Solve(solverRefinedPoseOptions, &problemPose, &poseSummary);
    if(SIDProf::enabled()){
        SIDProf::addGlobal("refine_pose_iter", double(poseSummary.iterations.size()));
        SIDProf::addGlobal(poseSummary.termination_type == ceres::CONVERGENCE ? "refine_pose_conv" : "refine_pose_other", 1.0);
    }
    trackedFrame_->pose.copyPoseFrom(pose0);

    delete eval_function;

}

void IDNav::CeresTracker::estimatePhotoParameters(vecPt& hgpForTracking_, typeFrame& trackedFrame_, dataType& photoScalar_,dataType& photoBias_) const {

    dataType photoScalar0{photoScalar_};
    dataType photoBias0{photoBias_};

    ceres::Problem::Options problemOptions;
    auto *eval_function = new CeresTracker::evaluationCallbackPhotoParameters(trackedFrame_, &photoScalar_, &photoBias_);
    problemOptions.evaluation_callback = eval_function;
    ceres::Problem problemPhotoParameters{problemOptions};

    problemPhotoParameters.AddParameterBlock(&photoScalar_, 1);
    problemPhotoParameters.AddParameterBlock(&photoBias_, 1);

    for (typePt & pt: hgpForTracking_) {
        ceres::CostFunction *cost_function = new PhotometricParametersReprojectionError(pt, trackedFrame_);
        problemPhotoParameters.AddResidualBlock(cost_function, new ceres::CauchyLoss(tstudentTh_patch_photoParameters), &photoScalar_, &photoBias_);
    }

    /*if(!hgpForTracking_.empty()){
        problemPhotoParameters.SetParameterLowerBound(&photoScalar_, 0, -0.04);
        problemPhotoParameters.SetParameterUpperBound(&photoScalar_, 0, 0.04);
        problemPhotoParameters.SetParameterLowerBound(&photoBias_, 0, -10.0);
        problemPhotoParameters.SetParameterUpperBound(&photoBias_, 0, 10.0);
    }*/

    ceres::Solver::Summary photoParametersSummary{};
    ceres::Solve(solverPhotoParametersOptions, &problemPhotoParameters, &photoParametersSummary);
    if(SIDProf::enabled()){
        SIDProf::addGlobal("photo_iter", double(photoParametersSummary.iterations.size()));
        SIDProf::addGlobal(photoParametersSummary.termination_type == ceres::CONVERGENCE ? "photo_conv" : "photo_other", 1.0);
    }

    trackedFrame_->set_photo_parameters(photoScalar0,photoBias0);

    delete eval_function;

}