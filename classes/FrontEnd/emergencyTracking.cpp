
#include "../../include/trackingFrontEnd.h"
#include "../../include/StereoDepth.h"
#include "../../include/SensorFusion.h"
#include "../../utils/SIDProf.h"

void IDNav::TrackingFrontEnd::predictionFallbackTracking(){
    // The sensor-predicted pose is already stored in trackedFrame->pose by
    // predictTrackedPose() and was validated against the kinematic bounds.
    SIDProf::Scoped _sp("trk_predfallback");
    ++numPredictionFallbacks;
    std::cout << LIGTH_RED_COUT << "    [TrackingFrontend] prediction fallback (#"
              << numPredictionFallbacks << "): tracked frame id = " << trackedFrame->frameId
              << RESET_COUT << std::endl;

    // Record this frame with the predicted pose (continuous trajectory, velocity
    // snapshot for the next prediction, previous-frame buffer).
    trackingSucceed();

    // Re-anchor the local map on this frame so the next frame tracks against a
    // fresh keyframe; respect the hard minimum interval otherwise.
    const int frameGap = refKeyframe
            ? int(trackedFrame->frameId - refKeyframe->frameId) : (1 << 30);
    if(frameGap >= 3){
        if(!addKeyframe(trackedFrame)){
            std::cout << LIGTH_RED_COUT << "    [TrackingFrontend] prediction fallback: "
                         "keyframe extraction failed" << RESET_COUT << std::endl;
        }
    }

    triggerLoops();
    selectReferenceKeyframe();
    getTrackingMap();
    getKeyframesForTracking();
    finishTracking();
}

void IDNav::TrackingFrontEnd::emergencyTracking(){
    static int numEmergencyKeyframe{0};
    static int numEmergencyTracking{0};

    if (previousFrame != nullptr){ // Create a new keyframe from a previous tracked frame and track the current frame again
        ++numEmergencyKeyframe;
        ++numKeyframesCreatedBecauseTrackingLost;
#ifdef ACTIVE_FEATURES
        Mat grayImgCV32;
        previousFrame->grayImgG[0].convertTo(grayImgCV32,CV_32F,1.0/255.0,0);
        pointSelector->akazeEvolution->Create_Nonlinear_Scale_Space(grayImgCV32);
#endif
        motionEstimator->reset(speed,speedCovInv);
        pointSelector->trackFeatures(previousFrame, keyframesLocalWindow, refKeyframe_hc, speed);
        // Sparse stereo queries for this keyframe must use the previous frame's
        // image pair, not the current frame's pair held by StereoDepth.
        StereoDepth& stereo = StereoDepth::instance();
        const bool usedPrevPair = stereo.usePreviousPair();
        addKeyframe(previousFrame);
        if(usedPrevPair) stereo.useCurrentPair();
        getTrackingMap();
        getKeyframesForTracking();

        cout <<LIGTH_RED_COUT << "    [TrackingFrontend]: Create emergency keyframe! (#"<< numEmergencyKeyframe<<
            "): previous frame id = " << refKeyframe->frameId  << " , new keyframe id = " << refKeyframe->keyId  << RESET_COUT << endl;

#ifdef ACTIVE_FEATURES
        trackedFrame->grayImgG[0].convertTo(grayImgCV32,CV_32F,1.0/255.0,0);
        pointSelector->akazeEvolution->Create_Nonlinear_Scale_Space(grayImgCV32);
#endif
    }else{

        cout <<LIGTH_RED_COUT << "    [TrackingFrontend]: No frame available to create emergency keyframe!! " <<RESET_COUT << endl;
        if(tracker->emergencySettings){

            // Never abort: rebuild the local map from the current tracked frame so
            // that the next frame can track against it and the trajectory still
            // records a keyframe for this frame.
            cout <<LIGTH_RED_COUT << "    [TrackingFrontend]: Tracking lost, recovering with keyframe from tracked frame" <<RESET_COUT << endl;
            ++numKeyframesCreatedBecauseTrackingLost;
            StereoDepth::instance().useCurrentPair();
            if(addKeyframe(trackedFrame)){
                recordTrackedPose(trackedFrame);
            }
            getTrackingMap();
            getKeyframesForTracking();
            finishTracking();
            return;
        }
        tracker->setEmergencySettings();
    }

    ++numEmergencyTracking;
    cout <<LIGTH_RED_COUT << "    [TrackingFrontend]: Emergency Tracking! (#" <<numEmergencyTracking <<
    "): tracked frame id = " << trackedFrame->frameId << " , reference keyframe id = " << refKeyframe->keyId <<RESET_COUT << endl;

    trackFrame();
}