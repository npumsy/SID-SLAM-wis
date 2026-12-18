
#ifndef IDNAV_CERESTRACKER_H
#define IDNAV_CERESTRACKER_H

#include "../Frame.h"
#include "../SensorFactors.h"

namespace IDNav{
    // Sensor prior for per-frame pose refinement (front-end joint tracking, C1/C2).
    struct TrackerSensorPrior {
        bool hasImu{false};
        Eigen::Matrix3d Rwb_ref{Eigen::Matrix3d::Identity()};
        Eigen::Matrix3d Rcb{Eigen::Matrix3d::Identity()};
        Eigen::Matrix3d dR{Eigen::Matrix3d::Identity()};
        bool hasWheel{false};
        Eigen::Vector3d pwb_ref{Eigen::Vector3d::Zero()};
        Eigen::Vector3d tcb{Eigen::Vector3d::Zero()};
        double wheelLength{0.0};
        bool hasStar{false};
        Eigen::Matrix3d Rwg{Eigen::Matrix3d::Identity()};
        double starDelta{0.0};
        double psiAbs{0.0};
        double imuInfo{200.0}, imuHuber{0.15};
        double wheelInfo{100.0}, wheelHuber{0.5};
        double starInfo{800.0}, starHuber{0.25};
        // C1 translation anchor: stereo depth of the matched keypoints in the
        // current frame. The keyframe point's predicted depth must match the
        // independently measured stereo depth of the same physical point, which
        // observes the along-track motion the direct photometric term cannot.
        struct DepthObs {
            Eigen::Vector3d Pw;
            double zMeas{0.0};
        };
        bool hasDepth{false};
        std::vector<DepthObs> depthObs;
        double depthInfo{1000.0}, depthHuber{0.1};
        // C1 rover nonholonomic residual relative to the previous accepted frame:
        // the inter-frame displacement may only lie along the (mid-rotation)
        // vehicle forward axis. Removes the lateral/vertical translation DoF that
        // otherwise absorbs any along-track error.
        bool hasNonholo{false};
        Eigen::Vector3d pwb_prev{Eigen::Vector3d::Zero()};
        Eigen::Vector3d uAllowed{Eigen::Vector3d::UnitX()};
        double nonholoInfo{400.0}, nonholoHuber{0.1};
    };

    class CeresTracker {

    public:
        void estimatePoseCoarse(vecPt& hgpForTracking_, vecFt& featuresForTracking_, typeFrame& trackedFrame_, dataType poseGuess_ [6]) const;
        void estimatePose(vecPt& hgpForTracking_, vecFt& featuresForTracking_, typeFrame& trackedFrame_, dataType updatePose_ [6],
                          const TrackerSensorPrior* sensorPrior_ = nullptr) const;
        void estimatePhotoParameters(vecPt& hgpForTracking_, typeFrame& trackedFrame_, dataType& photoScalar_,dataType& photoBias_) const ;

    public:

        // Optimization performance
        ceres::Solver::Options solverRefinedPoseOptions{};
        ceres::Solver::Options solverCoarsePoseOptions{};
        ceres::Solver::Options solverPhotoParametersOptions{};

        // Outlier rejection
        dataType tstudent2Th_patch{tstudent2(PATCH_SIZE,95.0)};
        dataType tstudentTh_patch{sqrt(tstudent2Th_patch)};
        dataType tstudent2Th_reproj{tstudent2(2,95.0)};
        dataType tstudentTh_reproj{sqrt(tstudent2Th_reproj)};
        dataType tstudent2Th_patch_photoParameters{tstudent2(PATCH_SIZE,70.0)};
        dataType tstudentTh_patch_photoParameters{sqrt(tstudent2Th_patch_photoParameters)};

        void set_tstudent2(const dataType& p_, const int& numDofPhoto_, const int& numDofReproj_){
            tstudent2Th_patch = tstudent2(numDofPhoto_,p_);
            tstudentTh_patch = sqrt(tstudent2Th_patch);
            tstudent2Th_reproj = tstudent2(numDofReproj_,p_);
            tstudentTh_reproj  = sqrt(tstudent2Th_reproj);
        }

    public:
        CeresTracker(){

            const int numThreads{1};
            solverRefinedPoseOptions.linear_solver_type = ceres::DENSE_QR;
            solverRefinedPoseOptions.minimizer_type = ceres::TRUST_REGION;
            solverRefinedPoseOptions.minimizer_progress_to_stdout = false;
            solverRefinedPoseOptions.ceres::Solver::Options::update_state_every_iteration = true;
            solverRefinedPoseOptions.use_inner_iterations = false;
            solverRefinedPoseOptions.num_threads = numThreads;
            solverRefinedPoseOptions.use_nonmonotonic_steps = true;

            solverCoarsePoseOptions.linear_solver_type = ceres::DENSE_QR;
            solverCoarsePoseOptions.minimizer_type = ceres::TRUST_REGION;
            solverCoarsePoseOptions.minimizer_progress_to_stdout = false;
            solverCoarsePoseOptions.ceres::Solver::Options::update_state_every_iteration = true;
            solverCoarsePoseOptions.use_inner_iterations = false;
            solverCoarsePoseOptions.num_threads = numThreads;
            solverCoarsePoseOptions.use_nonmonotonic_steps = true;

            solverPhotoParametersOptions.linear_solver_type = ceres::DENSE_QR;
            solverPhotoParametersOptions.minimizer_type = ceres::TRUST_REGION;
            solverPhotoParametersOptions.minimizer_progress_to_stdout = false;
            solverPhotoParametersOptions.ceres::Solver::Options::update_state_every_iteration = true;
            solverPhotoParametersOptions.use_inner_iterations = false;
            solverPhotoParametersOptions.num_threads = numThreads;
            solverPhotoParametersOptions.use_nonmonotonic_steps = true;

        }

        ////////////////////////////////////////////////////////////////////////////////////////////////////////////////
        // Evaluation callbacks
        ////////////////////////////////////////////////////////////////////////////////////////////////////////////////

        class evaluationCallbackPose : public ceres::EvaluationCallback {
        public:
            explicit evaluationCallbackPose(typeFrame& trackedFrame, Pose* pose0,
                                            dataType* incPose):
                trackedFrame(trackedFrame), pose0(pose0),
                incPose(incPose){}
            virtual ~evaluationCallbackPose() {}
            virtual void PrepareForEvaluation(bool evaluate_jacobians,bool new_evaluation_point){
                if(new_evaluation_point)
                    updatePose(trackedFrame, incPose ,*pose0);
            };
            typeFrame trackedFrame;
            Pose* pose0;
            dataType* incPose;
        };

        class evaluationCallbackPhotoParameters : public ceres::EvaluationCallback {
        public:
            explicit evaluationCallbackPhotoParameters(typeFrame& trackedFrame, dataType* incPhotoScalar,  dataType* incPhotoBias ):
                    trackedFrame(trackedFrame), incPhotoScalar(incPhotoScalar), incPhotoBias(incPhotoBias){}
            virtual ~evaluationCallbackPhotoParameters() {}
            virtual void PrepareForEvaluation(bool evaluate_jacobians,bool new_evaluation_point){
                if(new_evaluation_point)
                    trackedFrame->set_photo_parameters(*incPhotoScalar, *incPhotoBias);
            };
            typeFrame trackedFrame;
            dataType* incPhotoScalar{};
            dataType* incPhotoBias{};
        };


        static void updatePose(const typeFrame& trackedFrame_, dataType* incPose, const Pose& pose0_){
            vec3 v_{incPose[0], incPose[1], incPose[2]},w_{incPose[3], incPose[4], incPose[5]};
            trackedFrame_->pose.copyPoseFrom(pose0_);
            vec3 delta_t{};
            mat3 delta_R{};
            exp_lie(delta_t, delta_R,v_,w_);
            trackedFrame_->pose.update_T_cw_left(delta_t,delta_R);
        }

        ////////////////////////////////////////////////////////////////////////////////////////////////////////////////
        // Jaobians and Residuals
        ////////////////////////////////////////////////////////////////////////////////////////////////////////////////

        // Inlined patch projection + bilinear sampling (bit-identical arithmetic to
        // Pose::XYZ_2_xynlambda + cam->xyn_2_uv + Frame::extract_I_and_G_pixel_BilinInt,
        // but without per-patch virtual calls / Mat::at overhead).
        static inline void projectPatchesFast(const typeFrame& tf, const typePt& pt,
                                              const dataType fx, const dataType fy,
                                              const dataType cx, const dataType cy) {
            const mat3 &Rcw = tf->pose.Rcw;
            const vec3 &tcw = tf->pose.tcw;
            for (int iPatch = 0; iPatch < (int)pt->ptSize; ++iPatch) {
                const dataType X = pt->X[iPatch], Y = pt->Y[iPatch], Z = pt->Z[iPatch];
                const dataType xc = X*Rcw(0,0) + Y*Rcw(0,1) + Z*Rcw(0,2) + tcw(0);
                const dataType yc = X*Rcw(1,0) + Y*Rcw(1,1) + Z*Rcw(1,2) + tcw(1);
                pt->lambda[iPatch] = 1.0/(X*Rcw(2,0) + Y*Rcw(2,1) + Z*Rcw(2,2) + tcw(2));
                pt->xn[iPatch] = xc*pt->lambda[iPatch];
                pt->yn[iPatch] = yc*pt->lambda[iPatch];
                pt->u[iPatch] = fx*pt->xn[iPatch] + cx;
                pt->v[iPatch] = fy*pt->yn[iPatch] + cy;
            }
        }
        static inline void extractPatchFast(const cv::Mat& img, const typePt& pt, const int iPatch) {
            dataType &I = pt->I[iPatch];
            dataType &Gu = pt->Gu[iPatch];
            dataType &Gv = pt->Gv[iPatch];
            const dataType u = pt->u[iPatch];
            const dataType v = pt->v[iPatch];
            const int up = int(u), vp = int(v);
            if (up >= 0 && vp >= 0 && up < img.cols - 1 && vp < img.rows - 1) {
                const uchar* r0 = img.ptr<uchar>(vp);
                const uchar* r1 = img.ptr<uchar>(vp + 1);
                const dataType inc_u = u - up, inc_v = v - vp;
                const dataType I11 = r0[up];
                const dataType I12 = r0[up + 1];
                const dataType I21 = r1[up];
                const dataType I22 = r1[up + 1];
                I = (I11 * (1 - inc_v) + I21 * inc_v) * (1 - inc_u) + (I12 * (1 - inc_v) + I22 * inc_v) * inc_u;
                Gu = (I22 - I21) * inc_v + (I12 - I11) * (1 - inc_v);
                Gv = (I22 - I12) * inc_u + (I21 - I11) * (1 - inc_u);
            } else {
                Gu = 0.0; Gv = 0.0;
            }
        }

        static void photoResidual(dataType* residuals_, const typeFrame& trackedFrame_,
                                         const typePt& pt_, const int& iPatch_){
            residuals_[iPatch_] = (
                    ((pt_->I[iPatch_] - trackedFrame_->phBias)*(trackedFrame_->phScalarExp)) -
                    ((pt_->I_ref[iPatch_][trackedFrame_->cam->getPyrLevel()] - *(pt_->refPhBias))*(*(pt_->refPhScalarExp)))
                                  )/pt_->photoStd;
        }

        static void photoJacobians(dataType **jacobians,
                                   mat16 dI_dx, dataType& photoConstant,
                                   const typeFrame& trackedFrame_,
                                   const typePt& pt_, const int& iPatch_){

            dI_dx *= photoConstant;
            for(int iDof{0}; iDof < 6; ++iDof){
                jacobians[0][iDof + 6 * iPatch_] = dI_dx(iDof);
            }
        }


        static void photoJacobians( dataType **jacobians, dataType& photoConstant,
                                    const typeFrame& trackedFrame_,
                                    const typePt& pt_, const int& iPatch_){

            jacobians[0][0 + 1 * iPatch_] = ((pt_->I[iPatch_] - trackedFrame_->phBias)/pt_->photoStd) * dexposureFunction_dx(trackedFrame_->phScalar);
            jacobians[1][0 + 1 * iPatch_] = -photoConstant;

        }

        static void poseJacobianGeometric(dataType **jacobians,
                                          const typeFrame& trackedFrame_, const typeFt& ft_){

            vec3 du_dxyzc{}, dv_dxyzc{};
            trackedFrame_->cam->duv_dxyzc(du_dxyzc, dv_dxyzc, ft_);
            mat26 duv_dx{};
            ft_->duv_dx(duv_dx,du_dxyzc,dv_dxyzc,0);
            mat26 duv_dx_inf = ft_->geoInf * duv_dx;

            for(int iDof{0}; iDof < 6; ++iDof){
                jacobians[0][iDof + 6 * 0] = duv_dx_inf(0,iDof);
                jacobians[0][iDof + 6 * 1] = duv_dx_inf(1,iDof);
            }
        }

        ////////////////////////////////////////////////////////////////////////////////////////////////////////////////
        // Photometric Reprojection error functions
        ////////////////////////////////////////////////////////////////////////////////////////////////////////////////
        class PhotometricReprojectionError : public ceres::SizedCostFunction<PATCH_SIZE,6> {
        public:

            PhotometricReprojectionError(typePt& pt, typeFrame& trackedFrame): pt(pt), trackedFrame(trackedFrame) {}

            virtual ~PhotometricReprojectionError() {}

            virtual bool Evaluate(dataType const *const *pose,
                                  dataType *residuals,
                                  dataType **jacobians) const {

                // Project point into the frame
                const int iPyr = trackedFrame->cam->getPyrLevel();
                const cv::Mat& img = trackedFrame->grayImgG[iPyr];
                const dataType fx = trackedFrame->cam->getFocalLengthX();
                const dataType fy = trackedFrame->cam->getFocalLengthY();
                const dataType cx = trackedFrame->cam->getCentrePointX();
                const dataType cy = trackedFrame->cam->getCentrePointY();
                projectPatchesFast(trackedFrame, pt, fx, fy, cx, cy);
                for(int iPatch{}; iPatch < (int)pt->ptSize; ++iPatch) {
                    extractPatchFast(img, pt, iPatch);
                    photoResidual(residuals, trackedFrame, pt, iPatch);
                }

                // Compute analytic jacobians
                if(jacobians){
                    vec3 du_dxyzc{}, dv_dxyzc{};
                    trackedFrame->cam->duv_dxyzc(du_dxyzc, dv_dxyzc, pt, 0);

                    mat26 duv_dx{};
                    pt->duv_dx(duv_dx,du_dxyzc,dv_dxyzc,0);

                    mat12 dI_duv{};
                    mat16 dI_dx{};
                    dataType photoConstant = trackedFrame->phScalarExp/pt->photoStd;
                    for(int iPatch{}; iPatch < pt->ptSize; ++iPatch){
                        dI_duv << pt->Gu[iPatch], pt->Gv[iPatch];
                        dI_dx = dI_duv * duv_dx;
                        photoJacobians(jacobians, dI_dx, photoConstant, trackedFrame, pt, iPatch);
                    }
                }

                return true;
            }

            typePt pt;
            typeFrame trackedFrame;
        };

        class PhotometricReprojectionErrorCoarse : public ceres::SizedCostFunction<PATCH_SIZE, 6> {
        public:

            PhotometricReprojectionErrorCoarse(typePt& pt, typeFrame& trackedFrame): pt(pt), trackedFrame(trackedFrame) {}

            virtual ~PhotometricReprojectionErrorCoarse() {}

            virtual bool Evaluate(dataType const *const *pose,
                                  dataType *residuals,
                                  dataType **jacobians) const {

                // Project point into the frame
                const int iPyr = trackedFrame->cam->getPyrLevel();
                const cv::Mat& img = trackedFrame->grayImgG[iPyr];
                const dataType fx = trackedFrame->cam->getFocalLengthX();
                const dataType fy = trackedFrame->cam->getFocalLengthY();
                const dataType cx = trackedFrame->cam->getCentrePointX();
                const dataType cy = trackedFrame->cam->getCentrePointY();
                projectPatchesFast(trackedFrame, pt, fx, fy, cx, cy);
                for(int iPatch{}; iPatch < (int)pt->ptSize; ++iPatch) {
                    extractPatchFast(img, pt, iPatch);
                    photoResidual(residuals, trackedFrame, pt, iPatch);
                }

                // Compute analytic jacobians
                if(jacobians){
                    vec3 du_dxyzc{}, dv_dxyzc{};
                    trackedFrame->cam->duv_dxyzc(du_dxyzc, dv_dxyzc, pt, 0);

                    mat26 duv_dx{};
                    pt->duv_dx(duv_dx,du_dxyzc,dv_dxyzc,0);

                    mat12 dI_duv{};
                    mat16 dI_dx{};

                    dataType photoConstant = trackedFrame->phScalarExp/pt->photoStd;
                    for(int iPatch{}; iPatch < pt->ptSize; ++iPatch){
                        dI_duv << pt->Gu[iPatch], pt->Gv[iPatch];
                        dI_dx = dI_duv * duv_dx;
                        photoJacobians(jacobians, dI_dx, photoConstant, trackedFrame, pt, iPatch);
                    }
                }
                return true;
            }

            typePt pt;
            typeFrame trackedFrame;
        };

        class PhotometricParametersReprojectionError : public ceres::SizedCostFunction<PATCH_SIZE,1,1> {
        public:

            PhotometricParametersReprojectionError(typePt& pt, typeFrame& trackedFrame): pt(pt), trackedFrame(trackedFrame) {}

            virtual ~PhotometricParametersReprojectionError() {}

            virtual bool Evaluate(dataType const *const *pose,
                                  dataType *residuals,
                                  dataType **jacobians) const {

                for(int iPatch{}; iPatch < pt->ptSize; ++iPatch)
                    photoResidual(residuals, trackedFrame, pt, iPatch);

                // Compute photometric residuals and analytic jacobians
                if(jacobians){
                    dataType photoConstant = trackedFrame->phScalarExp/pt->photoStd;
                    for(int iPatch{}; iPatch < pt->ptSize; ++iPatch)
                        photoJacobians(jacobians, photoConstant, trackedFrame, pt, iPatch);
                }
                return true;
            }

            typePt pt;
            typeFrame trackedFrame;
        };

        ////////////////////////////////////////////////////////////////////////////////////////////////////////////////
        // Geometric Reprojection error functions
        ////////////////////////////////////////////////////////////////////////////////////////////////////////////////

        class GeometricReprojectionError : public ceres::SizedCostFunction<2,6> {

        public:

            GeometricReprojectionError(typeFt& ft, typeFrame& trackedFrame): ft(ft), trackedFrame(trackedFrame){}

        virtual ~GeometricReprojectionError() {}

        virtual bool Evaluate(dataType const *const *pose,
                              dataType *residuals,
                              dataType **jacobians) const {

            // Project point into the frame
            trackedFrame->pose.XYZ_2_xynlambda(ft);
            trackedFrame->cam->xyn_2_uv_iPyr(ft,0);

            // Compute photometric residuals and analytic jacobians
            dataType eu = (ft->u[0] - ft->matchedKeypt->pt.x);
            dataType ev = (ft->v[0] - ft->matchedKeypt->pt.y);
            residuals[0] = eu*ft->geoInf(0,0) + ev*ft->geoInf(0,1);
            residuals[1] = eu*ft->geoInf(1,0) + ev*ft->geoInf(1,1);

            if(jacobians){
                poseJacobianGeometric(jacobians, trackedFrame,ft);
            }

            return true;
        }

        typeFt ft;
        typeFrame trackedFrame;
    };
};
}


#endif //IDNAV_CERESTRACKER_H
