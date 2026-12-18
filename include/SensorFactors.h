// Ceres cost functors for SID-SLAM C2 (IMU rotation / wheel path length / star yaw).
// Pose parameter blocks are SID-SLAM's default 6-vector left-SE(3) perturbations
// deltaPose = [v(0:3), w(3:5)] applied to the keyframe's base camera pose:
//   Rcw' = exp(w^) * Rcw0,  tcw' = exp(w^) * tcw0 + V(w) * v
// (identical to OptimizerCeres::evaluationCallback / updateVariables).
// Residuals are whitened by sqrt(info) and wrapped in Ceres HuberLoss with the
// same delta as the g2o C2 factors (g2o Huber threshold is on sqrt(chi2)).

#ifndef IDNAV_SENSORFACTORS_H
#define IDNAV_SENSORFACTORS_H

#include <cmath>
#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>

namespace IDNav {

inline void se3ExpDelta(const Eigen::Vector3d& v, const Eigen::Vector3d& w,
                        Eigen::Matrix3d& R, Eigen::Vector3d& t) {
    const double th = w.norm();
    Eigen::Matrix3d W;
    W << 0.0, -w(2), w(1),
         w(2), 0.0, -w(0),
         -w(1), w(0), 0.0;
    const Eigen::Matrix3d W2 = W * W;
    Eigen::Matrix3d V;
    if (th < 1e-8) {
        R = Eigen::Matrix3d::Identity() + W + 0.5 * W2;
        V = Eigen::Matrix3d::Identity() + 0.5 * W + (1.0 / 6.0) * W2;
    } else {
        const double s = std::sin(th);
        const double c = std::cos(th);
        const double th2 = th * th;
        R = Eigen::Matrix3d::Identity() + (s / th) * W + ((1.0 - c) / th2) * W2;
        V = Eigen::Matrix3d::Identity() + ((1.0 - c) / th2) * W +
            ((th - s) / (th2 * th)) * W2;
    }
    t = V * v;
}

struct PoseUpdate {
    Eigen::Matrix3d Rcw;
    Eigen::Vector3d tcw;
    Eigen::Matrix3d Rwc;
    Eigen::Vector3d twc;
};

inline PoseUpdate applyDeltaPose(const Eigen::Matrix3d& Rcw0, const Eigen::Vector3d& tcw0,
                                 const double* delta) {
    Eigen::Vector3d v(delta[0], delta[1], delta[2]);
    Eigen::Vector3d w(delta[3], delta[4], delta[5]);
    Eigen::Matrix3d dR;
    Eigen::Vector3d dt;
    se3ExpDelta(v, w, dR, dt);
    PoseUpdate p;
    p.Rcw = dR * Rcw0;
    p.tcw = dR * tcw0 + dt;
    p.Rwc = p.Rcw.transpose();
    p.twc = -p.Rwc * p.tcw;
    return p;
}

inline Eigen::Vector3d logSO3(const Eigen::Matrix3d& R) {
    Eigen::AngleAxisd aa(R);
    return aa.angle() * aa.axis();
}

inline double wrapAngleLocal(double a) {
    const double pi = 3.14159265358979323846;
    while (a > pi) a -= 2.0 * pi;
    while (a < -pi) a += 2.0 * pi;
    return a;
}

// r = sqrt(imuRotInfo) * log( dR_ij^T * Rwb_i^T * Rwb_j ),  Rwb = Rwc * Rcb
struct ImuRotCost {
    Eigen::Matrix3d Rcw_i;
    Eigen::Vector3d tcw_i;
    Eigen::Matrix3d Rcw_j;
    Eigen::Vector3d tcw_j;
    Eigen::Matrix3d Rcb;
    Eigen::Matrix3d dR;
    double sqrtInfo;
    bool operator()(const double* di, const double* dj, double* r) const {
        const PoseUpdate pi = applyDeltaPose(Rcw_i, tcw_i, di);
        const PoseUpdate pj = applyDeltaPose(Rcw_j, tcw_j, dj);
        const Eigen::Matrix3d Rwbi = pi.Rwc * Rcb;
        const Eigen::Matrix3d Rwbj = pj.Rwc * Rcb;
        const Eigen::Matrix3d E = dR.transpose() * Rwbi.transpose() * Rwbj;
        const Eigen::Vector3d e = logSO3(E);
        r[0] = sqrtInfo * e[0];
        r[1] = sqrtInfo * e[1];
        r[2] = sqrtInfo * e[2];
        return true;
    }
};

// r = sqrt(wheelInfo) * ( ||p_wb_j - p_wb_i|| - length ),  p_wb = t_wc + R_wc * t_cb
struct WheelPathCost {
    Eigen::Matrix3d Rcw_i;
    Eigen::Vector3d tcw_i;
    Eigen::Matrix3d Rcw_j;
    Eigen::Vector3d tcw_j;
    Eigen::Vector3d tcb;
    double length;
    double sqrtInfo;
    bool operator()(const double* di, const double* dj, double* r) const {
        const PoseUpdate pi = applyDeltaPose(Rcw_i, tcw_i, di);
        const PoseUpdate pj = applyDeltaPose(Rcw_j, tcw_j, dj);
        const Eigen::Vector3d pi_wb = pi.twc + pi.Rwc * tcb;
        const Eigen::Vector3d pj_wb = pj.twc + pj.Rwc * tcb;
        const double d = (pj_wb - pi_wb).norm();
        r[0] = sqrtInfo * (d - length);
        return true;
    }
};

// r = sqrt(starInfo) * wrap( psi(R_wg * Rwc) - delta - psi_abs )
struct StarYawCost {
    Eigen::Matrix3d Rcw0;
    Eigen::Vector3d tcw0;
    Eigen::Matrix3d Rwg;
    double delta;
    double psiAbs;
    double sqrtInfo;
    bool operator()(const double* d, double* r) const {
        const PoseUpdate p = applyDeltaPose(Rcw0, tcw0, d);
        const Eigen::Matrix3d M = Rwg * p.Rwc;
        const double psi = std::atan2(M(1, 2), M(0, 2));
        const double e = wrapAngleLocal(psi - delta - psiAbs);
        r[0] = sqrtInfo * e;
        return true;
    }
};


// --- Front-end tracker variants: one parameter block = current pose delta relative
// to its base pose0 (same left-SE(3) perturbation convention as the tracker Ceres).

// r = sqrt(imuRotInfo) * log( dR^T * Rwb_ref^T * Rwb_cur ),  Rwb = Rwc * Rcb
struct ImuRotCostFixedRef {
    Eigen::Matrix3d Rcw0;
    Eigen::Vector3d tcw0;
    Eigen::Matrix3d Rwb_ref;
    Eigen::Matrix3d Rcb;
    Eigen::Matrix3d dR;
    double sqrtInfo;
    bool operator()(const double* d, double* r) const {
        const PoseUpdate p = applyDeltaPose(Rcw0, tcw0, d);
        const Eigen::Matrix3d Rwb = p.Rwc * Rcb;
        const Eigen::Matrix3d E = dR.transpose() * Rwb_ref.transpose() * Rwb;
        const Eigen::Vector3d e = logSO3(E);
        r[0] = sqrtInfo * e[0];
        r[1] = sqrtInfo * e[1];
        r[2] = sqrtInfo * e[2];
        return true;
    }
};

// r = sqrt(wheelInfo) * ( ||p_wb_cur - p_wb_ref|| - length ), p_wb = t_wc + R_wc*t_cb
struct WheelPathCostFixedRef {
    Eigen::Matrix3d Rcw0;
    Eigen::Vector3d tcw0;
    Eigen::Vector3d pwb_ref;
    Eigen::Vector3d tcb;
    double length;
    double sqrtInfo;
    bool operator()(const double* d, double* r) const {
        const PoseUpdate p = applyDeltaPose(Rcw0, tcw0, d);
        const Eigen::Vector3d pwb = p.twc + p.Rwc * tcb;
        r[0] = sqrtInfo * ((pwb - pwb_ref).norm() - length);
        return true;
    }
};

// C1 stereo depth/scale anchor: the keyframe 3D point transformed into the
// current camera must have the depth independently measured by the current
// stereo pair. r = sqrt(depthInfo) * log(z_pred / z_meas). Unitless (relative),
// matching the ~constant relative error of sparse stereo depth.
struct DepthCostFixedRef {
    Eigen::Matrix3d Rcw0;
    Eigen::Vector3d tcw0;
    Eigen::Vector3d Pw;
    double zMeas{0.0};
    double sqrtInfo{0.0};
    bool operator()(const double* d, double* r) const {
        const PoseUpdate p = applyDeltaPose(Rcw0, tcw0, d);
        const double zc = (p.Rcw * Pw + p.tcw).z();
        if (zc < 0.1 || zMeas < 0.1) {
            r[0] = sqrtInfo * 3.0;
            return true;
        }
        r[0] = sqrtInfo * std::log(zc / zMeas);
        return true;
    }
};

// C1 rover nonholonomic residual: the body displacement since the previous frame
// must lie along the vehicle forward axis u (world, from the mid-rotation).
// r = sqrt(info) * (d - u (u^T d)).
struct NonholoCostFixedRef {
    Eigen::Matrix3d Rcw0;
    Eigen::Vector3d tcw0;
    Eigen::Vector3d tcb;
    Eigen::Vector3d pwbPrev;
    Eigen::Vector3d u;
    double sqrtInfo{0.0};
    bool operator()(const double* d, double* r) const {
        const PoseUpdate p = applyDeltaPose(Rcw0, tcw0, d);
        const Eigen::Vector3d pwb = p.twc + p.Rwc * tcb;
        const Eigen::Vector3d dd = pwb - pwbPrev;
        const Eigen::Vector3d perp = dd - u * u.dot(dd);
        r[0] = sqrtInfo * perp.x();
        r[1] = sqrtInfo * perp.y();
        r[2] = sqrtInfo * perp.z();
        return true;
    }
};

} // namespace IDNav

#endif // IDNAV_SENSORFACTORS_H
