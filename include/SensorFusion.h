// C2 sensor fusion (IMU + Wheel path length + Star absolute heading) data loader
// for SID-SLAM on SyLunar. Mirrors Rover-SLAM/ORB-SLAM3 C2 observation model:
//   wheel_series.csv : t, v_wheel  (24 Hz, wheel clock, already lag-aligned)
//   star_series.csv  : t, psi_abs  (50 Hz, IMU clock, already lag-aligned, unwrapped)
//   IMU_<seq>.csv    : t, ax, ay, az, gx, gy, gz[, compass] (50 Hz, raw clock; shifted by lag)
// Disabled by default; load() must be called explicitly.

#ifndef IDNAV_SENSORFUSION_H
#define IDNAV_SENSORFUSION_H

#include <string>
#include <vector>
#include <mutex>
#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>

namespace IDNav {

class SensorFusion {
public:
    static SensorFusion& instance();

    // mode: 1 = C1 (IMU only), 2 = C2 (IMU + wheel + star)
    // lagImu: seconds added to raw IMU timestamps (t_shifted = t_raw + lagImu)
    bool load(const std::string& datasetDir, const std::string& seq, int mode, double lagImu);

    bool imuEnabled() const { return mbImu; }
    bool wheelEnabled() const { return mbWheel; }
    bool starEnabled() const { return mbStar; }
    // C1 (IMU-only) mode. All C1-specific behaviour must be gated by this; mode 2
    // (delivered C2) and mode<=0 keep the original code paths.
    bool c1Mode() const { return mMode == 1; }
    int sensorMode() const { return mMode; }

    // Extrinsics T_b_c1 (camera OpenCV -> body FLU): p_b = Rbc * p_c + tbc
    Eigen::Matrix3d Rbc{Eigen::Matrix3d::Identity()};
    Eigen::Matrix3d Rcb{Eigen::Matrix3d::Identity()};
    Eigen::Vector3d tbc{Eigen::Vector3d::Zero()};
    Eigen::Vector3d tcb{Eigen::Vector3d::Zero()};
    Eigen::Matrix3d Rwg{Eigen::Matrix3d::Identity()}; // camera world -> gravity-aligned world (z up)

    // Robust gyro preintegration between t0 < t1 (body frame).
    bool imuRotationDelta(double t0, double t1, Eigen::Matrix3d& dR) const;
    // Trapezoid integral of v_wheel on the native 24 Hz grid over [t0,t1].
    bool pathLength(double t0, double t1, double& length) const;
    // Linear interpolation of star heading inside valid span.
    bool lookupPsi(double t, double& psi) const;

    // psi = atan2(M(1,2), M(0,2)) with M = Rwg * Rwc (camera optical axis heading).
    double yawFromRwc(const Eigen::Matrix3d& Rwc) const;

    double deltaYaw() const { return mDeltaYaw; }
    bool deltaInitialized() const { return mbDeltaInit; }
    void initDelta(double d) { mDeltaYaw = d; mbDeltaInit = true; }
    void resetDelta() { mDeltaYaw = 0.0; mbDeltaInit = false; }

    // Weights (same defaults as Rover-SLAM/ORB-SLAM3 C2).
    double imuRotInfo{200.0};
    double imuHuberDelta{0.15};   // rad
    double wheelInfo{100.0};
    double wheelHuberDelta{0.5};  // m
    double starInfo{800.0};
    double starHuberDelta{0.25};  // rad

    size_t imuSamples() const { return mTi.size(); }
    size_t wheelSamples() const { return mTw.size(); }
    size_t starSamples() const { return mTs.size(); }
    double imuStart() const { return mTi.empty() ? 0.0 : mTi.front(); }
    double imuEnd() const { return mTi.empty() ? 0.0 : mTi.back(); }
    double wheelStart() const { return mTw.empty() ? 0.0 : mTw.front(); }
    double wheelEnd() const { return mTw.empty() ? 0.0 : mTw.back(); }
    double starStart() const { return mTs.empty() ? 0.0 : mTs.front(); }
    double starEnd() const { return mTs.empty() ? 0.0 : mTs.back(); }

private:
    SensorFusion() = default;
    SensorFusion(const SensorFusion&) = delete;
    SensorFusion& operator=(const SensorFusion&) = delete;

    size_t loadSeries(const std::string& path, bool wantWheel, bool wantStar);
    bool loadImu(const std::string& path, double shift);
    void buildCumV();
    double cumulativePath(double t) const;
    static bool interp(const std::vector<double>& T, const std::vector<double>& V,
                       double t, double& out);

    bool mbImu{false};
    bool mbWheel{false};
    bool mbStar{false};
    int mMode{0};
    double mDeltaYaw{0.0};
    bool mbDeltaInit{false};

    // IMU (native 50 Hz grid, cleaned, body frame)
    std::vector<double> mTi;
    std::vector<Eigen::Vector3d> mGi;
    std::vector<Eigen::Vector3d> mAi;

    // Wheel speed (24 Hz native grid)
    std::vector<double> mTw, mVw, mCumW;
    // Star heading (50 Hz native grid)
    std::vector<double> mTs, mPsis;
};

} // namespace IDNav

#endif // IDNAV_SENSORFUSION_H
