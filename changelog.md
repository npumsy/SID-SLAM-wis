# SID-SLAM Changelog

## 2026-12-17 — SyLunar stereo C2 adaptation: sparse stereo depth, IMU/Wheel/Star fusion, deterministic real-time tracking (single commit)

### Overview
SID-SLAM (RGB-D, photometric+feature tracking, Ceres window BA) is adapted to rectified SyLunar stereo with an **optional C2 sensor set (IMU gyro, wheel path length, star absolute heading)**. It now runs headless at 3 fps, seeds every frame from the sensor prior instead of visual constant velocity, and yields a deterministic trajectory from a fixed keyframe schedule and a fixed-budget local BA. SID-SLAM has no native IMU state or stereo-inertial mode, so sensors enter as window factors and a tracking seed, not a VIO initializer.

### Program features
1. **Sparse epipolar stereo depth (no SGBM).** `StereoDepth` queries only extracted HGP/feature points along the rectified epipolar row: 5x5 SAD coarse-to-fine (step 8 -> 2 -> 1), subpixel parabola, uniqueness ratio, 7x7 ZNCC; `z = fx*b/disp` (b=0.2548 m). Writes a sparse `depthImg` (CV_32F) under `thread_local` scope so BA never reads the live stereo pair; `MAX_DEPTH_VALUE` 4 -> 100 m; ~0.43 ms/1000 queries, ~0.7-0.8 ms/frame.

2. **C2 sensor model (same physics/weights as Rover-SLAM C2).** Numeric-diff Ceres factors on the local pose problem: IMU gyro preintegrated rotation (info 200, Huber 0.15 rad), wheel path length (info 100, Huber 0.5 m), star absolute heading (info 800, Huber 0.25 rad). Extrinsics `T_b_c1` (`t_bc=[0.568,0.12,1.15]`, `R_bc=Ry(+22.5 deg)*A`), `R_wg` from mean acceleration, star clock `delta` anchored once; acceleration feeds cleaning/`R_wg` only, never an inertial residual. IMU cleaning is lag shift, accel interpolation, ±15-sample gyro median, and gyro saturation-block repair (`|g|>2.0 rad/s`) that the median cannot handle.

3. **Sensor-driven tracking seed.** `predictTrackedPose()` gives a 6-DoF per-frame prediction: IMU `dR`, wheel path along body x with midpoint body rotation, optional star yaw correction in the gravity-aligned frame; translation falls back to visual constant velocity when no wheel sample covers the interval. First pose is identity (no visual bootstrap); `SID_PRED_VISUAL` restores the visual-only predictor, `SID_NO_PREDICT` disables prediction.

4. **Sparse keyframe policy.** `needNewKeyframe()` fires on FOV overlap <= 1/3 OR wheel/visual distance >= 3 m OR gap >= 10; a 3-frame hard minimum applies to all triggers; information loss is a secondary trigger rate-limited to gap 10; a quality guard inserts a keyframe when tracker inliers < 0.70. Reasons are counted in `[KF-POLICY]`. Observed ~1 keyframe per 6.8 frames.

5. **Tracking-failure handling.** On failure with sensors enabled the frontend accepts the validated sensor-predicted pose and re-anchors with a keyframe (3-frame interval) instead of emergency re-tracking; a low-inlier tracker outcome is an ordinary `false` return, not an exception, and lost tracking no longer terminates.

6. **Deterministic window optimization.** Local BA runs sequentially on the tracking thread by default (no background thread, no shared-state race), fixed 100-iteration cap (`SID_WO_ITERS`), Ceres wall-clock limit disabled, key-sorted residual/parameter order, and a >= 500-projection gate; `SID_ONLINE_WO=1` restores the background thread.

7. **Headless build and run.** ROS/catkin is optional and OFF (`package.xml` kept, `-DUSE_ROS=ON` enables), Pangolin forced OFF with a no-op `Visualizer` stub, no Rerun. `rgbdSylunar` writes `CameraTrajectory.txt`, `KeyFrameTrajectory.txt`, `map_points.ply`; `run_headless.sh` sets an offscreen environment and execs it.

8. **Real-time pipeline.** Async image decode and AKAZE extraction/descriptors moved off the tracking critical path and parallelized (bounded queues, precomputed features injected); keypoint caps (`SID_AKAZE_MAX_KEYPOINTS`, 3000), batch descriptors, scale-space reuse. ~274 ms -> ~42-45 ms/frame.
异步图像解码以及AKAZE特征提取/描述子计算已从跟踪关键路径中移出并实现并行化（采用有界队列、注入预计算特征）；设置关键点上限（`SID_AKAZE_MAX_KEYPOINTS`，值为3000）、批量计算描述子、复用尺度空间。单帧耗时从约274毫秒降至约42–45毫秒。

9. **Robustness.** Lost-tracking recovery without abort, keyframe-point filtering of non-finite/1e96 coordinates, and per-frame sparse-stereo query/hit/timing stats.

### Files changed, grouped by intent
**Sparse stereo depth**
- `classes/StereoDepth.cpp`, `include/StereoDepth.h` — sparse epipolar matcher, per-frame stats; `utils/definesAndIncludes.h` — `MAX_DEPTH_VALUE` 4 -> 100 m.
- `include/PointSelector.h` — stereo depth fallback, keypoint cap, tracking ratio (0.08).

**Sensor fusion & factors**
- `classes/SensorFusion.cpp`, `include/SensorFusion.h` — IMU/wheel/star load, clean, interpolate; extrinsics; `R_wg`; delta.
- `include/SensorFactors.h`, `classes/Optimizer/OptimizerCeres.cpp`, `include/Optimizer/OptimizerCeres.h` — C2 factor functors, local-pose attachment, key-sorted order, fixed-budget solve.

**Tracking / front-end**
- `classes/FrontEnd/trackingFrontEnd.cpp`, `include/trackingFrontEnd.h` — sensor seed hook, KF policy, sequential BA, point filtering.
- `classes/FrontEnd/frontEnd.cpp` — 6-DoF `predictTrackedPose`, covisibility radius 2 -> 5 m, tracking-KF radius.
- `classes/FrontEnd/emergencyTracking.cpp` — `predictionFallbackTracking`; `classes/Tracker/Tracker.cpp` — low-inlier normal return.
- `systemSettings_sylunar.yaml` — SyLunar system settings.

**Example, build & headless run**
- `Examples/RGB-D/Sylunar/rgbdSylunar.cpp` — headless runner, async pipeline, outputs; `camerasSylunar/sylunar.yaml`, `sequenceSettings.yaml` — stereo config.
- `CMakeLists.txt` — `USE_ROS`/`USE_PANGOLIN`/`USE_RERUN` options, `rgbdSylunar` target, PIC; `package.xml` retained.
- `run_headless.sh` — offscreen entry point.
- `utils/definesAndIncludes.h`, `utils/math_functions.h`, `include/Visualizer.h`, `classes/Visualizer.cpp`, `include/SID_SLAM.h`, `classes/SID_SLAM.cpp` — Pangolin no-op guards.
- `utils/SIDProf.h` — per-stage timing (`SID_PROF`).

**Evaluation integration (outside this repo)**
- `supervins_ws/src/devon_stereo_publisher/eval/convert_slam_to_tum.py` — `SID-SLAM_imu_wheel_star` FLU conversion; `run_aterpe_eval.py` — variant style + result base.


### Build & run
```bash
cd SID-SLAM/build
cmake .. -DCMAKE_PREFIX_PATH="/usr/local" \
  -DCeres_DIR=../../supervins_ws/ceres-solver/install/lib/cmake/Ceres \
  -DUSE_PANGOLIN=OFF -DUSE_ROS=OFF
make -j2 rgbdSylunar

./run_headless.sh <dataset_dir> Examples/RGB-D/Sylunar/systemSettings_sylunar.yaml \
  Examples/RGB-D/Sylunar/sequenceSettings.yaml <out_dir> <seq> <mode 1|2> <lag_imu> [max_frames]
```
`<mode>` 1 = IMU only, 2 = IMU+Wheel+Star, 0/negative = pure vision. Outputs land in
`<out_dir>/{CameraTrajectory.txt,KeyFrameTrajectory.txt,map_points.ply}`; the dataset dir needs
`left/FinalImage`, `right/FinalImage`, `IMU_<seq>.csv`, `wheel_series.csv`, `star_series.csv`.

### Known limitations
- The forced-BA path (`SID_WO_MIN_PROJ=0`) is still ~1e-10 nondeterministic; only the default gated path is bitwise repeatable.
- Sparse-KF windows (observed 25-95 projections, under 500) skip BA by default; the sensor prior carries the estimate.
- The old full-sequence run showed global yaw/lateral drift (ATE ~44 m over 2.5k frames).
- Star/attitude constraints are weak in textureless stretches.

### Environment knobs
- `SID_PROF=1` — per-stage timing output.
- `SLAM_MAX_FRAMES=N` — frame limit (CLI arg 8 overrides).
- `SID_TRACK_RATIO` — feature-tracking success ratio (default 0.08).
- `SID_PRED_VISUAL=1` — visual-only pose predictor instead of the sensor seed.
- `SID_NO_PREDICT=1` — disable pose prediction entirely.
- `SID_AKAZE_MAX_KEYPOINTS` — per-frame AKAZE keypoint cap (default 3000).
- `SID_KF_MIN_OVERLAP` — minimum FOV overlap (default 1/3).
- `SID_KF_MIN_DIST` — keyframe distance in metres (default 3).
- `SID_KF_MAX_GAP` — keyframe frame-gap trigger (default 10).
- `SID_KF_INFO_MIN_GAP` — information-loss trigger gap (default 10).
- `SID_KF_HARD_MIN_GAP` — absolute minimum keyframe interval (default 3).
- `SID_KF_QUALITY` — tracker inlier guard (default 0.70).
- `SID_MAX_KF_DT` — optional time-based keyframe trigger (default off).
- `SID_ONLINE_WO=1` — background window-optimization thread (not deterministic).
- `SID_WO_ITERS` — BA iteration cap (default 100).
- `SID_WO_MIN_PROJ` — projections gate before solving (default 500, 0 disables).