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
## 2026-12-17 — C1 (IMU-only) FormalCE_03 divergence fix

### Root cause (evidence)
1. **Startup IMU cleaning bug.** `SensorFusion::loadImu` repaired accel and gyro with one shared bad-mask but only the accel mask was computed; the gyro repair then interpolated across accel-bad samples whose gyro was itself a saturated block (13.5 rad/s at the sequence start). The cleaned gyro showed a fabricated ~1.4 rad/s ramp for ~0.5 s; preintegrated over frame 0-1 this is **0.47 rad** of rotation (GT: 0.0018 rad). The IMU seed carried that kick into the tracker.
2. **Positive-feedback C-V translation, no translation measurement.** The direct photometric tracker is flat along the optical axis on lunar terrain: with `SID_NO_PREDICT=1` it moves only ~0.03 m/frame (GT 0.45); with the C-V seed it accepts whatever translation the predictor supplies. `v = (last - prev)/dt` has unit feedback gain, so any sparse-frame tracker error is integrated. C2 is immune because wheel path length (seed + tracker prior + BA) is an independent translation measurement; C1 had none.
3. **Turn degradation.** During 0.2-0.3 rad/frame turns only 0-5 AKAZE matches survive, so the depth-based forward measurement is weakest exactly where the speed changes.
   Demonstrated with `SID_ORACLE_SPEED=1.4` (fixed-speed seed): the tracker then tracks for 120 frames with ATE 0.56 m / 0 prediction fallbacks, i.e. the visual cost is correct when seeded.

### Fix (C1 only; all new code gated by `!wheelEnabled()` unless noted)
- `classes/SensorFusion.cpp` — repair accel and gyro with independent masks and from their own good neighbours (startup gyro now ~0.003 rad/s).
- `classes/FrontEnd/frontEnd.cpp` — C1 translation predictor:
  - rover nonholonomic model: the visual velocity is the median-EMA forward speed projected on `R_cb*e_x` (no lateral/vertical slip, same assumption as the C2 wheel model);
  - constant-velocity displacement uses the mid-interval rotation (arc), matching the wheel branch;
  - speed feedback is bounded by physical longitudinal accel/decel (`SID_C1_ACCEL` 1.5, `SID_C1_DECEL` 1.5 m/s²), so one sparse-frame jump cannot become the velocity;
  - debug: `SID_PRED_DEBUG` prints PRED/TRK (step, rot, inlier counts, median patch depth, depth residual).
- `classes/Tracker/Tracker.cpp`, `include/Tracker/CeresTracker.h`, `classes/Tracker/CeresTracker.cpp`, `include/SensorFactors.h` — C1 stereo-depth translation anchor:
  - matched AKAZE features' current-frame stereo depth (queried under a `StereoDepth::Guard` around `trackFrame`) is both (a) a robust 1-D forward-step correction of the predicted pose before the photometric solve (`DepthCostFixedRef` + IRLS on `z_pred - z_meas`, clamp ±0.6/0.8 m) and (b) a `log(z_pred/z_meas)` Ceres residual (info 1000, Huber 0.1);
  - a nonholonomic inter-frame residual (`NonholoCostFixedRef`, info 400, Huber 0.1 m) removes the lateral/vertical translation DoF;
  - tune knobs: `SID_C1_DEPTH_INFO`, `SID_C1_DEPTH_HUBER`, `SID_C1_NO_DCORR`, `SID_C1_NO_DEPTH`, `SID_C1_NO_NONHOLO`, `SID_C1_HGP_DEPTH` (default off), `SID_C1_NH_INFO`.
- `include/Tracker/Tracker.h`, `classes/FrontEnd/trackingFrontEnd.cpp` — previous accepted pose handoff and diagnostics.

### Ablation (FormalCE_03, 300-frame prefixes unless noted)
| config | kin. reject | fallback | path len (GT 135) | ATE (full align) |
|---|---|---|---|---|
| original | 102 | 102 | 398 | 67.6 |
| gyro mask fix only | 88 | 88 | 365 | 63.0 |
| + mid-rotation + nonholo | 6 | 8 | 187 | 20.2 |
| + accel clamp | 0 | 1 | 79 | 23.9 |
| + feature depth correction | **2** | 2 | **148** | **4.6** |
| depth correction w/o gyro fix / hgp depth | 9-31 | - | 170-191 | 21-24 |

### Result (full 2687 frames, mode 1)
`pose rejected (kinematic)` 1818 -> **24**, `predictionFallbacks` 911 -> **36**, keyframes 858 -> 410, 0 emergency/lost. ATE (120-frame SE3) 371.39 -> **86.54 m**; RPE_T 308.44% -> **37.39%**; RPE_R 2.50 deg; map completeness 0.645 -> **0.943**, RMSE_z 2.461 -> **0.725 m**, RMSE_xy 0.041 m, 24151 matched points / 122 valid sessions. Runtime 120.6 -> 129.0 s (+7%, ~3 ms/frame extra stereo queries + residuals). The final config was verified bitwise identical on two repeated 300-frame runs (no-debug formal path); the full 2687-frame run was executed once.

### Residual limitations
- RPE_T 37% is above the 20% target: the RMSE is tail-driven by the sharp turns (median 5 m RPE 0.65 m = 13%, p90 3.1 m); around frames 443-449 a 0.3 rad/frame turn costs ~10 m local error while the wheel-based C2 stays at 0.5-1 m. Gating the depth correction / holding the speed during turns was tested and made it worse; a stronger rotation prior and tighter decel clamps also worsened it. A proper fix needs a stronger stereo scale/translation front-end (e.g. PnP over matched features) rather than more predictor tuning.
- Reproducibility caveat: diagnostics runs with `SID_PRED_DEBUG` (extra I/O) can change the async pipeline timing and thus the trajectory; the no-debug formal path was deterministic in the repeated 300-frame checks.
