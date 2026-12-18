# SID-SLAM C2（INS + WheelOdom + StarOrientation）接入与 SyLunar 测试

> 目标：在 SyLunar 14 序列（9 Formal + 5 光照）上测试 SID-SLAM C2（IMU + Wheel 路径长 + Star 绝对航向）的效果：
> 1) ATE/RPE；2) 地图点 10 m session 对准真值地图精度；3) `traj_xy.svg` 输出到 `log/SID-SLAM_imu_wheel_star/{seq}/`；
> 结论写入 `Rover-SLAM/evaluation/wi_classic.md` 的 `# SID-SLAM` 节。流程遵守 `.claude/skills/sylunar-batch-eval/SKILL.md`
> 与 `test-rules.md`（一次只 stage 一个序列并清理；禁止写 `/mnt/g`；严格串行；评估复用既有程序）。

## 1. SID-SLAM 原生事实（DeepWiki 查询结论）

- 仅 RGB-D：`SequenceSettings` 的 stereo 分支未实现；示例 `rgbdTUM/rgbdETH` 读 RGB + 深度，`Frame::loadImage`
  存 `depthImg`（`CV_32F` 米）、`grayImgTs` 并转灰度；`Pose` 为 `T_wc`（OpenCV 相机系，x右/y下/z前），地图点
  `X/Y/Z` 数组即世界系坐标（与 `R_wc,t_wc` 同系）。
- 跟踪/优化：`TrackingFrontEnd` 用 `Tracker`（semi-direct 光度 + 特征）逐帧估计位姿；新关键帧触发
  `OptimizerCeres`（`windowOptimizer`，local）窗口 BA：`deltaPoses[keyId]` 为 6 维**左扰动量**
  `[v(0:3), w(3:5)]`，更新 `Rcw' = exp(w) Rcw`，`tcw' = exp(w) tcw + v`（`exp_lie` 为 SE3 左扰动）；
  `fixedKeyframes`（前 2 帧固定）无 `deltaPose`，需用常零参数块 + `SetParameterBlockConstant`。
  `buildProblem() -> addResiduals_poseOptimization()` 是注册新残差块的入口。
- 硬编码深度上限 `MAX_DEPTH_VALUE = 4.0` m（HGP/特征/平面估计都用它），SyLunar 远距（10–50 m）必须提高（取 100 m）。
- 轨迹输出：`saveKeyframesTrajectoryTUM()` 写 `CameraTrajectory.txt`（TUM：ts x y z qx qy qz qw，ts=`grayImgTs`）；
  无地图点导出函数，需自行遍历 `SID_SLAM::keyframes` 的 `hgp/hgpInf/features` 取 `X[i],Y[i],Z[i]`（按指针去重）。
- 构建：`source /opt/ros/noetic/setup.bash && cmake .. -DCMAKE_PREFIX_PATH="/opt/ros/noetic;/usr/local"
  -DCeres_DIR=supervins_ws/ceres-solver/install/lib/cmake/Ceres`（Ceres 2.1.0；系统 Ceres 2.3 缺 absl 不可用）。

## 2. SyLunar 适配方案

- **输入**：左目 + 右目（rectified pinhole 1280×960，fx=fy=969，cx=639.5，cy=479.5，基线 0.2548 m）。
*双目稀疏点对匹配*
- 不做 SGBM 稠密深度；改为在 SID-SLAM 提取 HGP 候选点 / AKAZE 特征点时按需做极线稀疏双目匹配（粗到精 SAD -> 亚像素 -> ZNCC/唯一性校验），只写回这些点的稀疏深度（CV_32F）；
- 匹配器单线程、无内部分配、步长 8→2→1 粗到精，目标是每帧全部稀疏点匹配 <10 ms，并要求 subagent 在真实 SyLunar 双目对上做 1000 点微基准实测并报告耗时；
- 双目查询用 thread_local 作用域限定在跟踪线程的提取/跟踪阶段，避免窗口优化线程误用当前帧双目图。

  SID-SLAM 原生为 RGB-D，且不需要稠密深度：DeepWiki 确认深度只在 HGP 候选点/特征点处（`thereIsDepthKinect`）、
  3×3 邻域、`planeEstimation`（可回退）与优化期 `getDepthObservation`（可无观测）被读取。
  **不使用 SGBM 稠密深度**（用户指令：SGBM 不适合 SLAM；月面弱纹理远距下噪声/无效点污染半直接初值）。
  改为**稀疏极线双目匹配**：仅在提取阶段对 HGP 候选点与 AKAZE 特征点按需查询深度——沿极线行做
  粗到精 SAD/ZNCC（步长 4 -> ±4 步长 1 亚像素抛物线、唯一性比、ZNCC 置信度校验），返回米制深度
  `z = fx*b/disp`（0.3–99 m）。查询缓存/统计，**每帧全部稀疏点匹配耗时须 <10 ms**（用
  `StereoDepth` 内部计时与计数输出验证）。匹配结果写回当前帧/关键帧 `depthImg`（`CV_32F`，其余像素 0）；
  稀疏深度图 + `planeEstimation` 回退即可。双目查询仅在本线程提取/跟踪期间启用（thread_local 作用域，
  防止窗口优化线程误用当前帧左右图）。`MAX_DEPTH_VALUE` 提到 100 m。
- **时间戳**：帧戳 `t_i = i/3`（与 GT/IMU/wheel/star 时钟一致）；`sidSlam.rosActive = true` 关闭实时 sleep 节流。
- **新示例**：`Examples/RGB-D/Sylunar/rgbdSylunar.cpp`（headless，`visualization: 0`），参数：
  `<dataset_dir> <systemSettings.yaml> <camera yaml> <sequenceSettings.yaml> <out_dir> <seq> <mode 1=C1|2=C2> <imu_shift>`；
  启动时加载 IMU（ts+lag 平移、清洗：|a|>50 或 |a|∉[0.5,3.0] 插值、gyro ±15 中值滤波、偏离>0.25 rad/s 替换、钳位 2.5 rad/s）、
  `wheel_series.csv`（24 Hz）、`star_series.csv`（50 Hz），生成 `R_wg`（加速度均值上行 -> 转 +z）、外参 `T_b_c1`。
- **C2 因子（与 Rover-SLAM/ORB-SLAM3 C2 同一物理观测模型）**：加入 `OptimizerCeres::addResiduals_poseOptimization`
  的 `problem_pose`（仅 `BA_type=="local"`；窗口内按时间排序的关键帧相邻对 dt∈[0.05,2.0] s；用 NumericDiffCostFunction）：
  1. IMU 陀螺预积分旋转边：`r = log(ΔR_ij^T R_wb_i^T R_wb_j)`，`R_wb = R_wc R_cb`，info=200，Huber=0.15 rad；
  2. Wheel 路径长边：`r = ||p_wb_j - p_wb_i|| - ∫ v_wheel dt`，`p_wb = t_wc + R_wc t_cb`，info=100，Huber=0.5 m；
  3. Star 绝对航向边：`r = wrap(ψ_k - δ - ψ_abs(t_k))`，`M = R_wg R_wc`，`ψ = atan2(M12, M02)`，info=800，Huber=0.25 rad；
     δ 由首个关键帧锚定一次并固定（星向无偏，非偏置）。
  - 外参 `T_b_c1`：`t_bc=[0.568,0.12,1.15]`，`R_bc=Ry(+22.5°)*A`，`A=[[0,0,1],[-1,0,0],[0,-1,0]]`；
    `R_cb=R_bc^T`，`t_cb=-R_cb t_bc`。
  - C1=仅 IMU（wheel/star 关闭）；C2=三者全开。

### howto IMU

- **SID-SLAM 本身没有 IMU**（DeepWiki 确认）：无 IMU 状态/预积分/惯性残差，无 stereo-inertial 模式，YAML 无 IMU 字段；
  `MotionEstimator` 的速度先验与运动模型校验代码处于注释/恒 true 状态，不构成可用惯性通道。因此不能走 Rover/SuperVINS
  那种原生 VIO 初始化路线，只能在现有视觉管线上做因子级注入。
- **Rover-SLAM 为何也不是 Stereo-Inertial 版**（`Rover-SLAM/evaluation/wi_rover_diag.md` §1/§3）：
  1) 原生 `System::IMU_STEREO` 在 3 fps 下 `PredictStateIMU`-only 跟踪跳过逐帧视觉匹配、搜索窗不随帧间隔放大、
     LocalMapping/VIBA 节流导致丢图换图（ResetActiveMap/CreateMapInAtlas 世界系跳变）、丢图不重定位；
  2) 本数据集 IMU 有异常值块，调噪声/外参无法对症；
  3) 结论是**保留已验证的纯视觉跟踪管线不变，在 LocalBA 中默认关闭地注入传感器因子**（C1=IMU，C2=再加 Wheel/Star），
     不引入速度/加速度/零偏状态，也避免 3 fps 下 VI 初始化失败。
- **SID-SLAM 沿用 Rover-SLAM 的既有方式**：
  - IMU 只作为**鲁棒陀螺预积分旋转因子**加进 `OptimizerCeres::addResiduals_poseOptimization` 的窗口位姿问题：
    `r = log(ΔR_ij^T (R_wc,i R_cb)^T R_wc,j R_cb)`，info=200，Huber δ=0.15 rad；与 Rover `EdgeImuRotSE3` 完全同一模型；
    SID-SLAM 的 pose 参数是左 SE(3) 扰动 `deltaPose=[v,w]`，Ceres 残差用同一参数化重建 `Rcw',tcw'`。
  - 加速度只用于鲁棒清洗与星向重力对齐 `R_wg`（加速度均值指上 -> 相机系 -> 旋到 +z），**不进惯性平移/速度残差**；
    速度/位置仍由视觉 + Wheel 路径长约束决定。
  - 数据预处理与 Rover 相同：IMU 时间戳按 `log/wheelodom/calibration.json` 的 `lag_imu` 平移（不再二次施加到
    wheel/star 序列）；清洗规则（|a|>50 或 |a|∉[0.5,3.0] 插值、gyro ±15 样本中值滤波、偏离 >0.25 rad/s 替换、钳位 2.5 rad/s）；
    外参 `T_b_c1` 同 `wi_rover.md` §1.3（`R_bc=Ry(+22.5°)A`，`t_bc=[0.568,0.12,1.15]`）。
  - C1/C2 开关：mode=1 只启用 IMU 旋转因子；mode=2 同时启用 Wheel 路径长 + Star 绝对航向因子（δ 首帧固定）。
    纯视觉基线 = 不调用 `SensorFusion::load`（或 mode=0），默认关闭，不改变纯视觉图结构。
- **输出**：`log/SID-SLAM_imu_wheel_star/<seq>/`：`CameraTrajectory.txt`（原始 TUM，CV 世界）、`KeyFrameTrajectory.txt`、
  `run.log`、`traj_xy.svg`；地图点 PLY 到 `log/map-eval/maps/SID-SLAM_imu_wheel_star/<seq>.ply`。
  FLU TUM 由 `convert_slam_to_tum.py`（新增 `SID-SLAM_imu_wheel_star` 配置：tum_space + rotate + preserve_ts）生成
  `log/SID-SLAM_imu_wheel_star/sylunar_<seq>_odom_tum.txt`。
- **评估**：
  - RPE/ATE：`run_aterpe_eval.py --recalculate --seq [seq] --algo SID-SLAM_imu_wheel_star --result-base log/SID-SLAM_imu_wheel_star`
    （`ALGO_STYLES` 增补该变体样式；`log/evaluation/SID-SLAM_imu_wheel_star/[seq]/eval_cfg.yaml` se3/120）。
  - 地图：`Rover-SLAM/evaluation/map_eval/session_eval.py --seq [seq] --algo SuperVINS --slam-map [ply] --slam-traj [tum]
    --traj-format tum --align-mode pose --gt-traj log/GT/[seq]/stamped_groundtruth.txt --out log/map-eval/results_imu_wheel_star/SID-SLAM_imu_wheel_star/[seq]`
    + `plot_result.py` 出图。
  - 图表：`traj_xy.svg` 放在 `log/SID-SLAM_imu_wheel_star/[seq]/`（run_aterpe_eval `--result-base` 即该目录）。

## 3. 代码改动清单

- `utils/definesAndIncludes.h`：`MAX_DEPTH_VALUE 4.0 -> 100.0`。
- 新增 `include/SensorFusion.h` + `classes/SensorFusion.cpp`：IMU/轮速/星向加载、清洗、预积分、插值、外参、`R_wg`、δ。
- 新增 `include/SensorFactors.h`（Ceres 数值微分 cost functors：IMU rot / wheel path / star yaw）。
- `include/Optimizer/OptimizerCeres.h` / `classes/Optimizer/OptimizerCeres.cpp`：`addResiduals_poseOptimization` 末尾追加
  C2 因子；固定关键帧用常零 6 参数块并 `SetParameterBlockConstant`。
- 新增 `include/StereoDepth.h` + `classes/StereoDepth.cpp`：稀疏极线双目深度查询（<10 ms/帧），
  以及 `PointSelector::thereIsDepthKinect` 的 stereo 回退（仅在提取/跟踪作用域内生效，写回稀疏 depthImg）。
- 新增 `Examples/RGB-D/Sylunar/rgbdSylunar.cpp` + `camerasSylunar/sylunar.yaml` + `sequenceSettings.yaml` +
  `systemSettings_sylunar.yaml`；`CMakeLists.txt` 增加 `rgbdSylunar` 目标与 `SensorFusion.cpp`、`StereoDepth.cpp`。
- 评估脚本：`convert_slam_to_tum.py` 增 `SID-SLAM_imu_wheel_star`；`run_aterpe_eval.py` 增 `ALGO_STYLES` 条目。
- 新增 `SID-SLAM/run_sylunar_c2.sh`（单序列 run + 转换 + 评估 + 图）与批量 driver（严格串行、stage/cleanup）。

## 3.5 结果位置（每序列，按 SID-SLAM 实际版）

> 对照 SuperVINS 版模板适配到 SID-SLAM；SID-SLAM 只有 C2 一个测试变体（`SID-SLAM_imu_wheel_star`），
> 没有既有纯视觉基线/C1 三曲线，故主图是 **GT + SID-SLAM C2** 单曲线。

- **原始输出**：`log/SID-SLAM_imu_wheel_star/<seq>/{CameraTrajectory.txt,KeyFrameTrajectory.txt,run.log}`
  （原始 TUM `ts x y z qx qy qz qw`，相机 CV 世界，ts=i/3；`run.log` 记录传感器加载、因子计数、稀疏双目匹配耗时）。
- **地图点原始**：`log/SID-SLAM_imu_wheel_star/<seq>/map_points.ply`，并拷贝为
  `log/map-eval/maps/SID-SLAM_imu_wheel_star/<seq>.ply`（ASCII PLY，SID-SLAM 世界系，keyframe `hgp/features` 去重导出）。
- **转换 FLU TUM**：`log/SID-SLAM_imu_wheel_star/sylunar_<seq>_odom_tum.txt`
  （`convert_slam_to_tum.py --seq <seq> --algo SID-SLAM_imu_wheel_star`，tum_space + rotate + preserve_ts）。
- **评估输入**：`log/evaluation/SID-SLAM_imu_wheel_star/<seq>/{eval_cfg.yaml,stamped_traj_estimate.txt,stamped_groundtruth.txt}`
  （`eval_cfg.yaml` = `align_type: se3` / `align_num_frames: 120`；traj link 指向 FLU TUM，GT link 指向 `log/GT/<seq>/stamped_groundtruth.txt`）。
- **轨迹对比图 + 评估结果**：`log/SID-SLAM_imu_wheel_star/<seq>/{traj_xy.svg,traj_xyz_t.svg,traj_yaw_t.svg,result.txt}`
  （`run_aterpe_eval.py --recalculate --seq <seq> --algo SID-SLAM_imu_wheel_star --result-base log/SID-SLAM_imu_wheel_star`；
  `result.txt` = ATE/RPE 指标）。
- **地图 session 评估**：`log/map-eval/results_imu_wheel_star/SID-SLAM_imu_wheel_star/<seq>/`
  （`summary.json`、`sessions.csv`、`registered_*.npz`、`plot_manifest.json`、`map_preview_slam.png`、`coverage_error_slam.png`、`session_rmse_z.png`）。
  命令：`session_eval.py --seq <seq> --algo SuperVINS --slam-map <ply> --slam-traj <FLU TUM> --traj-format tum
  --align-mode pose --gt-traj log/GT/<seq>/stamped_groundtruth.txt --out ...`；绘图
  `plot_result.py --algo SID-SLAM_imu_wheel_star --seq <seq> --result-dir ...`（conda `rover_slam` python）。
- **前缀 diag（300 帧）**：`log/SID-SLAM_imu_wheel_star/diag/<seq>/{run_prefix300.log,CameraTrajectory.txt,traj_xy.svg,metrics.txt}`
  （不覆盖正式输出，用于调参/排查发散）。
- **汇总**：`log/SID-SLAM_imu_wheel_star/tables/{rpe_ate.csv,map_session.csv}`、`log/SID-SLAM_imu_wheel_star/SUMMARY.md`、
  `Rover-SLAM/evaluation/wi_classic.md # SID-SLAM`（SID-SLAM 行外挂于 batch 表；`log/batch_imu_ws/tables/rpe_ate_10x9.md`
  等 10 变体表不含 SID-SLAM，除非另行要求并入；每完成一序列更新汇总表与 wi_classic.md 节）。
- 可选对照（仅当明确需要时再跑）：纯视觉基线 `log/SID-SLAM/<seq>/`、C1 `log/SID-SLAM_imu/<seq>/`，格式同 C2；
  三轨迹对比图另放 `log/SID-SLAM_imu_wheel_star/<seq>/traj_xy_cmp.svg`，不改主图口径。

## 4. 测试与验收

1. 编译通过；**调试/诊断阶段只从 `~/Downloads/SyLunar/` 下现成已 stage 的序列读取，先跑约 300 帧**（`SLAM_MAX_FRAMES=300`）：
   若 300 帧不发散、帧数/传感器因子/匹配耗时正常，才考虑全序列；发现发散或潜在问题先做前缀 diag，不宜直接跑全序列。
2. 14 序列逐序列：`stage_seq.py [seq]` → SID-SLAM C2 → 转换 → `run_aterpe_eval.py`（traj_xy.svg 落 `log/SID-SLAM_imu_wheel_star/[seq]/`）
   → `session_eval.py` + `plot_result.py`（地图表）→ 清理 `~/Downloads/SyLunar/[seq]`。
3. 汇总写入 `Rover-SLAM/evaluation/wi_classic.md` 的 `# SID-SLAM` 节：方法、参数、ATE/RPE 表、地图 RMSE 表、图链接、已知局限。

## 5. TODO（实时更新）

- [x] SensorFusion 加载/清洗/预积分模块（代码完成；smoke 日志确认 IMU/wheel/star 加载 42876/20545/42876；mode 0 已修复为纯视觉）
- [x] Ceres C2 因子 + 优化器接线（代码完成并编译通过；窗口 BA 因子计数已实测，如 `imu=9 wheel=9 star=10 (kfs=10)`）
- [x] Sylunar 示例（稀疏双目 StereoDepth + 轨迹/地图导出）与 CMake（编译通过；ROS 可选 OFF、Pangolin 可选 OFF）
- [x] 编译 & 试跑（2026-12-17：传感器 6-DoF 预测（IMU ΔR + Wheel 路径长 + Star 航向）+ gyro 异常块修复 + 3fps 特征跟踪阈值 0.15；FormalSP_02 300 帧 smoke 0 emergency、ATE 2.13 m；全序列 2569/2569 帧，ATE 44.37 m、RPE_T 7.75%、地图 RMSE_z 0.520 m，见 changelog.md / wi_classic.md）
- [ ] 14 序列批量运行、评估、绘图、清理（仅 FormalSP_02 完成：ATE/RPE + 地图 + traj_xy.svg）
- [x] 写 `wi_classic.md # SID-SLAM` 节（已写 FormalSP_02 方法与结果，待 14 序列批量后补全汇总表）
- [x] 更新 `changelog.md`（2026-12-17）
- [x] C1 发散修复（2026-12-17）：gyro 清洗掩码 bug + C1 双目深度平移观测 + 非完整约束 + 速度限幅；FormalCE_03 kinematic 1818→24、ATE 371→86.5 m、RPE_T 308→37.4%、completeness 0.645→0.943（§6）
- [ ] C1 剩余 13 序列批量（修复后）；RPE_T 仍 37%，急转弯窗口为主，后续可换双目 PnP 平移前端

## 6. C1（仅 IMU）FormalCE_03 发散修复（2026-12-17）

- **根因**：
  1. `SensorFusion::loadImu` 的 gyro 修复沿用了 accel 的 bad 掩码，把起步段被饱和块（~13.5 rad/s）污染的邻样本插值进来，清洗后前 0.5 s 出现 ~1.4 rad/s 的伪 gyro 斜坡；0→1 帧预积分 0.47 rad（GT 0.0018）。C2 因 wheel/star 观测掩盖了该 kick。
  2. C1 没有平移观测：`SID_NO_PREDICT=1` 时纯视觉跟踪只有 ~0.03 m/帧（GT 0.45）；C-V 预测 `v=(last-prev)/dt` 是单位增益反馈，把每帧跟踪误差积分放大，速度 0.45→1.4 m/帧（3.1 A/B）。
  3. 转弯（0.2-0.3 rad/帧）时匹配特征降到 0-5 个，恰好是速度变化最大的区间。
  - 反证：`SID_ORACLE_SPEED=1.4` 固定速度 seed 下跟踪器 120 帧 ATE 0.56 m、0 fallback → 视觉代价本身没问题，问题在平移 seed。
- **修法**（均限 C1，`!wheelEnabled()`）：
  - `SensorFusion.cpp`：accel/gyro 独立掩码、各自从本通道好样本插值修复。
  - `frontEnd.cpp`：C1 视觉平移 = 车体前向速度（`R_cb*e_x` 投影 + 非完整约束）的中值/EMA，速度变化受纵向加速度上限约束；C-V 位移按区间中点旋转积分（与 wheel 分支一致）；保留 `SID_PRED_DEBUG` 诊断输出。
  - `Tracker`/`CeresTracker`/`SensorFactors.h`：用当前帧稀疏双目深度对**匹配 AKAZE 特征**做 1-D 前向位移 IRLS 校正（求解光度初值前）+ `log(z_pred/z_meas)` 残差；增加相邻帧非完整约束残差（消除横向/垂向平移自由度）。
- **结果（2687 帧，mode 1）**：kinematic 拒绝 1818→24，fallback 911→36，KF 858→410；ATE 371.4→86.5 m，RPE_T 308%→37.4%，RPE_R 2.50°；地图 completeness 0.645→0.943、RMSE_z 2.461→0.725 m（122/122 valid sessions）；耗时 120.6→129.0 s（+7%）。
- **遗留**：RPE_T 37% 仍高于 20% 目标，RMSE 由少数急转弯窗口主导（中位 0.65 m=13%，p90 3.1 m）；已验证"转弯期间关掉深度校正/保持速度"、增强旋转先验、收紧减速上限均更差。进一步需把平移观测做成真正的双目 PnP/尺度前端，而非继续调预测器。
- 当前验证入口：`run_headless.sh ... <out> FormalCE_03 1 -1.1`（默认配置即修复版；诊断开关见 changelog）。
