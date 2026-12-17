#!/usr/bin/env bash
# Single headless entry point for SID-SLAM on SyLunar.
# Disables all visualization (no Pangolin, no visual-lcd cv::imshow, no Rerun, no Qt/Wayland).
# Usage: ./run_headless.sh <dataset_dir> <systemSettings.yaml> <sequenceSettings.yaml> <out_dir> <seq> <mode 1|2> <lag_imu> [max_frames]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
unset DISPLAY WAYLAND_DISPLAY || true
export QT_QPA_PLATFORM=offscreen
export CUVSLAM_RERUN_MODE=none
export MPLBACKEND=Agg
BIN="$SCRIPT_DIR/Examples/RGB-D/Sylunar/rgbdSylunar"
exec "$BIN" "$@"
