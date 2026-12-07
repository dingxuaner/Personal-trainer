#!/bin/bash
set -eu
cd -- "$(dirname -- "$0")"
if systemctl is-active --quiet s100-pose; then
    echo '先停止此前的普通骨架后台服务，释放摄像头。'
    sudo systemctl stop s100-pose
fi
if ss -ltn | grep -qE ':8081[[:space:]]'; then
    echo '8081 端口已被占用。已有深蹲程序时可直接打开 http://<S100-IP>:8081。'
    echo '请先在原运行终端按 Ctrl+C，或执行 sudo systemctl stop s100-squat-coach，再重新启动。'
    exit 1
fi
if command -v fuser >/dev/null && fuser /dev/video0 >/dev/null 2>&1; then
    echo '摄像头正被其他程序占用，请先停止原来的摄像头程序，再运行本脚本。'
    exit 1
fi
exec /usr/bin/python3 -u app.py "$@"
