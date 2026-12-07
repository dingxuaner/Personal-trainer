#!/bin/bash
set -eu
cd -- "$(dirname -- "$0")"
for service in s100-pose s100-squat-coach s100-pushup-coach s100-shoulder-coach; do
    if systemctl is-active --quiet "$service"; then
        echo "停止旧相机服务 $service，释放 RGB 摄像头。"
        sudo systemctl stop "$service"
    fi
done
if command -v fuser >/dev/null && fuser /dev/video0 >/dev/null 2>&1; then
    echo 'RGB 摄像头已被占用。如果融合服务正在运行，请直接打开 8084 页面。'
    echo '若要前台运行：sudo systemctl stop s100-fitness-fusion；再 bash start.sh。'
    echo '其他前台程序请在原终端按 Ctrl+C 停止。'
    exit 1
fi
exec /usr/bin/python3 -u app.py "$@"
