# 源码与复现

公开仓库地址：[github.com/dingxuaner/Personal-trainer](https://github.com/dingxuaner/Personal-trainer)。

本仓库对应 **2026-12-07 工作台交接版**。设备开发记录中的 V6 指深蹲训练程序。电脑端使用 Windows PowerShell，板端使用 Linux 终端。

### 启动工作台与档案服务

准备 Python 3.11、Edge 或 Chrome。体验人脸识别时，将 USB 摄像头接到运行浏览器的电脑，或使用内置摄像头。访客模式可跳过摄像头。

```powershell
git clone https://github.com/dingxuaner/Personal-trainer.git
cd Personal-trainer/03-源码与复现
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe coach.py
```

看到启动地址后打开 [本机工作台](http://127.0.0.1:8765/)。在「档案 → 注册会员 → 新访客训练」进入访客模式，再回工作台查看报告。档案服务首次启动时在本目录创建 `fitness.sqlite3`。停止服务按 Ctrl+C。

如需使用 YuNet 与 SFace，先停止服务，运行以下两行。第一行从 OpenCV Zoo 下载模型，需要联网。模型齐备后可离线识别。请在首次注册会员前选定识别模式，因为不同模型生成的会员特征无法互认。

```powershell
.\.venv\Scripts\python.exe coach.py --models
.\.venv\Scripts\python.exe coach.py
```

打开工作台并允许浏览器访问摄像头，正面入镜后按注册提示建立会员档案。缺少模型时程序默认使用 Haar 检测与本地直方图匹配。

### 在 RDK S100 上运行动作分析

板端源码来自 2026-12-07 归档。首次复现建议使用融合版，一路 RGB 输入即可分析深蹲、俯卧撑与推肩。它提供独立的实时网页，可以单独于电脑工作台运行。

| 工程 | 用途 |
| --- | --- |
| [三动作融合版](s100/s100_fitness_fusion/) | 使用板端 RGB 摄像头，YOLO11 Pose 在 BPU 上输出 17 个骨架关键点，随后选择动作分析器。 |
| [机器人双目版](s100/s100_robot_fitness/) | 从机器人头部接收 MJPEG 双目流。在本工程的 config.json 中把 camera.url 和 camera.raw_url 改为实际流地址，再运行 python3 app.py，通过 8085 端口查看。 |
| [深蹲](s100/s100_squat_coach/) · [俯卧撑](s100/s100_pushup_coach/) · [推肩](s100/s100_shoulder_coach/) | 三个动作的独立工程，各自包含入口、配置和分析代码。 |

在已安装地瓜官方 YOLO11 Pose 示例及 S100 HBM 模型的板卡上克隆仓库。接入 RGB 摄像头，在融合版 [config.json](s100/s100_fitness_fusion/config.json) 中核对 camera.device（默认 /dev/video0）、model.sample_path 和 model.model_path。启动脚本会停止正在运行的旧动作相机服务，以释放摄像头。

```bash
cd Personal-trainer/03-源码与复现/s100/s100_fitness_fusion
bash start.sh
```

终端出现 `Fitness fusion ready` 后，在板卡浏览器打开 [实时分析页](http://127.0.0.1:8084/)，或在同一局域网的电脑访问 `http://<板卡IP>:8084/`。侧身做深蹲或俯卧撑，正面做推肩。按 Ctrl+C 停止服务。[板端运行与部署说明](s100/s100_fitness_fusion/README.md)

### 对接姿态分析程序

设备端将摄像头画面送入 S100 训练程序，指导语经机器人音频接口输出。公开服务监听工作台所在电脑的 `127.0.0.1:8765`。跨设备使用时，需要在工作台一侧提供同机适配程序。仓库提供接口和样例，S100 视觉服务也可独立运行，板端入口见上方说明。整机语音与工作台联动仍需另行部署。

1. 训练者进入工作台后，同页适配器调用 `window.personalTrainer.start('squat')` 开始一组训练，保存返回的 `sessionId`。使用 `motion({sessionId, eventId, value})` 更新累计次数，再调用 `finish(sessionId)` 结束该组。上述方法均属于 `window.personalTrainer`。
2. 将样例中的 `sessionId` 替换为本组编号，向 `POST /api/pose-report` 发送 UTF-8 JSON。请求头为 `Content-Type: application/json`、`X-Coach: 1` 和 `Authorization: <当前工作台身份会话的 token>`。看板每两秒查询该会话的最新报告。[报告 JSON 样例](examples/pose-report.json)
3. 同页接入视频时调用 `window.personalTrainer.setPoseStream({userId, source, format})`。MJPEG 流使用 `mjpeg`，浏览器能直接播放的视频 URL 使用 `video`。原始 ROS 图像或 RTSP 流须先转换。
