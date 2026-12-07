# 瓜教练 · 运动私教机器人

| 提交项 | 入口 |
| --- | --- |
| 3 分钟演示视频 | [视频发布状态与分镜](#demo) |
| 项目说明 | [应用场景、方案、成员贡献与测试结果](#project) |
| GitHub 公开仓库与复现说明 | [电脑端与 RDK S100 运行步骤](#reproduce) |
| AI Native 开发记录 | [开发者反馈、AI 修改与验证记录](#ai-native) |

<a id="demo"></a>

## 3 分钟演示视频

**小红书作品链接待补。** 展示内容和拍摄顺序见[三分钟演示分镜](docs/demo.md)。发布笔记须带 **#DDC2026 #地瓜机器人**，并将公开作品链接填入比赛工作台。仓库中的[立定跳远片段](jump-report/jump.mp4)用于工作台报告回放。

<a id="project"></a>

## 项目说明

瓜教练面向健身房和工间训练。训练者做深蹲时，机器人跟踪动作、计数并通过语音给出提示。训练结束后，使用者可以回看关键动作、查看纠正建议，并在个人档案里找到以往的训练记录。

**评委快速体验**　下载仓库 ZIP 并完整解压，用 Edge 或 Chrome 双击打开 `index.html`。点击立定跳远视频，依次查看下蹲、蹬伸、腾空和触地四个关键帧。以第 86 帧为例，报告给出的左膝角为 116°，页面同时列出本例的参考范围 75–85° 和下一组练习建议。离线回放使用仓库自带的样例，无需机器人、摄像头或 Python。[下载公开演示源码与素材](https://github.com/dingxuaner/Personal-trainer/archive/refs/heads/main.zip)

### 方案架构与公开范围

| 环节 | 输入、处理与输出 | 可复现范围 |
| --- | --- | --- |
| 机器人训练 | 方案采用星尘 T1 本体、Gemini 2 摄像头和 RDK S100。端侧训练程序跟踪训练者、分析动作，将计数和指导语送到训练界面与音频输出。 | 已公开 S100 上的实时姿态推理、动作识别和计数程序。[板端源码](s100/) |
| 训练工作台 | 浏览器播放视频，用关键帧、八项评分和六组左右关节曲线展示立定跳远报告。姿态程序也可以接入实时视频并推送新报告。 | [工作台源码](index.html) · [跳远报告数据](jump-report/report.js) |
| 成员与训练记忆 | 电脑摄像头采集人脸，Python 服务在本机识别会员或创建访客。SQLite 保存身份、到访和训练记录，工作台按当前身份读取历史。 | [本地服务](coach.py) · [档案页](profiles.html) · [依赖版本](requirements.txt) |

### 成员贡献

| 成员 | 分工 |
| --- | --- |
| 王浩冉（北京大学，队长） | 负责机器人本体控制、整机集成和项目统筹。 |
| 党瑞东（清华大学） | 负责机器人动作示范与感知验证。 |
| 丁旭冉（华东理工大学） | 负责软件交互与训练看板，包括成员档案、训练报告和跳远回放。 |

### 已有基础与现场新增

团队沿用星尘 T1 机器人平台、RDK S100 计算平台和既有训练程序。会员识别使用 OpenCV 的 YuNet 人脸检测与 SFace 特征模型。[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)

12 月 5–6 日开发记录可追溯到以下改动。入场时的代码快照尚未留档，现场工作按可核对的具体改动列出。

- **训练启动**　将 V6 深蹲程序的独立测试入口和启动选项移除，使操作者可以从 IDE 直接进入摄像头分析、计数和语音指导。
- **训练报告**　将手工导入改为姿态程序推送，在成员档案的训练报告入口补上纠正建议。跳远工作台加入视频、四张关键帧、阶段指标和关节曲线，支持在一页中对照动作与建议。
- **成员切换**　固定导航栏的姓名区域，解决识别会员后长昵称挤动操作按钮的问题。

### 测试结果

| 对象 | 方法与观察结果 |
| --- | --- |
| 公开工作台服务（2026-12-07 复测） | 在临时空目录中用 Windows、Python 3.11.16 启动服务。首页、档案页、报告脚本和四张关键帧均返回 HTTP 200。视频字节范围请求返回 HTTP 206，读取长度与请求一致。 |
| 访客与报告接口（同次复测） | 服务自动创建 SQLite 数据库。创建访客后读取到同一身份的训练上下文，将仓库样例推送后再读回，报告内容与版本标识均一致。本轮覆盖 HTTP 服务与数据往返。 |
| S100 深蹲（既有设备记录） | 终端出现 `FLOW: active`、`Reps: 6` 和 `VOICE_PLAYBACK_OK: Tina`。同一批记录也出现短暂跟踪丢失、重复提示及一次云端语音超时。缺少同步人工计数，尚无法给出计数准确率。 |
| 网页布局（开发期回归） | 在 Edge 的四种窗口宽度下切换短昵称与 32 字长昵称，工作台与档案页记录到的导航按钮位移均为 0 像素。 |

电脑端复测使用现有 OpenCV 4.11.0 环境，交接依赖文件固定为 4.10.0.84。本轮未复测摄像头人脸识别，也未在机器人上重跑从训练结束、生成报告到网页刷新的完整流程。

板端源码附带逻辑测试和离线骨架回放数据。2026-12-07 在电脑上运行归档自带的测试，融合版 49/49、机器人双目取图 3/3、独立推肩 21/21、独立深蹲 17/19 通过。独立深蹲的两项失败涉及跟踪置信度阈值。上述复测未调用 S100 BPU。原板端验证报告另列出十个标注场景的计数对比。[归档验证报告](s100/s100_fitness_fusion/validation/REPORT.md)

<a id="reproduce"></a>

## GitHub 公开仓库与复现说明

公开仓库地址：[github.com/dingxuaner/Personal-trainer](https://github.com/dingxuaner/Personal-trainer)。下列步骤对应[公开源码快照](https://github.com/dingxuaner/Personal-trainer/tree/2e2a08e)。

本仓库对应 **2026-12-07 工作台交接版**。设备开发记录中的 V6 指深蹲训练程序。电脑端使用 Windows PowerShell，板端使用 Linux 终端。

### 启动工作台与档案服务

准备 Python 3.11、Edge 或 Chrome。体验人脸识别时，将 USB 摄像头接到运行浏览器的电脑，或使用内置摄像头。访客模式可跳过摄像头。

```powershell
git clone https://github.com/dingxuaner/Personal-trainer.git
cd Personal-trainer
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe coach.py
```

看到启动地址后打开 [本机工作台](http://127.0.0.1:8765/)。在「档案 → 注册会员 → 新访客训练」进入访客模式，再回工作台查看报告。档案服务首次启动时在仓库目录创建 `fitness.sqlite3`。停止服务按 Ctrl+C。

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
cd Personal-trainer/s100/s100_fitness_fusion
bash start.sh
```

终端出现 `Fitness fusion ready` 后，在板卡浏览器打开 [实时分析页](http://127.0.0.1:8084/)，或在同一局域网的电脑访问 `http://<板卡IP>:8084/`。侧身做深蹲或俯卧撑，正面做推肩。按 Ctrl+C 停止服务。[板端运行与部署说明](s100/s100_fitness_fusion/README.md)

### 对接姿态分析程序

设备端将摄像头画面送入 S100 训练程序，指导语经机器人音频接口输出。公开服务监听工作台所在电脑的 `127.0.0.1:8765`。跨设备使用时，需要在工作台一侧提供同机适配程序。仓库提供接口和样例，S100 视觉服务也可独立运行，板端入口见上方说明。整机语音与工作台联动仍需另行部署。

1. 训练者进入工作台后，同页适配器调用 `window.personalTrainer.start('squat')` 开始一组训练，保存返回的 `sessionId`。使用 `motion({sessionId, eventId, value})` 更新累计次数，再调用 `finish(sessionId)` 结束该组。上述方法均属于 `window.personalTrainer`。
2. 将样例中的 `sessionId` 替换为本组编号，向 `POST /api/pose-report` 发送 UTF-8 JSON。请求头为 `Content-Type: application/json`、`X-Coach: 1` 和 `Authorization: <当前工作台身份会话的 token>`。看板每两秒查询该会话的最新报告。[报告 JSON 样例](examples/pose-report.json)
3. 同页接入视频时调用 `window.personalTrainer.setPoseStream({userId, source, format})`。MJPEG 流使用 `mjpeg`，浏览器能直接播放的视频 URL 使用 `video`。原始 ROS 图像或 RTSP 流须先转换。

<a id="ai-native"></a>

## AI Native 开发记录

开发者通过训练结束页和档案页分别检查同一份报告，发现历史入口漏掉训练建议，再让 AI 按实际操作路径修正。设备侧则通过 S100 终端的计数、播报和超时记录检查训练入口的修改效果。[阅读开发过程与验证记录](docs/ai-native.md)
