# S100 单目推肩训练反馈

项目目录：`/home/s100_shoulder_coach`。

普通 USB 单目摄像头 → S100 官方 YOLOv11 Pose / BPU → COCO-17 二维骨架 → 推肩状态机与规则反馈 → 浏览器实时预览、训练记录。

## 使用

电脑与 S100 网线连接时，在浏览器打开 **http://192.168.127.10:8083**。

1. 固定摄像头、保持水平，正面拍摄一位训练者，尽量完整拍到双手、肩、髋。
2. 点击“开始训练”，双肘弯曲，手腕在肩部附近或上方，保持准备姿势约 0.35 秒。
3. 双手推起到头顶，再控制回到底部，完成一次计数。开始时已经举过头顶不会直接计数。
4. 每帧只选择人体检测置信度最高的目标，绘制其检测框和骨架，并分析其动作。其他检测结果不再导致多人暂停。最高置信度目标的关键点丢失时暂停判断；目标明显切换或较长丢失会取消未完成动作，避免拼接计数。
5. “暂停训练”保留次数并取消未完成动作；“新一组”保留旧文件、创建新记录并暂停。CSV 可通过页面按钮导出。

首次打开只预览，不自动计数。未到顶部就回落的动作单独提示，不计入完整次数。

## 启动和停止

服务仅手动启动，默认不启用开机自启：

```bash
sudo systemctl start s100-shoulder-coach
sudo systemctl status s100-shoulder-coach --no-pager
sudo journalctl -u s100-shoulder-coach -f
sudo systemctl stop s100-shoulder-coach
```

交付时推肩服务保持停止。切换到推肩时先关闭正在采集的深蹲、俯卧撑或原骨架程序，释放摄像头。例如俯卧撑通过服务运行时：

```bash
sudo systemctl stop s100-pushup-coach
sudo systemctl start s100-shoulder-coach
```

如果俯卧撑服务本来未运行，忽略第一条命令的“未加载”提示。不要让两个训练程序同时读取 `/dev/video0`。

前台运行（先停止本项目后台服务）：

```bash
sudo systemctl stop s100-shoulder-coach
cd /home/s100_shoulder_coach
./start.sh
```

`Ctrl+C` 停止。也可 `./start.sh --port 8083 --device /dev/video0`。

摄像头同一时间供一个采集程序使用。原 `s100-pose` 或其他训练程序运行时，请先自行停止对应程序；本项目不会主动结束它们。用 `sudo fuser -v /dev/video0` 查看占用。

在 RDK Studio 代码编辑器中打开 `/home/s100_shoulder_coach`；运行任务“推肩：前台运行”或“推肩：运行分析测试”。

## 文件与依赖

- `app.py`：采集、推理、骨架绘制、HTTP/MJPEG、会话与 CSV。
- `pose_backend.py`：板端官方 YOLOv11 Pose 适配器，输出原图像素 COCO-17 关键点及 sigmoid 置信度。
- `shoulder_analysis.py`：纯 Python 分析状态机，不依赖摄像头、BPU 或 MediaPipe。
- `config.json`：摄像头、模型、端口和可调整规则。
- `index.html`：中文实时界面。
- `tests/test_analysis.py`：完整动作、弯举排除、遮挡、最高置信度目标选择、干扰框排除、目标切换、暂停恢复及幅度测试。
- `reference/`：上游参考源码、MIT 许可证及 SHA-256 来源清单，运行时不加载。
- `data/`：每组 CSV 与配置快照，文件名使用 UTC 时间加随机后缀。服务重启会新建一组，历史文件保留。
- `validation/REPORT.md`：板端实测记录，包含性能和验证范围。

复用了 `/root/s100_pose_demo` 已验证的模型接口和 V4L2/MJPG 采集方式，但运行时不需要访问 `/root`：

```text
官方脚本：/app/pydev_demo/04_pose_sample/01_ultralytics_yolo11_pose/ultralytics_yolo11_pose.py
模型：/opt/hobot/model/s100/basic/yolo11n_pose_nashe_640x640_nv12.hbm
摄像头：/dev/video0
```

运行于板端系统 Python：已有 `hbm_runtime`、OpenCV、NumPy。不需要安装 PyTorch、Ultralytics 或 MediaPipe，也不需要在线 API、额外模型下载或深度相机。不要盲目升级系统 OpenCV/NumPy，以免影响板端 SDK。

## 规则与校准

仅支持正面双臂推肩。每次动作需满足底部准备、头顶顶部、回到底部，并持续确认端点；头顶位置条件用于区分弯举。中断、离开推肩位置、突变目标或长时间信号丢失会取消当前动作。

目标始终按当前帧的人体检测 `score` 选择，不按关键点均值、框大小或检测列表顺序选择；若最高分目标的手臂不可见，不会改用另一个人的骨架。API 中 `people` 保留候选总数，`tracked_people` 为 0 或 1，`target_score` 与 `target_bbox` 对应画面唯一绘制的目标框。检测框交并比低于 0.2 或肩部位置/尺度突变时重置未完成动作，已完成次数保留。

默认阈值只是原型起点，在 `config.json` 的 `analysis` 中修改，重启后生效：

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `keypoint_confidence` | 0.5 | 肩、肘、腕最低置信度 |
| `bottom_min_deg` / `bottom_max_deg` | 60 / 115 | 底部肘部内角区间 |
| `top_min_deg` | 145 | 顶部双肘最低内角 |
| `top_hold_s` | 0.05 | 顶部连续确认时间，15 FPS 下通常两帧即可 |
| `top_wrist_raise_ratio` | 0.25 | 顶部手腕高于同侧肩的最低距离，以躯干尺度为单位 |
| `top_elbow_raise_ratio` | 0 | 顶部肘部达到肩部高度即可 |
| `min_rom_deg` | 65 | 每次双肘活动幅度目标 |
| `asymmetry_deg` | 20 | 持续左右肘角差提示阈值 |
| `trunk_lean_deg` | 12 | 画面内肩髋中心连线倾斜提示，需髋部可见 |
| `up_min_s` / `up_max_s` | 0.6 / 3.5 | 推起阶段时间范围 |
| `down_min_s` / `down_max_s` | 0.8 / 4.0 | 下放阶段时间范围 |
| `max_rep_s` | 20 | 超时取消未完成动作 |

活动幅度使用观察到的肘角最大值减最小值；推起时间从离开底部区间到顶部确认，下放时间从离开顶部区间到回到底部确认，因此是**状态机阶段时间**，不是精确肌肉负荷时间。顶部停留计入总时间，不计入下放时间。二维透视、镜头位置会改变角度，先固定机位再校准。

“符合本次原型规则”只代表规则未触发，不等同于经过教练验证的标准动作。本版本不推断哑铃负重、关节受力、肩胛运动、肩关节内外旋或不可见的前后方向躯干后仰。骨架抖动和个体体型仍会影响结果，尚需真实推肩视频与人工标注评估准确率。

## 测试与接口

```bash
cd /home/s100_shoulder_coach
python3 -m unittest discover -s tests -v
python3 -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8083/health').read().decode())"
```

- `GET /`：页面；`GET /stream.mjpg`：视频流；`GET /frame.jpg`：当前帧。
- `GET /api/status`：状态、阶段、计数、规则、反馈、推理耗时。
- `GET /health`：画面正常返回 200，采集异常/超时返回 503。
- `POST /api/session/start`、`pause`、`reset`：训练控制。
- `GET /api/export`：当前组 CSV，兼容 Excel 的 UTF-8 BOM。

服务提供给当前开发局域网使用，未配置账户认证。视频不自动录制，训练文件只写入统计数据和配置。

## 开源来源

参考 [Moftyexe/pose-estimation-exercise-tracker](https://github.com/Moftyexe/pose-estimation-exercise-tracker) 的双臂活动幅度、对称性、节奏反馈思路；原始参考源码及 MIT 许可证在 `reference/pose-estimation-exercise-tracker/`。本项目针对 COCO-17、遮挡处理和完整循环计数重新实现规则，不执行原始 MediaPipe 程序。

官方姿态脚本由 D-Robotics 提供，保留在系统原路径，使用其 Apache-2.0 许可。模型与 SDK 继续遵循各自条款。本项目新增代码采用 MIT，见 `LICENSE`。
