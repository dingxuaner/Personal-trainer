# S100 侧面深蹲训练助手

摄像头取图和 YOLO11 Pose 推理都在 S100 上执行。浏览器显示实时骨架、中文反馈、已完成次数、达到设定条件次数和待调整次数。

## 直接运行

在 RDK Studio 的 S100 终端中执行，桌面 `sunrise` 用户也可以运行：

```bash
cd /home/sunrise/s100_squat_coach
bash start.sh
```

看到 `Squat coach ready` 后，在电脑浏览器打开：

- <http://192.168.127.10:8081>
- 同一 Wi-Fi 可使用 <http://192.168.0.163:8081>，IP 改变时请替换。
- 在 S100 自己的桌面浏览器中使用 <http://127.0.0.1:8081>。

保持终端运行，按 **Ctrl+C** 停止。摄像头一次只供一个程序使用。脚本会先停止旧的 `s100-pose` 后台服务；如果仍被其他前台摄像头程序占用，请在那个程序的终端按 Ctrl+C。

默认使用 `/dev/video0`、MJPEG 1280×720 和 8081 端口。可传参：

```bash
bash start.sh --device /dev/video0 --port 8081
```

端口/摄像头预检查针对默认配置，自定义配置请自行确认未被占用。

## 在 RDK Studio 看代码

进入“代码编辑器”，选择“文件 → 打开文件夹”，输入：

```text
/home/sunrise/s100_squat_coach
```

首次提示未安装 code-server 时使用“一键安装”。打开项目后可以按 **Ctrl+Shift+B** 运行默认任务。修改代码后 Ctrl+S 保存，在运行终端 Ctrl+C 停止，再重新运行。

主要文件：

| 文件 | 用途 |
|---|---|
| `app.py` | 摄像头循环、骨架绘制和网页服务 |
| `squat_analysis.py` | 侧面关键点选择、角度、平滑、动作阶段、计数和纠错 |
| `target_tracking.py` | 人物置信度过滤、候选确认、单训练者锁定和保守位置关联 |
| `pose_backend.py` | 调用板上官方 YOLO11 Pose，输出 COCO-17 关键点 |
| `config.json` | 可调阈值和持续时间 |
| `index.html` | 中文实时预览页面 |
| `tests/test_squat_analysis.py` | 动作序列、遮挡、多人和错误姿态的逻辑验证 |
| `reference/learnopencv/` | 获取的 LearnOpenCV 深蹲示例原始源码及来源记录 |

官方姿态推理实现仍使用系统原有文件：

```text
/app/pydev_demo/04_pose_sample/01_ultralytics_yolo11_pose/ultralytics_yolo11_pose.py
/opt/hobot/model/s100/basic/yolo11n_pose_nashe_640x640_nv12.hbm
```

不依赖之前 `/root/s100_pose_demo` 里的自建程序，不需要为本项目安装 MediaPipe 或 Streamlit。

## 如何做一次深蹲

1. 首次选择时让训练者全身可见，其他人尽量离开训练区域。摄像头保持水平，身体侧面对着摄像头，尽量接近 90° 侧面。
2. 让肩、髋、膝、脚踝全部入镜并留出边缘空间。
3. 等绿色 `TRAINER` 框锁定，再站直约半秒，看到“准备完成”后再下蹲。
4. 完成下蹲和起身，回到站直姿态并保持片刻，程序结算一次。
5. 网页显示本次结果和最近五次记录；点击“重置本轮计数”重新开始。

没有先站直、训练者消失/长时间遮挡、人物关联不明确或动作超时，不会结算为一次完整动作。摄像头画面和关键点默认不保存到磁盘。

## 置信度过滤与训练者锁定

- 检测器仍可输出多人。默认人物置信度低于 `0.65` 的候选不参与选人、绘图或动作分析。
- 首次选人还要求至少一侧的肩、髋、膝、踝完整可见，关键点置信度均达到 `0.5`。优先选择人物置信度最高的合格候选，连续确认 `0.5` 秒后锁定。
- 锁定后按相邻帧的边框重叠、躯干关键点位移和尺寸连续性跟踪，其他人即使置信度更高也不会仅因此替换训练者。网页显示检测候选、略过数量和训练者置信度；只画训练者的骨架与绿色框。
- 目标置信度下降时略过这一帧，暂停分析；短暂遮挡后只关联原位置附近的候选。人物重叠、匹配不明确时暂停。
- 超过 `1.0` 秒无法关联目标后，保留锁定状态但不自动换人。请点击网页“重新选择训练者”。该按钮取消未完成动作，保留已完成计数；换人时也可点“重置本轮计数”。
- 这是位置和骨架关联，不是人脸识别或外观身份识别；人在同一位置完全交叉替换时，不能保证身份绝对一致。为避免错误计数，遇到关联不明确时优先暂停。

在 `config.json` 中修改：

```json
"person_confidence": 0.65,
"keypoint_confidence": 0.5,
"target_acquire_seconds": 0.5,
"target_match_max_gap_seconds": 1.0
```

误检较多时可将人物阈值提高至 `0.75`，但可能增加漏检。分数是模型置信度，并不表示统计校准后的正确率。修改后重启程序生效。

## 本版判断哪些条件

- 膝关节夹角是“髋—膝—踝”在图像平面中的夹角，站直约 180°，不是 LearnOpenCV 原例的股骨相对竖直角。
- 下蹲后返回站直才计数；未达到设定幅度的尝试会记为“待调整”。
- 躯干倾斜是肩—髋连线与图像竖直方向的夹角。
- 目标幅度默认膝角 ≤100°，站直 ≥160°，开始动作 ≤145°，躯干倾斜上限 50°。深度和倾斜需持续一段时间，降低单帧误检。
- 上述条件是演示的可调判据，不是适用于所有体型和深蹲变式的统一标准。按你的动作要求和教练标注校准 `config.json`，保存后重启生效。
- 当前不判断膝盖内扣、脚跟离地、足尖方向或脊柱曲度，也不把“膝盖超过脚尖”和“深蹲过深”直接作为错误。
- 视角检测只是二维肩宽比例启发式；固定机位和全身可见仍然必要，不能替代相机标定。

## 参考来源和获取方式

上游仓库：<https://github.com/spmallick/learnopencv>

示例目录：<https://github.com/spmallick/learnopencv/tree/master/AI-Fitness-Trainer-Using-MediaPipe-Analyzing-Squats>

直接 Git 克隆超时，因此通过 GitHub API 按固定提交获取了所需深蹲子目录中的 11 个源码、依赖及说明文件。没有下载上游演示视频，也没有复制庞大仓库的其他示例；本地参考目录不是完整 Git 克隆。

版本与文件 Git blob SHA 记录在 `reference/learnopencv/SOURCE.json`；本次固定提交为 `541a1fbd66422de38629e8b42f074fed327e245d`。

`reference/` 保留原始文件。可运行的 S100 版本是独立编写的 17 点适配实现，参考了“角度分析＋动作阶段”的方法，阈值定义不与原示例混用，原 MediaPipe 示例不能直接替换成 YOLO 输入运行。

## 检查与后台运行

测试动作逻辑：

```bash
python3 -m unittest discover -s tests -v
```

如需长期后台运行，可先停止前台程序，再安装目录中的服务：

```bash
sudo cp s100-squat-coach.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl start s100-squat-coach
```

停止后台：`sudo systemctl stop s100-squat-coach`。

看后台日志：`sudo journalctl -u s100-squat-coach -f`。

服务未配置开机自动启动。
