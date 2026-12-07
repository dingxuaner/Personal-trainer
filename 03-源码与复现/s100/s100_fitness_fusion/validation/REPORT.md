# S100 RGB 动作分析验证报告（2026-12-06）

已回放 12 段公开源视频及 4 个方向/裁剪变体。修改前保存在 `baseline_20261206/`，修改候选保存在 `candidate/`。关键点由 S100 BPU 从真实视频提取，按视频时间戳回放，不使用处理机器的运行速度代替动作时间。

## 计数回归

人工核对的 10 个场景，旧版计数一致 3/10，新版 10/10。另有 49 项代码逻辑测试通过。**这是调试用回归结果，不是独立测试集准确率，也不是动作规范判断准确率。**

| 场景 | 标注次数 | 旧版 | 新版 |
|---|---:|---:|---:|
| 正面推肩（方向校正） | 3 | 0 | 3 |
| 半身推肩（同源裁剪） | 3 | 0 | 3 |
| 背面推肩（方向校正） | 3 | 2 | 3 |
| 侧面深蹲 | 4 | 3 | 4 |
| 侧面俯卧撑 41.3–47.5 秒 | 2 | 1 | 2 |
| 不完整俯卧撑 132–141 秒 | 0 | 0 | 0 |
| 仰卧起坐负样本 | 0 | 0 | 0 |
| 行走负样本 | 0 | 1 | 0 |
| 弯举负样本 | 0 | 2 | 0 |
| 平板支撑及塌腰/撅臀负样本 | 0 | 0 | 0 |

标注口径：推肩完整底部→顶部→底部；深蹲完整站立→下蹲→站立；俯卧撑完整上撑→下放→上撑。片段开始或结尾不完整动作不计。半身推肩来自同一个正面视频，不是独立受试者。

## 修复内容

- 推肩识别和分析共用 `observe_press`：只要求双肩、双肘、双腕可用，髋部不再是识别入口的硬条件。髋部在画外时不评价躯干倾斜。
- 推肩准备确认期间保留已观察到的准备姿态，防止短片开始的一次动作被吞掉；计时从离开底部开始，避免把上升后半段当成整个推起。
- 推肩双臂顶点有小幅估计误差时，采用双臂平均角和最低角联合门槛。
- 水平姿态不再退回深蹲判断；未知姿态立即显示等待识别，不沿用先前的深蹲标签。
- 俯卧撑允许近地面时肩腕投影略有误差；过短周期不计数，减少关键点尖峰形成假动作。
- 深蹲增加髋部实际下移与膝角变化的双重证据，行走和弯举造成的小幅波动不计为深蹲。
- 关键点不稳定造成的幅度无法确认、手臂几何变化过大，归入“待复核”，与真正待调整分开。

## 姿态评价与失败范围

**不能宣称现在已经能准确评定所有标准/不标准动作。** 在侧面俯卧撑教学视频中，最低位置的姿态模型有明显抖动，部分已计数动作只能给出待复核。姿态正确性没有获得教练逐次标注，不能由计数通过率替代。

- 当前可靠使用前提：深蹲和俯卧撑采用侧拍，全身关键点可见；推肩正拍、双臂可见。
- 正面深蹲和有器械遮挡的正面杠铃深蹲仍未可靠计数；保留在全量回放结果中。
- 小尺寸肌肉动画/阿诺德推举中的肘部估计不可靠；不能作为本模型支持的真实人体动作。
- 深色侧面杠铃片前平举不属于本程序的正面推肩支持范围。
- 原始横倒视频需要先校正方向；程序没有自动旋转摄像头画面。
- 17 点骨架不能评估肩胛运动、脊柱曲度、脚跟离地、手腕姿势等细节。教学视频的红叉可能针对这些未覆盖细节，不能据此要求现有规则识别所有错误。

## 全量回放（包含失败样例）

| 文件/变体 | 深蹲次数 | 俯卧撑次数 | 推肩次数 |
|---|---:|---:|---:|
| negative_curl_demo | 0 | 0 | 0 |
| negative_situp | 0 | 0 | 0 |
| negative_walk | 0 | 0 | 0 |
| plank_form_demo | 0 | 0 | 0 |
| press_back | 0 | 0 | 0 |
| press_back_upright | 0 | 0 | 3 |
| press_demo | 0 | 0 | 0 |
| press_demo_zoom | 0 | 0 | 0 |
| press_extra | 0 | 0 | 0 |
| press_front | 0 | 0 | 0 |
| press_front_upright | 0 | 0 | 3 |
| press_halfbody | 0 | 0 | 3 |
| pushup_side | 0 | 16 | 0 |
| squat_correction_demo | 0 | 0 | 0 |
| squat_gym | 0 | 0 | 0 |
| squat_side | 4 | 0 | 0 |

## 来源与复现

源文件链接、Git blob 校验和、SHA256 保存在 `video_sources.json`。下载只用于本地验证，未将源视频重新发布。教学视频中有作者文字、标记或水印，测试报告没有把它们当成无偏专业标签。

```bash
cd /home/sunrise/s100/s100_fitness_fusion
python3 -m unittest discover -s tests -v
python3 validation/evaluate_poses.py --project . --tag current
python3 validation/run_regression.py --project . --tag current
```

文件：`reports/final.json` 保存全部回放统计；`reports/final_annotated.json` 保存标注片段结果；`poses/*.jsonl.gz` 保存真实 BPU 骨架；`sheets/` 为人工检查用联系表。

- `pushup_side`：https://raw.githubusercontent.com/thillai-c/AI-Fitness-trainer/HEAD/Exercise_videos/push-up.mp4
- `squat_side`：https://raw.githubusercontent.com/thillai-c/AI-Fitness-trainer/HEAD/Exercise_videos/squat.mp4
- `negative_situp`：https://raw.githubusercontent.com/thillai-c/AI-Fitness-trainer/HEAD/Exercise_videos/sit-up.mp4
- `negative_walk`：https://raw.githubusercontent.com/thillai-c/AI-Fitness-trainer/HEAD/Exercise_videos/walk.mp4
- `squat_correction_demo`：https://raw.githubusercontent.com/NgoQuocBao1010/Exercise-Correction/HEAD/demo/squat_demo.mp4
- `plank_form_demo`：https://raw.githubusercontent.com/NgoQuocBao1010/Exercise-Correction/HEAD/demo/plank_demo.mp4
- `negative_curl_demo`：https://raw.githubusercontent.com/NgoQuocBao1010/Exercise-Correction/HEAD/demo/bc_demo.mp4
- `squat_gym`：https://raw.githubusercontent.com/PSLeon24/AI_Exercise_Pose_Feedback/HEAD/resources/videos/squat_min.mp4
- `press_front`：https://raw.githubusercontent.com/NewHorizons123/Shoulder-Press-Exercise-Analysis-using-OpenCV-and-MediaPipe/HEAD/Front.mp4
- `press_back`：https://raw.githubusercontent.com/NewHorizons123/Shoulder-Press-Exercise-Analysis-using-OpenCV-and-MediaPipe/HEAD/Back.mp4
- `press_demo`：https://raw.githubusercontent.com/NewHorizons123/Shoulder-Press-Exercise-Analysis-using-OpenCV-and-MediaPipe/HEAD/Shoulder_Press.mp4
- `press_extra`：https://raw.githubusercontent.com/NewHorizons123/Shoulder-Press-Exercise-Analysis-using-OpenCV-and-MediaPipe/HEAD/vedio_14.mp4
