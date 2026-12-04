# EGO-4B AprilTag 使用指南

## 共用定位码，左奇右偶的专属码

主流程使用 **AprilTag `tag36h11`**，左右每只夹爪各贴四枚码，**检测边长均为 32 mm**。从黑色外框外缘量边长，外围白边不计入。`0 1 2` 是共用定位码，第四枚是全局唯一的专属码，左爪用奇数，右爪用偶数。

| 套件 | 共用定位码 | 左爪专属码 | 右爪专属码 |
|---|---|---:|---:|
| 第 1 套 | `0 1 2` | `3` | `4` |
| 第 2 套 | `0 1 2` | `5` | `6` |
| 第 3 套 | `0 1 2` | `7` | `8` |

### 运行共用码双爪

在项目根目录运行。把 `recordings/shared_grippers.mcap` 换成实际录制目录或带标定的 MCAP。下面使用第 1 套，**左爪以本侧 `ID 2` 为参考，右爪以本侧 `ID 0` 为参考**。换套件时，在两组 ID 中填各自实际贴的专属码。新电脑先完成[安装与编译](docs/EGO_COMMANDS.md#首次使用安装与检查)和 [CUDA 后端编译](docs/EGO_COMMANDS.md#启用-nvidia-gpu仅首次编译)。

```bash
/usr/bin/python3 scripts/run_ego_apriltag.py recordings/shared_grippers.mcap \
  --family tag36h11 --device cuda --shared-gripper-tags \
  --left-tag-ids 0 1 2 3 --right-tag-ids 0 1 2 4 \
  --left-tagsize 0.032 --right-tagsize 0.032 \
  --left-reference 2 --right-reference 0 \
  --recovery on --max-gap-frames 3 --trail-seconds 1.5 \
  --output outputs/shared_grippers
```

### 技术路线

1. **确认身份，标定码间外参。** 用专属码识别左右爪，再从专属码和本侧定位码的清晰共视帧估计固定变换。每枚定位码至少需要 3 个有效共视帧。每段录像每侧对应一只固定夹爪，采集时让左右爪各自独立动一段，有利于区分两套同 ID 的码。
2. **四目关联，逐帧求姿。** 以 `cam_0` 时间戳同步四路鱼眼图像，按 KB 标定投影。从有专属码的帧向前、向后分配共用码，再用当帧属于各爪的多目角点联合求各自位姿。
3. **复核跳变，输出结果。** 滤波前用当帧多目角点复核孤立的单目翻转。合格的短缺口可插值，归属有歧义且缺少可靠位姿的帧保留 `lost`。`summary.json` 的 `monocular_refit_frames` 和 `monocular_rejected_frames` 记录复核结果。

`outputs/shared_grippers/tracking_preview.mp4` 在同一个视频里展示左右爪、专属码和参考码。`left/`、`right/` 内各有 `global_poses.csv`、`global_poses.npz` 和 `tag_alignment.json`。位姿表达在 `cam_0` 坐标系下，平移单位为米。

## 录制输入与相机标定

用 EGOViewer 录好四路相机视频，保留完整录制目录。

录制目录里应能找到 `meta_*.json`。命令要指向这一层，不能指向里面的 `part0001/`，也不能填之前生成的结果目录。

支持四路 MP4 配时间戳 CSV、EGOViewer 录制目录中的 H.264 MCAP，以及带内嵌标定的 Taccap 单文件 MCAP。对于 Taccap，直接把 `recordings/EP-1795759215419-0001.mcap` 这样的路径作为第一个参数。

EGOViewer 录制目录若声明设备为 EGO-4B、视频为 1600×1200，而对应 YAML 标定为 1920×1200，脚本会按该摄像模式的横向中心裁剪换算内参。左右各裁 160 像素，因此 `cx` 减 160，`fx`、`fy`、`cy`、KB 畸变系数和相机间外参沿用 YAML。换算在读取时完成，录制文件可直接使用。

- `/camera/ego/camN/h264` 使用 `calibration_id` 对应附件 `calib_result_cam.yaml` 中各路相机的内参、畸变和外参。
- `/camera/head/<位置>/video` 使用同一路 `/calibration` 话题的分辨率、内参和 KB 畸变。四路相机间外参来自附件 `calib_result_cam.yaml`。例如 `EP-1795759215419-0001` 的附件标定为 1920×1200，而视频和标定话题为中心裁剪后的 1600×1200。

两种 MCAP 输入都使用消息里的原始采集时间戳。程序用 FFmpeg 临时封装四路 H.264 视频供跟踪、恢复和预览使用，以 `cam_0` 为时间基准。

```bash
cd /home/zdh/apriltag
```

### 先确认标签和边长

手上的码家族和 ID 不明确时，可以先用查码命令。照片会输出家族、ID 和四条像素边长。标注图画出检测器的四个角点，可据此用尺或卡尺量实际检测边。不同家族的检测边界见[标签尺寸示意](tag_family_examples/README.md#tagsize-怎么量)。

```bash
/usr/bin/python3 scripts/inspect_ego_apriltag.py tag_photo.jpg --output outputs/tag_photo_check
```

要自动测出毫米边长，拍一小段 EGO-4B 录像，让至少两路相机在同一时刻清楚看到同一枚码。程序使用标定后的鱼眼射线三角测量，默认均匀抽取 24 帧，每个 ID 至少需要 3 个通过检查的多目样本。每次可测多个不同的 `(家族, ID)`，每个组合应只对应一枚实物码。重复 ID 或测量不稳定时，程序会在结果中标明原因。

```bash
/usr/bin/python3 scripts/inspect_ego_apriltag.py recordings/tag_size_check --output outputs/tag_size_check
```

录像参数也可以直接传带标定的 Taccap `.mcap`。默认使用 CPU 查找仓库支持的 9 个 AprilTag 家族，可用 `--families` 限定范围，用 `--max-frames` 调整录像抽样数。终端显示家族、ID、检测边长和以米为单位的 `--tagsize`。缺少可靠支持的解码会标为待复核候选。设了 `--output` 时会额外保存 `preview.jpg` 和 `summary.json`。

## 单夹爪跟踪

### 运行完整处理命令

单夹爪示例使用同一刚体上的四枚 30 mm `tag36h11`，以 `ID 0` 为参考标签。

```bash
/usr/bin/python3 scripts/run_ego_apriltag.py \
  recordings/EGO-4B_AZLCA610091_20261119_181247 \
  --family tag36h11 \
  --tag-ids 0 1 2 3 \
  --tagsize 0.030 \
  --reference 0 \
  --device cuda \
  --flow-max-frames 15 \
  --no-filter \
  --max-sync-us 1000 \
  --max-reprojection 2.5 \
  --alignment-max-translation 0.010 \
  --alignment-max-rotation 10 \
  --recovery on \
  --max-gap-frames 3 \
  --trail-seconds 1.5
```

这条命令使用 `--no-filter` 导出未滤波位姿。需要自适应平滑时，将它替换为 `--cutoff 4`。

处理 30 mm 录像 `181120` 时，可直接复制[多相机丢帧恢复命令](#30-mm-录像-181120-的丢帧恢复命令)。

命令中明确指定标签和计算后端，换录制时逐项核对：

| 命令中的内容 | 含义 | 怎么改 |
|---|---|---|
| `recordings/EGO-4B_AZLCA610091_20261119_181247` | 原始录制路径 | 换成自己的录制目录；也可以使用完整路径 |
| `--family tag36h11` | 标签家族 | 填实际使用的标签家族 |
| `--tag-ids 0 1 2 3` | 需要跟踪的标签 ID | 写出目标物体上的所有标签 ID |
| `--tagsize 0.030` | 标签边长，单位为米 | 20 mm 填 `0.020`，30 mm 填 `0.030` |
| `--reference 0` | 以 ID 0 的中心和坐标轴为物体参考 | 以 ID 1 为参考时改成 `--reference 1` |
| `--device cuda` | 用 NVIDIA GPU 加速全图标签检测 | 使用 CPU 时明确改成 `--device cpu` |

**标签家族和 ID 列表必须显式填写，程序不会自动选择。** 上面的命令跟踪 `tag36h11` 的 ID 0、1、2、3。参考 ID 必须属于这份列表；改参考 ID 不会减少跟踪的标签数量。

一键命令以显式填写的 `--reference` 为准，`--tag-ids` 的顺序不会覆盖它。以 ID 1 为参考时，把 `--reference 0` 改成 `--reference 1` 即可。

优化配置也直接写在同一条命令中，修改对应数值即可：

| 命令中的配置 | 含义 | 怎么改 |
|---|---|---|
| `--flow-max-frames 15` | 未重新解码时最多续跟踪 15 帧 | `0` 关闭主跟踪光流；增大可能增加漂移 |
| `--cutoff 4` | 自适应平滑的最低截止频率，单位 Hz | 调小主要增强低速平滑，也会增加延迟；同时用于主跟踪和恢复结果 |
| `--no-filter` | 跳过主跟踪和恢复阶段的位姿滤波 | `filtered_*` 字段沿用 `raw_*` 位姿，默认输出目录增加 `_no_filter` 后缀 |
| `--max-sync-us 1000` | 跨相机观测匹配允许的最大时间差，单位微秒 | 必须与实际相机同步情况相符 |
| `--max-reprojection 2.5` | 重投影误差门限，单位像素 | 调小检查更严格，也可能增加丢帧；同时用于主跟踪和恢复 |
| `--alignment-max-translation 0.010` | 码间位置一致性门限，单位米；这里为 10 mm | 需要更严格时可收紧，可能使部分码无法标定 |
| `--alignment-max-rotation 10` | 码间朝向一致性门限，单位度 | 需要更严格时可收紧 |
| `--recovery on` | 执行离线重检和双向光流恢复 | 改成 `off` 时只跟踪并生成视频 |
| `--max-gap-frames 3` | 恢复阶段最多插值补 3 帧 | 改为 `0` 表示不插值，仍执行视觉恢复；仅在恢复开启时有效 |
| `--trail-seconds 1.5` | 视频中显示参考 ID 最近 1.5 秒的轨迹拖影 | `0` 关闭拖影；改参考 ID 时拖影随之更换 |

背景同码筛选和多相机拟合属于主跟踪流程，使用上面的误差门限检查观测。本次实际使用的参数会保存到结果目录的 `run_settings.json`。

上面的命令明确启用了恢复，程序按顺序自动完成：

| 终端进度 | 自动处理的内容 |
|---|---|
| `1/3 跟踪标签并计算码间外参` | 筛选背景同码、多相机拟合、异常观测剔除和码间标定 |
| `2/3 恢复短暂丢帧` | 重新检测、双向光流恢复，并尝试插值补齐符合条件的短缺口 |
| `3/3 生成预览视频` | 用最终位姿生成四相机预览视频 |

等待终端显示“完成”后再查看结果。**不需要再分别运行跟踪、恢复和渲染脚本。**

`--device cuda` 加速主跟踪与离线恢复中的全图阈值、连通域和四边形查找。码字解码、边缘细化、局部鱼眼重检、OpenCV 光流、KB 多相机位姿拟合和视频生成仍在 CPU 上执行。保留原始分辨率的重叠分块检测用于减少小标签漏检，仍保留同 ID 的多个候选。当前 CUDA 后端支持 `tag36h11` 和 `tagStandard41h12`。其他家族使用 `--device cpu`。

终端会明确显示后端，并持续输出相机帧进度、位姿求解和候选筛选进度；详细记录保存到 `processing.log`。CUDA 不可用时会报错，不会静默切回 CPU。未填写 `--device` 的旧命令仍使用 CPU。

### 查看视频、外参和位姿

结束时终端会直接打印“视频”“外参”“位姿”的完整路径。上面的命令对应结果目录为：

```text
outputs/EGO-4B_AZLCA610091_20261119_181247_30mm_ref0_cuda_no_filter/
```

| 先后顺序 | 文件 | 用途 |
|---|---|---|
| 先看视频 | `tracking_preview.mp4` | 确认框线和坐标轴跟随手持物体，背景同码没有被当成目标 |
| 再看外参 | `tag_alignment.json` | 查看各标签到所选参考标签的固定变换和标定质量 |
| 需要导出数据时 | `global_poses.csv` / `global_poses.npz` | 每帧的位置、朝向和跟踪状态 |
| 需要看变化趋势时 | `trajectory.png` / `orientation.png` | 位置和朝向曲线 |
| 需要核对本次配置时 | `run_settings.json` | 实际采用的标签、优化和恢复参数 |

外参文件中的 `reference_tag_id` 表示所选参考 ID，`T_reference_tag` 保存各码到它的固定变换。统一位姿仍表达在头环的 `cam_0` 相机坐标系中，位置单位为米。

本例显式设置最多插值补 3 帧，且两端有效位姿间隔还须不超过 0.15 秒。插值是估计值，视频显示 `ESTIMATED`，数据标为 `interpolated`；长缺口保留为 `lost`。无法可靠标定的 ID 会被列出，不参与融合。

CUDA 结果目录自动加 `_cuda`，保留之前的 CPU 结果；CPU 目录没有这个后缀。再次运行相同录制、尺寸、参考 ID、后端和滤波配置会更新同一目录。使用 `--output` 时以指定路径为准。

## 左右夹爪使用独立 ID

每只夹爪贴四个相对固定、检测边长相同的码。两边使用同一家族，检测边长可以分别指定。例如左爪贴 `0 1 2 3`，右爪贴 `4 5 6 7`。

录制时先让每只夹爪的参考码与本侧其他码有足够的清晰共视。用 `--left-reference` 和 `--right-reference` 分别选择参考码，每侧的参考 ID 必须在本侧的列表里。省略某侧参数时，默认使用该侧列表的第一个 ID。下面以 30 mm 的 `tag36h11` 为例，将录制路径和检测边长换成实测值。

```bash
/usr/bin/python3 scripts/run_ego_apriltag.py recordings/dual_gripper_recording \
  --family tag36h11 --tagsize 0.030 --device cuda \
  --left-tag-ids 0 1 2 3 --right-tag-ids 4 5 6 7 \
  --left-reference 0 --right-reference 4 \
  --recovery on --max-gap-frames 3 --trail-seconds 1.5 \
  --output outputs/dual_grippers
```

如果左爪检测边长为 30 mm、右爪为 20 mm，把 `--tagsize 0.030` 替换为 `--left-tagsize 0.030 --right-tagsize 0.020`。两个值的单位都是米。每侧用自己的尺寸标定码间外参、求解位姿、恢复丢帧和绘制预览。

主跟踪对每路原图只做一次全图检测，随后按 ID 分组，各自估计码间外参、位姿并恢复缺口。左右各自的 `global_poses.csv`、`global_poses.npz` 和 `tag_alignment.json` 分别位于 `left/` 和 `right/`，恢复前的结果位于 `tracking/left/` 和 `tracking/right/`。

双爪预览位于 `outputs/dual_grippers/tracking_preview.mp4`。每路相机的同一幅画面叠加左右爪的标记和状态，左爪用青色，右爪用洋红色。已有两侧位姿时，可直接生成合并预览。

```bash
/usr/bin/python3 scripts/render_ego_recovery.py outputs/dual_grippers \
  --dual-grippers --trail-seconds 1.5
```

两侧位姿使用同一组 `cam_0` 时间戳，分别表示左、右参考码在 `cam_0` 下的位姿，平移单位为米。某侧的参考码无法定位或标定时，该侧输出 `lost`，另一侧继续跟踪。如果需要夹爪尖端或机器人 TCP 的位姿，还需要标定它到该侧参考码的固定变换。

## 20 mm 录像 185124（tagStandard41h12）

这段录像的四个标签为 ID 0、1、2、3。四路鱼眼图像三角测量得到的检测边长中位数为 20.28 mm，命令采用 20 mm。实物复核时，量图中两个相邻检测角点之间的距离，外侧编码格和纸张白边不计入。[检测边长示意图](tag_family_examples/apriltag/tagStandard41h12/tagsize_id_0000.png)

```bash
/usr/bin/python3 scripts/run_ego_apriltag.py \
  recordings/EGO-4B_AZLCA610091_20261120_185124 \
  --family tagStandard41h12 --tag-ids 0 1 2 3 --tagsize 0.020 --reference 0 \
  --device cuda --flow-max-frames 15 --no-filter \
  --max-sync-us 1000 --max-reprojection 2.5 \
  --alignment-max-translation 0.010 --alignment-max-rotation 10 \
  --recovery on --max-gap-frames 3 --trail-seconds 1.5
```

如果本机装过旧版 CUDA 检测库，更新代码后运行一次 `bash scripts/setup_ego_cuda.sh`。这条命令使用常规重检和双向光流恢复。`--pattern-recovery` 仅适用于 `tag36h11`。

## 30 mm 录像 181120 的丢帧恢复命令

在项目根目录执行。以下命令处理整段录像，在鱼眼原图上重读码格，再用多相机图像跟踪补齐短缺口。

```bash
/usr/bin/python3 scripts/run_ego_apriltag.py \
  recordings/EGO-4B_AZLCA610091_20261119_181120 \
  --family tag36h11 --tag-ids 0 1 2 3 --tagsize 0.030 --reference 0 \
  --device cuda --flow-max-frames 15 --cutoff 4 \
  --max-sync-us 1000 --max-reprojection 2.5 \
  --alignment-max-translation 0.010 --alignment-max-rotation 10 \
  --recovery on --pattern-recovery --patch-recovery \
  --max-gap-frames 3 --trail-seconds 1.5
```

本次复用了第一次跟踪生成的 `tracking/` 和码间外参。已有同一份跟踪结果时，可以只跑恢复和视频渲染。

```bash
base_dir=outputs/EGO-4B_AZLCA610091_20261119_181120_30mm_ref0_cuda
result_dir="${base_dir}_patch_pattern"
/usr/bin/python3 scripts/recover_ego_apriltag.py "${base_dir}/tracking" \
  --output "$result_dir" --device cuda --max-sync-us 1000 --max-reprojection 2.5 \
  --cutoff 4 --max-gap-frames 3 --pattern-recovery --patch-recovery && \
/usr/bin/python3 scripts/render_ego_recovery.py "$result_dir" --trail-seconds 1.5
```

该录像本次处理共 1971 帧，其中 1938 帧有视觉依据，12 帧为插值，21 帧为 `lost`。结果位于 `outputs/EGO-4B_AZLCA610091_20261119_181120_30mm_ref0_cuda_patch_pattern/`。

同段 Nokov 动捕提供了 1679 帧可对齐的速度。以 ID 0 中心相对 `cam_0` 的线速度计，低于 0.46 m/s 时丢失 2/1485 帧，达到或超过 0.46 m/s 时丢失 19/194 帧。这个值是该录像的经验预警线。结果目录中的 `nokov_motion/frame_motion.json` 保存逐帧线速度、角速度和出现方向性拖影的相机。

## 已经处理完成：只给视频加拖影

已有位姿时，直接执行下面这条命令，读取原始视频重新渲染，不重复检测或求解位姿：

```bash
/usr/bin/python3 scripts/render_ego_recovery.py \
  outputs/EGO-4B_AZLCA610091_20261119_181247_30mm_ref0_cuda_no_filter \
  --trail-seconds 1.5 \
  --output outputs/EGO-4B_AZLCA610091_20261119_181247_30mm_ref0_cuda_no_filter/with_trail
```

完成后查看 `with_trail/tracking_preview.mp4`，原来的预览视频保留。`with_trail/reference_trail.csv` 保存各帧轨迹点和状态。

拖影显示**所选参考 ID 的中心在头环 `cam_0` 坐标系中的运动历史**，再按相机外参投影到四路画面。它包含物体与头环的相对运动。使用当前未平滑位姿与视频坐标轴对齐；越旧的线段越淡，青色表示视觉位姿，橙色表示包含插值的线段，丢失处断开。

## 检查外参是否稳定

```bash
/usr/bin/python3 scripts/check_ego_alignment.py \
  outputs/EGO-4B_AZLCA610091_20261119_181247_30mm_ref0_cuda_no_filter
```

检查报告保存为 `alignment_quality.json`，统计各标签相对参考 ID 的位置、朝向偏差，以及前后半段估计的差异。检查仅使用两个标签均有至少两路相机支持的解码位姿，排除纯光流和插值帧。

这些是同一录制内的一致性指标，且观测已经经过该布局筛选，存在选择偏差，不能当作绝对精度或独立验证误差。跟踪覆盖率表示有多少帧可以输出位姿；判断毫米级准确度还需要独立实测尺寸或外部定位真值。

## 常用操作，按需要选

下面是对第 2 步命令的调整，不是后续必做步骤：

| 需要什么 | 怎么做 |
|---|---|
| 先试跑一小段，确认设置正确 | 在命令末尾加 `--max-frames 120 --output outputs/ego_check`，结果单独保存在 `outputs/ego_check/`；确认后用第 2 步原命令处理完整录制 |
| 只保留视觉恢复，不插值补帧 | 将 `--max-gap-frames 3` 改为 `--max-gap-frames 0`，保留 `--recovery on` |
| 快速运动导致标签模糊时再尝试恢复 | 在 `--recovery on` 下加 `--patch-recovery`。程序从附近已解码的标签跟踪图像块，通过多相机检查的新增位姿在 CSV 中标为 `flow_only / patch_flow`。默认结果目录加 `_patch` 后缀 |
| 用已知码间外参找回缺帧里的可读码格 | 加 `--pattern-recovery`，可和 `--patch-recovery` 同用。程序在同步鱼眼原图中重新读取 `tag36h11` 的 36 个码格，通过至少两路相机的重投影检查后标为 `measured / pattern_redetected`。逐相机的 ID、码字误差和角点保存在 `summary.json` 的 `pattern_redetections`。需要 OpenCV 的 `aruco` 模块，默认结果目录加 `_pattern` 后缀 |
| 已经检测过，只调整位姿或优化参数 | 在相同输出目录下加 `--reuse-detections`，省去重新检测；录制、家族、ID、处理帧数、光流帧数、计算后端和缓存版本须匹配 |

其他标签 ID、指定结果目录和常见报错，见[安装与可选设置](docs/EGO_COMMANDS.md)。需要了解算法或坐标变换时，再看[技术说明](docs/EGO_MULTICAM.md)。
