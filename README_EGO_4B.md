# EGO-4B AprilTag 使用指南

## 共用定位码，左奇右偶的专属码

主流程使用 **AprilTag `tag36h11`**，左右每只夹爪各贴四枚码，**检测边长均为 32 mm**。从黑色外框外缘量边长，外围白边不计入。不同套件的左爪共用定位码 `0 1 2`，右爪共用定位码 `3 4 5`。每侧另外贴一枚全局唯一的专属码，左奇右偶。

| 12 月 7 日录像 | 定位码 | 专属码 | 输出参考码 |
|---|---|---:|---:|
| 左爪 | `0 1 2` | `7` | `2` |
| 右爪 | `3 4 5` | `8` | `3` |

### 运行共用码双爪

这是 32 mm 双爪的默认指令，在项目根目录运行。换录像时替换输入路径和输出目录。换套件时，在两组 ID 中填各自实际贴的专属码。旧套件左右都使用 `0 1 2` 的录像也可使用同一开关，按实际贴码填写两侧的 ID 和参考码。新电脑先完成[安装与编译](docs/EGO_COMMANDS.md#首次使用安装与检查)和 [CUDA 后端编译](docs/EGO_COMMANDS.md#启用-nvidia-gpu仅首次编译)。

```bash
/usr/bin/python3 scripts/run_ego_apriltag.py recordings/20261207/EP-1796629781880-0003.mcap \
  --family tag36h11 --device cuda --shared-gripper-tags \
  --left-tag-ids 0 1 2 7 --right-tag-ids 3 4 5 8 \
  --left-tagsize 0.032 --right-tagsize 0.032 \
  --left-reference 2 --right-reference 3 \
  --recovery on --max-gap-frames 3 --trail-seconds 1.5 \
  --output outputs/EP-1796629781880-0003
```

**高速断轨恢复默认开启。** 上方命令无需增加参数。仅在 `--shared-gripper-tags`、`--recovery on`、两侧均为 32 mm 的 `tag36h11` 且左右 ID 不重叠时自动启用四目多帧直接法。要复现上一版，追加 `--no-direct-window` 并另选 `--output` 目录。可在 `run_settings.json` 查看 `direct_window`。

直接法只处理原流程结束后仍为 `lost` 的区间。保留已有的测量、恢复和插值结果。两端必须有视觉位姿，不跨越身份冲突或异常时间间隔，连续缺失最多 12 帧，端点相距不超过 450 ms。若要只看视觉效果，可加 `--no-interpolation`。默认插值上限仍为 3 帧。

每个窗口从前后端点估计搜索区域，在鱼眼原图中匹配运动模糊的码面，并联合优化多个时刻的位姿。使用实测曝光时长，缺少曝光记录时从图像选择拖影长度。每帧至少三路相机参与，至少两枚不同的码各有两路支持。核对码字和朝向后，从当前帧逐一移除一路相机或一枚码的约束，在线性化窗口中复算，检查位姿变化和留出图像。复核不通过时保留缺失。视频标记为 `DIRECT`，CSV 和 NPZ 记录 `status=flow_only`、`pose_source=direct_window`。单侧 `summary.json` 的 `direct_windows` 包含导引帧、码面相关性、留出复核结果、曝光时长和模板拖影长度。此处的像素长度是归一化模板尺度，非原图像素。没有解码角点的帧不提供重投影 RMS。

上面的 32 mm 配置使用 `--recovery on` 后，程序自动运行码格重读、双向运动与曝光恢复、拖影匹配和多目复核，再生成最终轨迹和视频。有曝光记录时使用该帧的曝光时长。先用当帧多目图像求姿，需要时再用连续五帧拟合运动，并用留出的相机和中间帧复核。只有设备序列号和相机模型都匹配才使用随仓库保存的外参微调量，其他录像直接用自身标定做多目复核。

默认 32 mm 双爪流程还会在左右 ID 不重叠时复核短基线造成的码间深度偏差。候选值写入 `tag_alignment.json` 的 `layout_refinement`，默认保留原跟踪轨迹。查看[异常原因、五段数据对比与试用方法](docs/EGO_4B_LAYOUT_DEPTH.md)。

`--max-gap-frames 3` 只限制插值长度。程序先在当帧四路原图上恢复位姿，较长的缺口也逐帧尝试。相机间视差太小但能看到多个不同朝向的码面时，可用已标定的码间位置和朝向求初始位姿，再留出一路相机重算并核对该路图像。需要校正局部角点偏差时，缺口前后的多目观测须分别支持同一个结果。这两类位姿在视频中显示为 `MULTIVIEW`。

当一个码面只能从前后某一个方向跟踪时，程序还会尝试用双向跟踪或当帧解码的码面求姿。至少需要三路相机和两枚码，并通过逐相机留出复核。单向观测用于检查四角形状与整体偏移，当帧原始解码也必须支持结果。通过的帧记为 `face_consensus_multiview`，视频显示 `MULTIVIEW`。

对于仍然缺失或只靠一枚码求姿的帧，默认流程还会检查夹爪上不同码面的纹理。它从缺口两端的多码观测出发，沿原图双向跟踪码内特征，并用另一端检查每条轨迹。拖影较重时，还会拟合不同方向、长度的曝光模板，用码字内部图案验证 ID。两种恢复都至少需要三路同步相机和两枚码，并分别留出相机和码面复算。普通单码角度修正保留原始与滤波轨迹各自的参考点位置。对疑似整个位姿翻转的帧，只有当帧多码观测也支持新位置时才一并更正位置。

视频中的 `TEXTURE` 和 `BLUR FIT` 分别表示双向纹理跟踪和曝光模板拟合。CSV 中对应的 `pose_source` 为 `multiview_texture_flow` 和 `multiview_blur_fit`。各帧的导引端点、图像来源和留出复算结果在单侧 `summary.json` 的 `texture_tracks` 中。`orientation_only` 为真表示该帧只修正了旋转。纯亮度拟合没有独立解码角点时，`source_rms_px` 留空或为 NaN，可查看 `min_pattern_correlation` 和 `holdouts_mm_deg_px`。

常规视觉恢复后，只有两端有真实视觉位姿、前后速度及旋转一致且连续缺失不超过上限，才插值并在视频中标为 `ESTIMATED`。后续多帧直接法复核后仍缺失的帧标为 `LOST`。完整视频是 `输出目录/tracking_preview.mp4`，两侧轨迹在 `left/global_poses.csv` 和 `right/global_poses.csv`。每侧 `summary.json` 的 `visual_anchors` 记录末轮视觉恢复来源，`interpolation_brackets` 记录最终插值使用的两个端点。

默认流程还会复核快速转动中的单码姿态跳变，以及孤立的单目深度跳动。通过复核的多码转动修正记录在单侧 `summary.json` 的 `turn_refits`。单目深度修正须同时获得当前帧解码角点和前后各三帧多目轨迹的支持，修正量沿相机视线更新，记录在 `bracketed_monocular_depth`。

短缺口如果由单目异常引起，程序会从两侧的多目位姿引导原图重读。若相邻的单目位姿出现明显旋转冲突，也会一起复核。只有四路相机都重新读出参考码、两组独立双目能互相预测对方的角点，且与前后轨迹一致，才写入新的视觉位姿。记录见单侧 `summary.json` 的 `short_gap_stereo_rereads`。仍无可靠视觉解时，符合长度限制的缺口可另行用当帧图像复核插值。视频以 `MULTIVIEW` 显示视觉恢复，以 `ESTIMATED` 显示插值。

默认滤波还会复核仅有一至两路相机支持的位置跳变。连续 5 帧和 7 帧的加权拟合结果须相差不超过 2 mm。通常前后各两帧内都须有三目或四目观测。若一侧只有双目支持，还要求 7 帧中至少 5 帧有多目观测、至少 3 帧有三目或四目观测，且修正量在相机视线方向上的投影长度占比至少为 95%。通过检查后只更新滤波位置，保留原始位姿、旋转和跟踪状态。修正量见单侧 `summary.json` 的 `multiview_position_refinements`，`--no-filter` 可跳过。

在连续视觉轨迹上，程序还会用 5 帧和 7 帧的局部运动拟合复核深度与旋转，单次滤波最多调整 1 mm 和 0.5°。该滤波不跨越缺失帧、插值帧或身份冲突帧。

用自适应光流复查仍缺失的位姿和短时单码翻转。默认要求四路相机、至少三枚标签和双向跟踪共同支持，按相机、标签、方向分别留出复核。翻转修正保留原始测量，查看滤波轨迹可见修正结果。单侧 `summary.json` 的 `texture_tracks` 中以 `adaptive_flow: true` 标记本轮结果，`corrected_existing` 表示是否修正原有位姿。实验选项 `--adaptive-flow` 仅对仍缺失的位姿放宽光流复核阈值。精度优先时使用默认指令。

在多帧直接法补缺前，默认流程对连续的视觉轨迹做一次联合优化。使用标定后的鱼眼投影复核原始解码角点，至少三路相机通过检查时才使用当帧角点约束。对 30 Hz 和 60 Hz 录像按连续片段约束运动变化，跳过插值帧、缺失帧和身份冲突帧。单次最大调整 0.5 mm 和 0.25°，只更新滤波位姿，`--no-filter` 可跳过。

当设备、相机模型和曝光时间标定匹配且录制目录提供有效的相机与 IMU 外参及陀螺仪数据时，先补偿头部旋转。AZLCA610091 使用背景视觉和陀螺仪估计的曝光时间偏移 −9.982 ms，轨迹输出时间戳保持不变。缺少这些条件时使用纯视觉求解。每侧 `summary.json` 的 `joint_refinement` 记录是否使用陀螺仪、修正帧数和有多目角点支持的帧数。

### 32 mm 双爪跟踪复测

下表对比关闭与开启多帧直接法的结果。复用已保存的轨迹，在原始图像上复核剩余缺口。左右爪分别从首次识别开始统计。已有位姿和插值均保留。

| 录像 | 左爪缺失帧数 | 右爪缺失帧数 |
|---|---:|---:|
| 12 月 7 日 0003 | 0 → 0 | 0 → 0 |
| 12 月 7 日 0004 | 50 → 49 | 61 → 61 |
| 12 月 8 日 20:01:16（标定段） | 0 → 0 | 0 → 0 |
| 12 月 8 日 20:04:25 | 0 → 0 | 0 → 0 |
| 12 月 8 日 20:05:31 | 19 → 0 | 2 → 0 |

20:05:31 新增 21 个有图像支持的位姿，最长连续恢复 10 帧。0004 中最长连续缺失 30 帧，超出窗口上限。该方法改善部分录像的连续性，无法保证每段零缺失。

12 月 8 日使用 20:01:16 固定标定，按相同外参和对时结果与 Nokov 比较。后两段在 `stable_clock` 参考下，原有 5,169 个单爪位姿的平均位置误差保持 5.814 mm。新增 21 个高速位姿的平均位置误差为 9.941 mm，合并后为 5.831 mm。两段均用于开发，尚未经新录制的配对数据盲测。12 月 7 日没有配对动捕，不能据此评价绝对精度。

### 技术路线

1. **确认身份，标定码间外参。** 用专属码识别当前套件的两只夹爪，再从专属码和本侧定位码的清晰共视帧估计固定变换。每枚定位码至少需要 3 个有效共视帧。每段录像每侧对应一只固定夹爪。使用左右都贴 `0 1 2` 的旧套件时，让两爪各自独立动一段有助于区分同 ID 的码。
2. **四目关联，逐帧求姿。** 以 `cam_0` 时间戳同步四路鱼眼图像，按 KB 标定投影。从有专属码的帧向前、向后分配共用码，再用当帧属于各爪的多目角点联合求各自位姿。
3. **复核跳变，输出结果。** 滤波前用当帧多目角点复核孤立的单目翻转。合格的短缺口可插值，归属有歧义且缺少可靠位姿的帧保留 `lost`。`summary.json` 的 `monocular_refit_frames` 和 `monocular_rejected_frames` 记录复核结果。

左右 ID 完全分开时，主流程还会复核单相机结果和缺失帧。程序按 ID 收集本侧已经标定的码，在同一帧独立求姿。至少三路相机、两枚码的无纠错角点全部支持同一位姿，并通过逐相机留出检查后，才采用重算结果。误差检查使用用户指定的参考码原点。恢复输出的 `global_poses.csv` 将这类测量标为 `multiview_refit`，逐帧误差见 `summary.json` 的 `side_specific_refits`。当另一相机的角点和相邻多目测量同时证实单目解翻转，且缺少可靠替代解时，该帧标为 `lost`，来源为 `monocular_conflict`。

如果视频中某侧一直显示 `LOST`，先看该侧 `tag_alignment.json` 的 `identity_confirmed` 和 `reference_available`。前者为真、后者为假时，程序已认出专属码，但没能确定参考码到专属码的固定变换。对于左右定位码分开的套件，若相机对的结果有分歧，程序会尝试在同一帧联合拟合各视角，再跨帧检验固定变换。通过后该定位码的标定方法记作 `multiview_fit`。

默认路线中的 `--pattern-recovery` 复核常规恢复后仍为 `lost` 的帧。程序在邻近位姿引导的原图区域重读码格，仅采用无纠错的解码。新增位姿至少需要三路相机、两枚标签，拟合残差须通过本侧已有多目测量的 P95 门限。每次留出一路相机，用其余视角独立求姿，再检查留出视角中每枚码的角点残差（上限 1.5 px）和姿态变化（上限 2 mm、2°）。这些数值用于检查内部一致性。原来已有的测量、插值和滤波位姿沿用原值，通过复核的新帧在 CSV 中标为 `pattern_redetected`，逐帧复核结果保存在单侧 `summary.json` 的 `pattern_redetections`。

结果目录的 `tracking_preview.mp4` 在同一个视频里展示左右爪、专属码和参考码。`left/`、`right/` 内各有 `global_poses.csv`、`global_poses.npz` 和 `tag_alignment.json`。位姿表达在 `cam_0` 坐标系下，平移单位为米。

### 首次识别后的抓取与移动断轨

默认路线同时启用 `--motion-recovery` 和 `--pattern-recovery`。双向运动恢复处理两端都有图像测量、首尾间隔至多 0.30 秒的内部缺口。从两端实际解码的标签出发，分别在各相机原图上跟踪标签内部纹理。两侧清晰帧还用于估计固定布局投影到该视角时的局部角点偏差。

每个新增位姿需要至少三路相机支持。程序检验前向和后向位姿、两端分别估计的投影偏差，以及逐相机留出的结果。单码求姿仅使用用户指定的参考码，每一路都要有双向纹理轨迹。多码求姿还可以使用当前帧从原图重新读出的无纠错角点。CSV 中的 `status=flow_only`、`pose_source=bidirectional_tag_flow` 表示图像光流恢复，预览显示 `FLOW`。各帧使用的码、起止帧和检查误差记录在单侧 `summary.json` 的 `motion_recoveries` 中。

默认启用的 `--precision-recovery` 会对剩余缺口尝试从实测位姿跟踪码面。每个码面两端各需要至少两个清晰锚点，每个锚点必须有三目、多码测量。候选位姿至少使用三路相机和三个不同 ID。程序分别去掉一路相机或一枚标签重算，位置和旋转变化须在 2 mm、2° 以内，并检查留出的图像角点。新增帧在 CSV 中标为 `relative_tag_flow`。

此选项还对离线轨迹做以当前帧为中心的局部二次拟合，减少运动时的滤波滞后。滤波按相机时间戳计算，在缺帧、插值或时间跳变处断开。原始图像解保存在 `T_cam0_global_raw`，滤波轨迹保存在 `T_cam0_global_filtered`，预览与轨迹线使用后者。`--no-filter` 可关闭滤波。2 mm 和 2° 是算法内部的一致性门限，绝对误差需要独立真值评估。

在带逐帧曝光记录的 Taccap MCAP 上，默认路线会执行 `--exposure-recovery`。它会启用上述精度恢复与原图解码，再检查剩余缺口。当前帧需要三路相机读到参考 ID，前后两个方向还要能从至少三个码面恢复旋转。参考码确定位置，实拍纹理按曝光时长补偿后确定旋转。两者组合后再检查原图角点、逐相机和逐标签复算结果。新增位姿标为 `exposure_tag_flow`，可在每侧的 `summary.json` 查看帧号、锚点和复核误差。

快速移动时，默认启用的 `--blur-recovery` 会利用仍可见的黑白码面。程序从首次识别后仍缺失的位置开始，在前后相邻原图上跟踪码面，将不同长度的运动模糊施加到已知码图案上，再用当帧像素定位码边。至少两路相机要有前后两个方向一致的匹配。三路以上逐相机留出复算，两路时逐码面留出复算。通过检查的帧记为 `status=flow_only`、`pose_source=blurred_face_multiview`。每侧 `summary.json` 的 `blurred_face_recoveries` 记录帧号、使用的 ID 和留出误差。其他边长的 `tag36h11` 专属码套件也可显式指定此选项，要求左右两组 ID 互不重叠。

#### 已有双爪轨迹的短缺口与高速位置

对完成视觉恢复后剩余的缺口，可用缺口前后的视觉观测估计局部速度，在两个端点之间插值。下面的命令可直接处理已有结果目录。`--verify-images` 会额外回读原始相机画面，逐帧检查更多候选插值，并用短间隔内的多目观测校正个别单目深度跳动。窗口上限和实际通过检查的帧数分别记录在结果中。

```bash
/usr/bin/python3 scripts/refine_ego_trajectory.py outputs/shared_grippers_1207 \
  --verify-images --max-gap-frames 18 --output outputs/shared_grippers_1207_refined
/usr/bin/python3 scripts/render_ego_recovery.py --dual-grippers --trail-seconds 1.5 \
  outputs/shared_grippers_1207_refined
```

每侧的 `global_poses.csv` 保留原始视觉位姿列，预览使用 `filtered` 列。新增插值记为 `status=interpolated`，视频里显示 ESTIMATED。每个插值帧的两个端点、原图复核结果及单目深度校正量见 `summary.json`。

如果两爪的 `tag36h11` ID 互不重复，且保留了原始四路视频、标定和角点缓存，可以从一段录像的清晰慢速角点估计相机间外参的微调量。程序用该录像前 2/3 的一部分角点拟合，用后 1/3 的前视画面预测侧视角点。通过检查后，同一设备、相同分辨率和相机标定的其他录像也可以直接使用该文件。

```bash
/usr/bin/python3 scripts/calibrate_ego_window.py outputs/kinematic_1209/final/200116 \
  --output outputs/window_calibration.json
/usr/bin/python3 scripts/refine_ego_trajectory.py outputs/kinematic_1209/final/200425 \
  --window-calibration outputs/window_calibration.json --max-gap-frames 18 \
  --output outputs/200425_window
/usr/bin/python3 scripts/render_ego_recovery.py --dual-grippers --trail-seconds 1.5 \
  outputs/200425_window
```

程序先用当帧多路图像求姿；有分歧时，再用连续五帧拟合运动，依次留出一路相机和整个中间帧，检查预测是否落回真实码面。新增视觉位姿按原相机标定导出，预览分别显示 MULTIVIEW 和 WINDOW。两类都记为 `status=flow_only`，每个新位姿的像素残差及留出误差见该侧 `summary.json` 的 `visual_anchors`。剩余短缺口仍需通过两端运动一致性检查才能插值。

这两次复核均未通过时，程序还会用前后两个方向都能跟踪到的码面求姿。至少需要三路相机，参考码和其他码面还须各自获得双目支持。程序分别求出两组位姿，要求参考码原点的位置差不超过 3 mm、旋转差不超过 3°，并逐相机留出复核。单向跟踪观测和当帧无纠错的原始解码用于检查冲突。通过的帧在 CSV 中记为 `bidirectional_face_multiview`，视频显示 MULTIVIEW。

对有双目前视画面、相机—IMU 标定文件及 MCAP `/imu` 主题的 EGOViewer 录制目录，可运行 `/usr/bin/python3 scripts/estimate_ego_exposure_clock.py <录制目录> --output exposure_clock.json`。程序比较静止背景的双目视觉里程计和陀螺仪，检查前后半段的时间差。将输出的 `exposure_offset_ms` 原样传给上面的后处理命令，例如 `--exposure-offset-ms -9.982`。此示例数值来自 200116 的 30 fps 录像，新的录制配置应重新估计。

给出时间差时，`global_poses.csv` 还包含同一相机时间域内的 `exposure_timestamp_us`，负时间差表示图像曝光中心早于名义时刻。额外的 `nominal_poses.csv` 和 NPZ 将轨迹采样回原名义时间轴，并记录取值所用的两个帧号。缺少包围该时刻的可靠样本时，该表对应行标为 lost。需要与画面对齐或保留全部可用帧时使用 `global_poses.csv`。

## 跨录像回归验证

把用于调参的录像和独立评估录像按整段录制列入清单。同一段的相邻帧和人工遮帧可用于诊断。检验换设备、装配或光照后的表现时，另留不同采集场次的整段录像。每次比较冻结相同的配置与原始检测，按录像和左右爪报告首次识别后的缺帧、最长断轨、视觉支持帧、插值帧及历史位姿变化。

把同一录像的两个输出目录写入自己的 `manifest.json`。下面的例子使用常规双爪输出，路径相对于清单所在目录。外部动捕数据需保留相同时间戳和参考码坐标系。

```json
{"recordings": [{"name": "dual_grippers", "role": "validation", "analysis": "tracking_pair", "before": "outputs/before", "after": "outputs/after", "sides": ["left", "right"]}]}
```

```bash
/usr/bin/python3 scripts/evaluate_ego_recordings.py manifest.json \
  --inspect-gaps --output outputs/cross_recording_1208/metrics.json
```

`tracking_pair` 比较同一录制的两版轨迹，`--inspect-gaps` 另查剩余缺口中的原图码字。`nokov_filter` 在同一原始位姿上复算滤波，分别给出实测帧、纯光流帧和两端有实测支持的光流帧相对 NOKOV 的位置与旋转误差。输出的 `bidirectional_trial` 仅用于评估双向旋转滤波。优先检查每段的中位数和 P95，再汇总覆盖率。

对于左右 ID 互不重复的双爪，可以用同一装配的多段录像交叉检查码间外参。每个时间点要求参考码和待检查标签各自在至少三路原图中零误码读出。脚本单独拟合两枚标签，用其中一枚推算另一枚的位置和旋转。每段分成 12 个连续时间块，交替用于拟合和检查，并从检查中排除旧标定记录的支持帧。只有位置和旋转的中位偏差、P95 在本段检查和每段其他录像上均未上升的变换才会写入候选结果。

```bash
for side in left right; do
  /usr/bin/python3 scripts/validate_ego_layout.py \
    "outputs/shared_grippers_1207_exposure/$side" "outputs/cross_recording_1208/0004/$side" \
    --output "outputs/mount_validation_1208/layout_$side.json"
done
```

要在原跟踪指令上试跑候选标定，追加 `--validated-layout outputs/mount_validation_1208/layout_left.json outputs/mount_validation_1208/layout_right.json`，并给试验指定单独的 `--output` 目录。报告匹配具体录像、标签配置和原标定。对全段回放还应核对断轨与参考码可见时的位置和旋转偏差。绝对轨迹精度需要同步外部动捕。

逐帧复核也可作为对照实验。参考码须有至少三路相机零误码解码，联合估计和每次留出一路相机的估计都要支持修正。对已有实测帧，原始和滤波位姿的位置、旋转偏差都须通过比较，单次修正上限为 2 mm 和 2°。对原有缺口，额外要求候选结果通过双向运动恢复，并与参考码的位置、旋转各自相符。输出的 `layout_variant` 和 `validated_layout` 分别在 CSV 和 NPZ 中标出采用候选标定的帧。12 月 7 日的两段 32 mm 录像上，逐帧复核未减少真实断轨，正式结果继续使用原配置。

```bash
/usr/bin/python3 scripts/select_ego_layout_replay.py outputs/cross_recording_1208/0004 \
  outputs/mount_validation_1208/replay_0004 --output outputs/mount_validation_1208/guarded_0004
/usr/bin/python3 scripts/render_ego_recovery.py outputs/mount_validation_1208/guarded_0004 \
  --dual-grippers --trail-seconds 1.5
```

## 录制输入与相机标定

用 EGOViewer 录好四路相机视频，保留完整录制目录。

录制目录里应能找到 `meta_*.json`。命令要指向这一层，不能指向里面的 `part0001/`，也不能填之前生成的结果目录。

支持四路 MP4 配时间戳 CSV、EGOViewer 录制目录中的 H.264 MCAP，以及带内嵌标定的 Taccap 单文件 MCAP。对于 Taccap，直接把 `recordings/EP-1795759215419-0001.mcap` 这样的路径作为第一个参数。

EGOViewer 录制目录若声明设备为 EGO-4B、视频为 1600×1200，而对应 YAML 标定为 1920×1200，脚本会按该摄像模式的横向中心裁剪换算内参。左右各裁 160 像素，因此 `cx` 减 160，`fx`、`fy`、`cy`、KB 畸变系数和相机间外参沿用 YAML。换算在读取时完成，录制文件可直接使用。

- `/camera/ego/camN/h264` 使用 `calibration_id` 对应附件 `calib_result_cam.yaml` 中各路相机的内参、畸变和外参。
- `/camera/head/<位置>/video` 使用同一路 `/calibration` 话题的分辨率、内参和 KB 畸变。四路相机间外参来自附件 `calib_result_cam.yaml`。例如 `EP-1795759215419-0001` 的附件标定为 1920×1200，而视频和标定话题为中心裁剪后的 1600×1200。

两种 MCAP 输入都使用消息里的原始采集时间戳。程序用 FFmpeg 临时封装四路 H.264 视频供跟踪、恢复和预览使用，以 `cam_0` 为时间基准。

以下命令从克隆仓库的根目录运行。

### 先确认标签和边长

手上的码家族、ID 或安装朝向不明确时，可以先用查码命令。照片会输出家族、ID 和四条像素边长。标注图画出检测器的四个角点，可据此用尺或卡尺量实际检测边。不同家族的检测边界见[标签尺寸示意](tag_family_examples/README.md#tagsize-怎么量)。

看安装朝向时，在 `preview.jpg` 中找从码中心出发的箭头，红色是标签的 `+X`，绿色是 `+Y`。终端同时显示它们在当前图像中的方向和角度，画面向右为 0°、向下为 90°、向左为 180°、向上为 270°。例如正对镜头将正向标签顺时针转 90°，就会看到红箭头向下、绿箭头向左。只有家族和 ID 无歧义且无需纠错的解码才显示轴向。

```bash
/usr/bin/python3 scripts/inspect_ego_apriltag.py tag_photo.jpg --output outputs/tag_photo_check
```

要自动测出毫米边长，拍一小段 EGO-4B 录像，让至少两路相机在同一时刻清楚看到同一枚码。程序使用标定后的鱼眼射线三角测量，默认均匀抽取 24 帧，每个 ID 至少需要 3 个通过检查的多目样本。每次可测多个不同的 `(家族, ID)`，每个组合应只对应一枚实物码。重复 ID 或测量不稳定时，程序会在结果中标明原因。

```bash
/usr/bin/python3 scripts/inspect_ego_apriltag.py recordings/tag_size_check --output outputs/tag_size_check
```

录像参数也可以直接传带标定的 Taccap `.mcap`。默认使用 CPU 查找仓库支持的 9 个 AprilTag 家族，可用 `--families` 限定范围，用 `--max-frames` 调整录像抽样数。终端显示家族、ID、检测边长和以米为单位的 `--tagsize`。缺少可靠支持的解码会标为待复核候选。设了 `--output` 时会额外保存 `preview.jpg` 和 `summary.json`。

`summary.json` 里，照片的 `tags[].image_axes` 保存轴原点、箭头端点的像素坐标，以及从画面向右顺时针量起的角度。录像的 `preview_view` 记录预览所用的相机、帧号和该视图中各标签的轴向。需要参考码在 `cam_0` 下的三维姿态时，使用跟踪命令导出的 `global_poses.csv`。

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
| `--no-direct-window` | 关闭四目多帧直接法补缺 | 其余恢复和插值设置保持不变 |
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

## TacCap 2 名义 TCP 轨迹

已完成双爪跟踪时，可用 `scripts/export_ego_tcp.py` 将两侧参考码位姿换算到闭合零位的 `eef_link`。示例假设 `xense-description` 和本仓库在同一父目录下。需单独准备对应版本的模型，确认夹爪版本、左右参考码 ID 和贴码朝向与实物一致。

```bash
/usr/bin/python3 scripts/export_ego_tcp.py outputs/EP-1796629781880-0003 \
  --asset ../xense-description/assets/grippers/xense/taccap2/master-v2026.12.10 \
  --output outputs/EP-1796629781880-0003_tcp
```

换算使用 `T_cam0_tcp = T_cam0_tag @ inverse(T_base_tag) @ T_base_eef`。输出的 `extrinsics.json` 记录每个码的固定外参和 URDF 校验值。左右 CSV 保存滤波后的 TCP 位姿，平移单位为米，四元数按 x、y、z、w 排列。对应 NPZ 同时保存原始和滤波矩阵。丢失帧保留时间戳和 `lost` 状态，位姿为 NaN。固定 TCP 不跟随手指开合，实际接触点精度需独立测量。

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
