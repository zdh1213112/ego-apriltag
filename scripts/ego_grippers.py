"""Command-line ID groups for two independently moving grippers."""

import math


LEFT_POSITION_IDS = frozenset((0, 1, 2))
RIGHT_POSITION_IDS = frozenset((3, 4, 5))


def gripper_identity(side, ids):
    """Resolve the private tag independently of the reference or the CLI order."""
    tags = set(ids)
    positions = RIGHT_POSITION_IDS if side == "right" and RIGHT_POSITION_IDS <= tags else LEFT_POSITION_IDS
    if len(tags) != 4 or not positions <= tags:
        raise ValueError("左爪定位码须为 0 1 2，右爪须为 3 4 5（旧套件为 0 1 2），每侧另加一个专属码")
    identity, = tags - positions
    return identity


def add_tagsize_options(parser):
    parser.add_argument("--tagsize", type=float, help="单刚体或双爪共用的检测边长，单位为米")
    parser.add_argument("--left-tagsize", type=float, help="左爪检测边长，单位为米")
    parser.add_argument("--right-tagsize", type=float, help="右爪检测边长，单位为米")


def parse_tagsizes(parser, args):
    separate = args.left_tagsize is not None or args.right_tagsize is not None
    if separate:
        if not args.grippers:
            parser.error("--left-tagsize 和 --right-tagsize 仅用于双夹爪模式")
        if args.tagsize is not None:
            parser.error("请使用 --tagsize 或成对使用 --left-tagsize 和 --right-tagsize")
        sizes = {"left": args.left_tagsize, "right": args.right_tagsize}
        if None in sizes.values():
            parser.error("分别指定尺寸时，--left-tagsize 和 --right-tagsize 必须同时填写")
    else:
        if args.tagsize is None:
            parser.error("请填写 --tagsize，或在双夹爪模式下分别填写两侧尺寸")
        sizes = dict.fromkeys(args.grippers or ("",), args.tagsize)
    if any(not math.isfinite(size) or size <= 0 for size in sizes.values()):
        parser.error("检测边长必须为正的有限数值，单位为米")
    return sizes


def add_gripper_options(parser, tags):
    tags.add_argument("--left-tag-ids", type=int, nargs="+",
                      help="左爪标签 ID")
    parser.add_argument("--right-tag-ids", type=int, nargs="+",
                        help="右爪标签 ID")
    parser.add_argument("--shared-gripper-tags", action="store_true",
                        help="按专属码确认身份（左奇右偶）；定位码左 0 1 2、右 3 4 5，兼容旧套件右 0 1 2")
    parser.add_argument("--validated-layout", nargs="+", metavar="REPORT",
                        help="实验性重跑，使用 validate_ego_layout.py 为当前录像验收的码间外参")
    parser.add_argument("--refine-layout", action="store_true",
                        help="实验性地将通过多视角复核的定位码平移用于跟踪，默认仅报告候选值")
    for side, label in (("left", "左爪"), ("right", "右爪")):
        parser.add_argument(f"--{side}-reference", type=int,
                            help=f"{label}参考码 ID，默认使用该侧列表的第一个 ID")


def parse_gripper_groups(parser, args):
    if args.refine_layout and (not args.shared_gripper_tags or args.validated_layout):
        parser.error("--refine-layout 需要 --shared-gripper-tags 且不能与 --validated-layout 同用")
    if getattr(args, "validated_layout", None) and not args.shared_gripper_tags:
        parser.error("--validated-layout 需要 --shared-gripper-tags")
    if args.left_tag_ids is None and args.right_tag_ids is None:
        if args.shared_gripper_tags:
            parser.error("--shared-gripper-tags 需要左右两组标签 ID")
        if args.left_reference is not None or args.right_reference is not None:
            parser.error("--left-reference 和 --right-reference 仅用于双夹爪模式")
        return {}
    if args.left_tag_ids is None or args.right_tag_ids is None:
        parser.error("双夹爪模式需要同时指定 --left-tag-ids 和 --right-tag-ids")
    groups = {"left": args.left_tag_ids, "right": args.right_tag_ids}
    for ids in groups.values():
        if len(ids) < 2 or len(set(ids)) != len(ids) or min(ids) < 0:
            parser.error("每只夹爪至少需要两个不同的非负 ID")
    overlap = set(groups["left"]).intersection(groups["right"])
    if overlap and args.refine_layout:
        parser.error("--refine-layout 需要左右两组 ID 互不重叠")
    if overlap and getattr(args, "validated_layout", None):
        parser.error("--validated-layout 需要左右两组 ID 互不重叠")
    if args.shared_gripper_tags:
        try:
            left_identity = gripper_identity("left", groups["left"])
            right_identity = gripper_identity("right", groups["right"])
        except ValueError as error:
            parser.error(str(error))
        if left_identity in overlap or right_identity in overlap:
            parser.error("专属码必须全局唯一，不能出现在对侧标签列表中")
        if left_identity % 2 != 1 or right_identity % 2 != 0:
            parser.error("左爪专属码必须为奇数，右爪专属码必须为偶数")
    elif overlap:
        parser.error("左右夹爪的标签 ID 必须互不重复")
    for side, ids in groups.items():
        reference = getattr(args, f"{side}_reference")
        if reference is None:
            reference = ids[0]
        if reference not in ids:
            parser.error(f"--{side}-reference 必须属于 --{side}-tag-ids")
        setattr(args, f"{side}_reference", reference)
        groups[side] = [reference, *(tag_id for tag_id in ids if tag_id != reference)]
    return groups
