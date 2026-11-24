"""Command-line ID groups for two independently moving grippers."""


def add_gripper_options(parser, tags):
    tags.add_argument("--left-tag-ids", type=int, nargs="+",
                      help="左爪标签 ID，第一个 ID 为左爪参考码")
    parser.add_argument("--right-tag-ids", type=int, nargs="+",
                        help="右爪标签 ID，第一个 ID 为右爪参考码")


def parse_gripper_groups(parser, args):
    if args.left_tag_ids is None and args.right_tag_ids is None:
        return {}
    if args.left_tag_ids is None or args.right_tag_ids is None:
        parser.error("双夹爪模式需要同时指定 --left-tag-ids 和 --right-tag-ids")
    groups = {"left": args.left_tag_ids, "right": args.right_tag_ids}
    for ids in groups.values():
        if len(ids) < 2 or len(set(ids)) != len(ids) or min(ids) < 0:
            parser.error("每只夹爪至少需要两个不同的非负 ID")
    if set(groups["left"]).intersection(groups["right"]):
        parser.error("左右夹爪的标签 ID 必须互不重复")
    return groups
