"""Command-line selectors for distributed Nsight captures."""


def parse_profile_args(parser, *, optional=False):
    if optional:
        parser.add_argument(
            "--profile",
            action="store_true",
            help="Capture two additional updates with Nsight Systems",
        )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--profile-ranks",
        nargs="+",
        metavar="RANK",
        help='Global rank IDs or "all" (default: first rank per node)',
    )
    if optional:
        selection.add_argument(
            "--profile-nodes",
            nargs="+",
            metavar="NODE",
            help="Capture every rank on these service nodes from --nodes",
        )
    args = parser.parse_args()
    if optional and not args.profile and (args.profile_ranks or args.profile_nodes):
        parser.error("--profile-ranks and --profile-nodes require --profile")
    if args.profile_ranks == ["all"]:
        args.profile_ranks = "all"
    elif args.profile_ranks is not None:
        try:
            args.profile_ranks = [int(rank) for rank in args.profile_ranks]
        except ValueError:
            parser.error('--profile-ranks expects global rank IDs or "all"')
    return args
