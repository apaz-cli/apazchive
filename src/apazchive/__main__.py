import argparse
from datetime import date

from apazchive.pipeline import CATEGORIES, MAX_WORKERS, run


def main():
    parser = argparse.ArgumentParser(description="Download arxiv ML papers as markdown")

    fetch = parser.add_argument_group("fetch / filter")
    fetch.add_argument("--categories",     nargs="+", default=CATEGORIES, metavar="CAT",
                       help=f"arXiv categories to fetch (default: {' '.join(CATEGORIES)})")
    fetch.add_argument("--ids",            metavar="ID[,ID,...]",
                       help="Comma-delimited arXiv paper IDs to scrape directly (skips OAI-PMH discovery)")
    fetch.add_argument("--since", "--created-since", dest="created_since",
                       type=date.fromisoformat, metavar="YYYY-MM-DD",
                       help="Only include papers created on or after this date (default: 90 days ago)")
    fetch.add_argument("--since-forever", action="store_true",
                       help="Fetch all papers regardless of creation date (overrides --since)")
    fetch.add_argument("--until", "--created-until", dest="created_until",
                       type=date.fromisoformat, metavar="YYYY-MM-DD",
                       help="Only include papers created on or before this date")
    fetch.add_argument("--updated-since",  type=date.fromisoformat, metavar="YYYY-MM-DD",
                       help="Only include papers last updated on or after this date")
    fetch.add_argument("--updated-until",  type=date.fromisoformat, metavar="YYYY-MM-DD",
                       help="Only include papers last updated on or before this date")
    fetch.add_argument("--title",          metavar="REGEX",
                       help="Only include papers whose title matches this regex (case-insensitive)")
    fetch.add_argument("--abstract",       metavar="REGEX",
                       help="Only include papers whose abstract matches this regex (case-insensitive)")
    fetch.add_argument("--limit",          type=int, default=None, metavar="N",
                       help="Stop after N new papers are downloaded (already-downloaded papers do not count)")
    fetch.add_argument("--cc-only",        action="store_true", dest="cc_only",
                       help="Only download papers with a Creative Commons license")

    output = parser.add_argument_group("output")
    output.add_argument("--output",        default="papers",
                        help="Output directory (default: papers)")
    output.add_argument("--no-inline-refs", dest="inline_refs", action="store_false",
                        help="Keep bibliography section instead of inlining citations")
    output.add_argument("--skip-pdf",      action="store_true",
                        help="Skip papers with no HTML version instead of falling back to nougat PDF conversion")
    output.add_argument("--workers",       type=int, default=MAX_WORKERS, metavar="N",
                        help=f"Parallel download threads (default: {MAX_WORKERS})")
    output.add_argument("--verbose",       action="store_true",
                        help="Print each request")

    specter = parser.add_argument_group("SPECTER2 semantic filtering")
    specter.add_argument("--query",        metavar="TEXT",
                         help="Free-text research description; enables SPECTER2 semantic filtering")
    specter.add_argument("--min-similarity", type=float, default=0.7, metavar="N",
                         help="Cosine similarity threshold 0-1 (default: 0.7; used with --query, ignored with --rerank-top-n)")
    specter.add_argument("--rerank-top-n", type=int, default=None, metavar="N",
                         help=("Fetch ALL candidates from OAI-PMH, embed and score each with SPECTER2, "
                               "then download only the N highest-scoring papers. "
                               "NOTE: with a broad --since window this may embed 50k+ papers "
                               "before any download starts."))
    specter.add_argument("--device",       default="cuda", metavar="DEVICE",
                         help="PyTorch device for SPECTER2 (default: cuda)")
    specter.add_argument("--batch-size",   type=int, default=64, metavar="N",
                         help="Embedding batch size — larger = faster on big GPUs (default: 64)")

    args = parser.parse_args()
    if args.since_forever:
        args.created_since = date.min
    run(
        categories=args.categories,
        created_since=args.created_since,
        created_until=args.created_until,
        updated_since=args.updated_since,
        updated_until=args.updated_until,
        title=args.title,
        abstract=args.abstract,
        limit=args.limit,
        verbose=args.verbose,
        inline_refs=args.inline_refs,
        papers_dir=args.output,
        skip_nougat=args.skip_pdf,
        ids=args.ids.split(",") if args.ids else None,
        query=args.query,
        min_similarity=args.min_similarity,
        top_n=args.rerank_top_n,
        device=args.device,
        batch_size=args.batch_size,
        max_workers=args.workers,
        cc_only=args.cc_only,
    )


if __name__ == "__main__":
    main()
