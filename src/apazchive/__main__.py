import argparse
from apazchive.pipeline import run


def main():
    parser = argparse.ArgumentParser(description="Download arxiv ML papers as markdown")
    parser.add_argument("--limit",     type=int, default=None, help="Max papers to download")
    parser.add_argument("--verbose",   action="store_true",    help="Print each request")
    parser.add_argument("--keep-refs", action="store_true",    help="Keep bibliography section instead of inlining citations")
    parser.add_argument("--output",    default="papers",       help="Output directory (default: papers)")
    parser.add_argument("--skip",      action="store_true",    help="Skip papers with no HTML version instead of falling back to nougat PDF conversion")
    parser.add_argument("--oai-pmh",   action="store_true",    help="Use arXiv OAI-PMH instead of the Arxiv API to discover papers")
    args = parser.parse_args()
    run(limit=args.limit, verbose=args.verbose, inline_refs=not args.keep_refs, papers_dir=args.output, skip_nougat=args.skip, oai_pmh=args.oai_pmh)


if __name__ == "__main__":
    main()
