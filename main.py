# # """
# # main.py – Literary Readability Graph Framework  |  Entry Point

# # Usage
# # -----
# #   # Analyse a single book
# #   python main.py path/to/book.txt

# #   # With custom output directory and title
# #   python main.py pride_and_prejudice.txt --title "Pride and Prejudice" --out results/

# #   # Fit weights from a CSV of books + human ratings
# #   python main.py --fit corpus.csv

# #   # Suppress visualisations (faster, headless)
# #   python main.py book.txt --no-viz

# # Pipeline
# # --------
# #   1. Load & segment text             → TextDocument
# #   2. Extract nodes (E, T, P)        → List[GraphNode]
# #   3. Build multiplex graph           → MultiplexGraph
# #   4. Compute graph properties        → Dict[str, float]  (all ∈ [0,1])
# #   5. Compute readability score       → Dict (score, label, contributions)
# #   6. Visualise & save                → PNG files
# #   7. Print report
# # """

# # from __future__ import annotations

# # import argparse
# # import json
# # import logging
# # import sys
# # from pathlib import Path

# # logging.basicConfig(
# #     level=logging.INFO,
# #     format="%(asctime)s  %(levelname)-8s  %(name)s  —  %(message)s",
# #     datefmt="%H:%M:%S",
# # )
# # logger = logging.getLogger("main")

# # # ── Path setup ─────────────────────────────────────────────────────────────────
# # sys.path.insert(0, str(Path(__file__).parent))


# # def run_pipeline(
# #     book_path:    str,
# #     title:        str | None   = None,
# #     output_dir:   str          = "output",
# #     weights_path: str | None   = None,
# #     no_viz:       bool         = False,
# #     # node-extraction knobs
# #     sim_threshold:    float = 0.40,
# #     num_topics:       str   = "auto",
# #     min_entity_freq:  int   = 2,
# #     num_propositions: int   = 50,
# # ) -> dict:
# #     """
# #     Full pipeline for a single book.

# #     Returns the results dictionary (properties + readability).
# #     """
# #     from config import DEFAULT_WEIGHTS
# #     from src.text_processor  import load_book
# #     from src.node_extractor  import extract_all_nodes
# #     from src.graph_builder   import build_multiplex_graph
# #     from src.graph_properties import compute_all_properties
# #     from src.readability_metric import compute_readability, print_readability_report
# #     from src.visualizer import save_all

# #     # ── 1. Load ────────────────────────────────────────────────────────────────
# #     doc = load_book(book_path, title=title)

# #     # ── 2. Extract nodes ───────────────────────────────────────────────────────
# #     nodes, encoder = extract_all_nodes(
# #         doc,
# #         num_topics         = num_topics,
# #         min_entity_freq    = min_entity_freq,
# #         num_propositions   = num_propositions,
# #     )

# #     if not nodes:
# #         logger.error("No nodes extracted — check your input file.")
# #         sys.exit(1)

# #     # ── 3. Build multiplex graph ───────────────────────────────────────────────
# #     mpg = build_multiplex_graph(
# #         nodes,
# #         doc,
# #         sim_threshold = sim_threshold,
# #     )
# #     logger.info(mpg.summary())

# #     # ── 4. Compute graph properties ────────────────────────────────────────────
# #     properties = compute_all_properties(
# #         mpg.G_agg,
# #         mpg.layers["cooccurrence"],
# #         mpg.layers["similarity"],
# #         mpg.layers["discourse"],
# #     )

# #     # ── 5. Compute readability ─────────────────────────────────────────────────
# #     weights = DEFAULT_WEIGHTS
# #     if weights_path:
# #         with open(weights_path) as f:
# #             weights = json.load(f)

# #     result = compute_readability(properties, weights)

# #     # ── 6. Save & visualise ────────────────────────────────────────────────────
# #     book_title = title or Path(book_path).stem
# #     if not no_viz:
# #         saved = save_all(mpg, properties, result,
# #                          output_dir=output_dir, title=book_title)
# #         logger.info(f"Saved {len(saved)} visualisations to '{output_dir}/'")

# #     # ── 7. Print report ────────────────────────────────────────────────────────
# #     print_readability_report(result, properties)

# #     # ── 8. Persist JSON ───────────────────────────────────────────────────────
# #     out_dir = Path(output_dir)
# #     out_dir.mkdir(parents=True, exist_ok=True)
# #     slug    = book_title.replace(" ", "_").lower()[:40]
# #     out_json = out_dir / f"{slug}_results.json"
# #     payload  = {
# #         "title":      book_title,
# #         "score":      result["score"],
# #         "label":      result["label"],
# #         "properties": properties,
# #         "contributions": result["contributions"],
# #     }
# #     with open(out_json, "w") as f:
# #         json.dump(payload, f, indent=2)
# #     logger.info(f"Results saved to '{out_json}'")

# #     return payload


# # # ── Corpus fitting ─────────────────────────────────────────────────────────────

# # def fit_from_corpus(csv_path: str, output_dir: str = "output") -> None:
# #     """
# #     Fit readability weights from a CSV of the form:
# #         book_path, human_rating, title (optional)

# #     Saves fitted weights to output_dir/fitted_weights.json
# #     and prints a comparison of OLS vs LASSO coefficients.

# #     The CSV must have columns: path, rating  (and optionally: title)
# #     """
# #     import json
# #     import pandas as pd
# #     import numpy as np
# #     from src.readability_metric import fit_weights_ols, fit_weights_lasso

# #     df = pd.read_csv(csv_path)
# #     if "path" not in df.columns or "rating" not in df.columns:
# #         raise ValueError("CSV must have 'path' and 'rating' columns.")

# #     all_props  = []
# #     all_ratings = []

# #     for _, row in df.iterrows():
# #         logger.info(f"Processing: {row['path']}")
# #         result = run_pipeline(
# #             book_path   = row["path"],
# #             title       = row.get("title", None),
# #             output_dir  = output_dir,
# #             no_viz      = True,
# #         )
# #         all_props.append(result["properties"])
# #         all_ratings.append(float(row["rating"]))

# #     feature_names = sorted(all_props[0].keys())
# #     X = np.array([[p.get(k, 0.0) for k in feature_names] for p in all_props])
# #     y = np.array(all_ratings, dtype=float)
# #     # normalise ratings to [0,1] if needed
# #     if y.max() > 1.0:
# #         y = (y - y.min()) / (y.max() - y.min())

# #     logger.info("Fitting OLS weights …")
# #     ols_weights = fit_weights_ols(X, y, feature_names)

# #     logger.info("Fitting LASSO weights …")
# #     lasso_weights = fit_weights_lasso(X, y, feature_names)

# #     out = Path(output_dir)
# #     out.mkdir(parents=True, exist_ok=True)

# #     with open(out / "fitted_weights_ols.json", "w") as f:
# #         json.dump(ols_weights, f, indent=2)
# #     with open(out / "fitted_weights_lasso.json", "w") as f:
# #         json.dump(lasso_weights, f, indent=2)

# #     logger.info("Fitted weights saved.")
# #     print("\nTop-10 OLS weights:")
# #     for k, v in sorted(ols_weights.items(), key=lambda x: x[1], reverse=True)[:10]:
# #         print(f"  {k:<40} {v:.6f}")


# # # ── CLI ────────────────────────────────────────────────────────────────────────

# # def main() -> None:
# #     ap = argparse.ArgumentParser(
# #         description="Literary Readability Graph Framework",
# #         formatter_class=argparse.RawDescriptionHelpFormatter,
# #     )
# #     ap.add_argument("book", nargs="?",
# #                     help="Path to book file (.txt / .pdf / .epub)")
# #     ap.add_argument("--title",     default=None,     help="Book title (optional)")
# #     ap.add_argument("--out",       default="output",  help="Output directory")
# #     ap.add_argument("--weights",   default=None,
# #                     help="Path to JSON file with fitted weights")
# #     ap.add_argument("--no-viz",    action="store_true",
# #                     help="Skip visualisation (faster)")
# #     ap.add_argument("--fit",       default=None,
# #                     help="CSV of books+ratings to fit weights from")
# #     ap.add_argument("--topics",    default="auto",
# #                     help="Number of topic clusters ('auto' or integer)")
# #     ap.add_argument("--sim",       type=float, default=0.40,
# #                     help="Similarity threshold for Layer-2 edges")
# #     ap.add_argument("--min-entity-freq", type=int, default=2,
# #                     help="Minimum entity frequency to include")
# #     ap.add_argument("--propositions", type=int, default=50,
# #                     help="Number of salient propositions to extract")

# #     args = ap.parse_args()

# #     if args.fit:
# #         fit_from_corpus(args.fit, output_dir=args.out)
# #     elif args.book:
# #         num_topics = int(args.topics) if args.topics != "auto" else "auto"
# #         run_pipeline(
# #             book_path         = args.book,
# #             title             = args.title,
# #             output_dir        = args.out,
# #             weights_path      = args.weights,
# #             no_viz            = args.no_viz,
# #             sim_threshold     = args.sim,
# #             num_topics        = num_topics,
# #             min_entity_freq   = args.min_entity_freq,
# #             num_propositions  = args.propositions,
# #         )
# #     else:
# #         ap.print_help()


# # if __name__ == "__main__":
# #     main()

# """
# main.py – Literary Readability Graph Framework  |  Fast JSON Extractor

# Usage
# -----
#   # Analyse a single book and output JSON + Console Table
#   python main.py path/to/book.txt

#   # With custom output directory and title
#   python main.py pride_and_prejudice.txt --title "Pride and Prejudice" --out results/
# """

# from __future__ import annotations

# import argparse
# import json
# import logging
# import sys
# from pathlib import Path

# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s  %(levelname)-8s  %(name)s  —  %(message)s",
#     datefmt="%H:%M:%S",
# )
# logger = logging.getLogger("main")

# # ── Path setup ─────────────────────────────────────────────────────────────────
# sys.path.insert(0, str(Path(__file__).parent))


# def run_pipeline(
#     book_path:        str,
#     title:            str | None   = None,
#     output_dir:       str          = "output",
#     # node-extraction knobs
#     sim_threshold:    float = 0.40,
#     num_topics:       str   = "auto",
#     min_entity_freq:  int   = 2,
#     num_propositions: int   = 50,
# ) -> dict:
#     """
#     Extremely lean pipeline. Only extracts nodes, builds graph, 
#     calculates properties, and outputs to JSON/Console.
#     """
#     from src.text_processor   import load_book
#     from src.node_extractor   import extract_all_nodes
#     from src.graph_builder    import build_multiplex_graph
#     from src.graph_properties import compute_all_properties

#     # ── 1. Load ────────────────────────────────────────────────────────────────
#     logger.info(f"Loading text: {book_path}")
#     doc = load_book(book_path, title=title)

#     # ── 2. Extract nodes ───────────────────────────────────────────────────────
#     logger.info("Extracting conceptual nodes...")
#     nodes, encoder = extract_all_nodes(
#         doc,
#         num_topics         = num_topics,
#         min_entity_freq    = min_entity_freq,
#         num_propositions   = num_propositions,
#     )

#     if not nodes:
#         logger.error("No nodes extracted — check your input file.")
#         sys.exit(1)

#     # ── 3. Build multiplex graph ───────────────────────────────────────────────
#     logger.info("Building multiplex semantic graph...")
#     mpg = build_multiplex_graph(
#         nodes,
#         doc,
#         sim_threshold = sim_threshold,
#     )

#     # ── 4. Compute graph properties ────────────────────────────────────────────
#     logger.info("Computing topological properties (Matrix Math)...")
#     properties = compute_all_properties(
#         mpg.G_agg,
#         mpg.layers["cooccurrence"],
#         mpg.layers["similarity"],
#         mpg.layers["discourse"],
#     )

#     book_title = title or Path(book_path).stem

#     # ── 5. Print Output Table ──────────────────────────────────────────────────
#     print("\n" + "="*60)
#     print(f" TOPOLOGICAL PROPERTIES: {book_title}")
#     print("="*60)
#     for k, v in sorted(properties.items()):
#         if isinstance(v, float):
#             print(f" {k:<45} | {v:.6f}")
#         else:
#             print(f" {k:<45} | {v}")
#     print("="*60 + "\n")

#     # ── 6. Persist JSON ────────────────────────────────────────────────────────
#     out_dir = Path(output_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)
#     slug    = book_title.replace(" ", "_").lower()[:40]
#     out_json = out_dir / f"{slug}_properties.json"
    
#     payload  = {
#         "title":      book_title,
#         "file_path":  str(book_path),
#         "properties": properties,
#     }
    
#     with open(out_json, "w") as f:
#         json.dump(payload, f, indent=2)
#     logger.info(f"Results successfully saved to '{out_json}'")

#     return payload


# # ── CLI ────────────────────────────────────────────────────────────────────────

# def main() -> None:
#     ap = argparse.ArgumentParser(
#         description="Literary Readability Graph Framework (JSON Extractor)",
#         formatter_class=argparse.RawDescriptionHelpFormatter,
#     )
#     ap.add_argument("book", nargs="?",
#                     help="Path to book file (.txt / .pdf / .epub)")
#     ap.add_argument("--title",       default=None,    help="Book title (optional)")
#     ap.add_argument("--out",         default="output", help="Output directory")
#     ap.add_argument("--topics",      default="auto",
#                     help="Number of topic clusters ('auto' or integer)")
#     ap.add_argument("--sim",         type=float, default=0.40,
#                     help="Similarity threshold for Layer-2 edges")
#     ap.add_argument("--min-entity-freq", type=int, default=2,
#                     help="Minimum entity frequency to include")
#     ap.add_argument("--propositions", type=int, default=50,
#                     help="Number of salient propositions to extract")

#     args = ap.parse_args()

#     if args.book:
#         num_topics = int(args.topics) if args.topics != "auto" else "auto"
#         run_pipeline(
#             book_path         = args.book,
#             title             = args.title,
#             output_dir        = args.out,
#             sim_threshold     = args.sim,
#             num_topics        = num_topics,
#             min_entity_freq   = args.min_entity_freq,
#             num_propositions  = args.propositions,
#         )
#     else:
#         ap.print_help()


# if __name__ == "__main__":
#     main()
#     main()

"""
main.py – Literary Readability Graph Framework  |  Fast JSON Batch Extractor

Usage
-----
  # Analyse a single book
  python main.py path/to/book.txt

  # Analyse an entire folder of 20+ books (Outputs 20 JSONs)
  python main.py path/to/book_folder/ --out results/
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  —  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

# ── Path setup ─────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))


def run_pipeline(
    book_path:        str,
    title:            str | None   = None,
    output_dir:       str          = "output",
    # node-extraction knobs
    sim_threshold:    float = 0.40,
    num_topics:       str   = "auto",
    min_entity_freq:  int   = 2,
    num_propositions: int   = 50,
) -> dict:
    """
    Extremely lean pipeline. Only extracts nodes, builds graph, 
    calculates properties, and outputs to JSON/Console.
    """
    from src.text_processor   import load_book
    from src.node_extractor   import extract_all_nodes
    from src.graph_builder    import build_multiplex_graph
    from src.graph_properties import compute_all_properties

    # ── 1. Load ────────────────────────────────────────────────────────────────
    logger.info(f"Loading text: {book_path}")
    doc = load_book(book_path, title=title)

    # ── 2. Extract nodes ───────────────────────────────────────────────────────
    logger.info("Extracting conceptual nodes...")
    nodes, encoder = extract_all_nodes(
        doc,
        num_topics         = num_topics,
        min_entity_freq    = min_entity_freq,
        num_propositions   = num_propositions,
    )

    if not nodes:
        logger.error(f"No nodes extracted for {book_path} — skipping.")
        return {} # Changed from sys.exit(1) so batch processing doesn't crash

    # ── 3. Build multiplex graph ───────────────────────────────────────────────
    logger.info("Building multiplex semantic graph...")
    mpg = build_multiplex_graph(
        nodes,
        doc,
        sim_threshold = sim_threshold,
    )

    # ── 4. Compute graph properties ────────────────────────────────────────────
    logger.info("Computing topological properties (Matrix Math)...")
    properties = compute_all_properties(
        mpg.G_agg,
        mpg.layers["cooccurrence"],
        mpg.layers["similarity"],
        mpg.layers["discourse"],
    )

    book_title = title or Path(book_path).stem

    # ── 5. Print Output Table ──────────────────────────────────────────────────
    print("\n" + "="*60)
    print(f" TOPOLOGICAL PROPERTIES: {book_title}")
    print("="*60)
    for k, v in sorted(properties.items()):
        if isinstance(v, float):
            print(f" {k:<45} | {v:.6f}")
        else:
            print(f" {k:<45} | {v}")
    print("="*60 + "\n")

    # ── 6. Persist JSON ────────────────────────────────────────────────────────
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug    = book_title.replace(" ", "_").lower()[:40]
    out_json = out_dir / f"{slug}_properties.json"
    
    payload  = {
        "title":      book_title,
        "file_path":  str(book_path),
        "properties": properties,
    }
    
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"Results successfully saved to '{out_json}'")

    return payload


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Literary Readability Graph Framework (JSON Batch Extractor)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("input_path", nargs="?",
                    help="Path to a single book file OR a folder containing multiple books")
    ap.add_argument("--title",       default=None,    help="Book title (ignored if processing a folder)")
    ap.add_argument("--out",         default="output", help="Output directory for JSONs")
    ap.add_argument("--topics",      default="auto",
                    help="Number of topic clusters ('auto' or integer)")
    ap.add_argument("--sim",         type=float, default=0.40,
                    help="Similarity threshold for Layer-2 edges")
    ap.add_argument("--min-entity-freq", type=int, default=2,
                    help="Minimum entity frequency to include")
    ap.add_argument("--propositions", type=int, default=50,
                    help="Number of salient propositions to extract")

    args = ap.parse_args()

    if not args.input_path:
        ap.print_help()
        sys.exit(0)

    input_path = Path(args.input_path)
    num_topics = int(args.topics) if args.topics != "auto" else "auto"

    if input_path.is_file():
        # --- Process a single file ---
        run_pipeline(
            book_path         = str(input_path),
            title             = args.title,
            output_dir        = args.out,
            sim_threshold     = args.sim,
            num_topics        = num_topics,
            min_entity_freq   = args.min_entity_freq,
            num_propositions  = args.propositions,
        )

    elif input_path.is_dir():
        # --- Process an entire folder batch ---
        valid_extensions = {".txt", ".pdf", ".epub"}
        files_to_process = [f for f in input_path.iterdir() if f.is_file() and f.suffix.lower() in valid_extensions]
        
        if not files_to_process:
            logger.warning(f"No valid text files ({', '.join(valid_extensions)}) found in {input_path}")
            sys.exit(0)

        logger.info(f"Found {len(files_to_process)} books in directory. Starting batch process...")
        
        successful = 0
        for i, file_path in enumerate(files_to_process, 1):
            logger.info(f"\n[{i}/{len(files_to_process)}] Processing: {file_path.name}")
            try:
                run_pipeline(
                    book_path         = str(file_path),
                    title             = None, # Force using the filename so we don't name all 20 books the same thing
                    output_dir        = args.out,
                    sim_threshold     = args.sim,
                    num_topics        = num_topics,
                    min_entity_freq   = args.min_entity_freq,
                    num_propositions  = args.propositions,
                )
                successful += 1
            except Exception as e:
                logger.error(f"Failed to process '{file_path.name}'. Error: {e}")
                logger.debug(traceback.format_exc()) # Will hide massive tracebacks unless in debug mode
        
        logger.info(f"\nBatch processing complete! Successfully generated properties for {successful}/{len(files_to_process)} books.")

    else:
        logger.error(f"Input path '{input_path}' does not exist.")
        sys.exit(1)


if __name__ == "__main__":
    main()