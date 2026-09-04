from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inventory_count.catalog import build_catalog
from inventory_count.env import configure_runtime_env, repo_root
from inventory_count.models import YOLOEDetector
from inventory_count.reference_preprocess import with_preprocessed_references


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create SAM+padded+binary reference image copies")
    parser.add_argument("--catalog-xlsx", required=True, type=Path)
    parser.add_argument("--sheet-name", default="Sheet1")
    parser.add_argument("--catalog-image-dir", type=Path, default=repo_root() / "data" / "inventory_dataset" / "catalog_images")
    parser.add_argument("--output-dir", type=Path, default=repo_root() / "data" / "inventory_dataset" / "catalog_images_cv")
    parser.add_argument("--sam3-module", default="sam3_modelscope_adapter")
    parser.add_argument("--yoloe-weights", default=str(repo_root() / "models" / "yoloe" / "yoloe-11s-seg.pt"))
    parser.add_argument("--device", default="cuda", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--no-yoloe-proposal", action="store_true", help="Do not use YOLOE to crop single reference instances")
    parser.add_argument("--padding-ratio", type=float, default=0.18)
    parser.add_argument("--strip-variants", type=int, default=0, help="Additional horizontal strip CV variants per reference image")
    parser.add_argument("--max-items", type=int, default=1)
    parser.add_argument("--no-sam", action="store_true", help="Use only OpenCV crop/binarization without SAM")
    return parser.parse_args()


def main() -> int:
    configure_runtime_env()
    args = parse_args()
    catalog = build_catalog(args.catalog_xlsx, args.catalog_image_dir, sheet_name=args.sheet_name)
    segmenter = None
    if not args.no_sam:
        module = importlib.import_module(args.sam3_module)
        segmenter = module.SAM3Adapter()
    detector = None
    if not args.no_yoloe_proposal:
        detector = YOLOEDetector(args.yoloe_weights, catalog.names, args.device, conf_threshold=0.15)
    processed = with_preprocessed_references(
        catalog,
        args.output_dir,
        segmenter=segmenter,
        detector=detector,
        padding_ratio=args.padding_ratio,
        strip_variants=args.strip_variants,
        max_items=args.max_items,
    )
    processed.save(args.output_dir / "catalog_cv.json")
    print(f"CV reference catalog written: {args.output_dir / 'catalog_cv.json'}")
    print(f"Images written: {len(list(args.output_dir.glob('*.jpeg')))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
