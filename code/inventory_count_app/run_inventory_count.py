"""Batch inventory classification/counting entrypoint.

This command builds an inventory catalog from the Excel workbook, then runs an
open-vocabulary detection pipeline intended for YOLOE + SigLIP + SAM3 + OCR.
The heavy model integrations are optional adapters: when weights/packages are
missing, the command fails clearly instead of fabricating detections.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from inventory_count.catalog import build_catalog
from inventory_count.env import configure_runtime_env, repo_root
from inventory_count.pipeline import PipelineConfig, run_pipeline
from inventory_count.reference_preprocess import with_preprocessed_references


def _needs_cv_reference_generation(catalog, output_dir: Path, max_items: int) -> bool:
    checked = 0
    for item in catalog.items:
        if not item.example_image:
            continue
        source = Path(item.example_image)
        if not (output_dir / source.name).exists():
            return True
        checked += 1
        if max_items > 0 and checked >= max_items:
            return False
    return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inventory classification and counting")
    parser.add_argument("--catalog-xlsx", required=True, type=Path, help="Inventory workbook path")
    parser.add_argument("--image", type=Path, help="Image file or directory containing warehouse photos")
    parser.add_argument("--image-dir", type=Path, help="Backward-compatible alias for --image; accepts a file or directory")
    parser.add_argument("--image-file", type=Path, help="Backward-compatible alias for --image; accepts a file")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory")
    parser.add_argument("--catalog-image-dir", type=Path, default=repo_root() / "data" / "inventory_dataset" / "catalog_images", help="Shared directory for Excel example images")
    parser.add_argument("--catalog-cv-image-dir", type=Path, default=repo_root() / "data" / "inventory_dataset" / "catalog_images_cv", help="Shared directory for SAM+padded+binary reference copies")
    parser.add_argument("--use-cv-reference-images", action="store_true", help="Use SAM+padded+binary copies for SigLIP reference matching")
    parser.add_argument("--cv-reference-max-items", default=0, type=int, help="Limit CV reference generation; 0 means all")
    parser.add_argument("--cv-reference-padding", default=0.18, type=float, help="Padding ratio for CV reference crops")
    parser.add_argument("--cv-reference-strip-variants", default=0, type=int, help="Additional horizontal strip CV variants per reference image")
    parser.add_argument("--siglip-cache", type=Path, default=repo_root() / ".cache" / "inventory_count" / "catalog_siglip_embeddings.npz", help="Shared SigLIP catalog embedding cache")
    parser.add_argument("--sheet-name", default="Sheet1", help="Workbook sheet containing inventory records")
    parser.add_argument("--yoloe-weights", default=str(repo_root() / "models" / "yoloe" / "yoloe-11s-seg.pt"), help="YOLOE weights path or model name")
    parser.add_argument("--siglip-model", default="google/siglip-base-patch16-224", help="SigLIP model name or local model path")
    parser.add_argument("--sam3-module", default="", help="Optional import path for a SAM3 adapter module")
    parser.add_argument("--detector-mode", default="yoloe", choices=["yoloe", "sam3-only"], help="Use YOLOE candidates or SAM3 text-concept candidates")
    parser.add_argument("--sam3-prompts", default="hammer,tool,sledgehammer", help="Comma-separated English prompts for --detector-mode sam3-only")
    parser.add_argument("--sam3-threshold", default=0.25, type=float, help="SAM3 concept score threshold")
    parser.add_argument("--sam3-mask-threshold", default=0.5, type=float, help="SAM3 concept mask threshold")
    parser.add_argument("--sam3-min-area-ratio", default=0.005, type=float, help="Drop SAM3-only candidates smaller than this bbox/image area ratio")
    parser.add_argument("--sam3-max-area-ratio", default=0.85, type=float, help="Drop SAM3-only candidates larger than this bbox/image area ratio")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Inference device")
    parser.add_argument("--tile-size", default=1280, type=int, help="Tile size for large images")
    parser.add_argument("--tile-overlap", default=0.15, type=float, help="Tile overlap ratio")
    parser.add_argument("--resize-long-side", default=0, type=int, help="Resize image long side before inference; 0 keeps original size")
    parser.add_argument("--conf-threshold", default=0.25, type=float, help="YOLOE confidence threshold")
    parser.add_argument("--spec-threshold", default=0.62, type=float, help="Minimum score for automatic spec selection")
    parser.add_argument("--ambiguous-margin", default=0.08, type=float, help="Top-2 spec score margin")
    parser.add_argument("--prompt-batch-size", default=32, type=int, help="Number of YOLOE text prompts per detection pass")
    parser.add_argument("--class-agnostic-iou", default=0.0, type=float, help="Deduplicate boxes across labels above this IoU; 0 disables")
    parser.add_argument("--containment-threshold", default=0.0, type=float, help="Deduplicate nested boxes when intersection/min-area exceeds this value; 0 disables")
    parser.add_argument("--visual-candidate-scope", default="detected_name", choices=["detected_name", "global"], help="SigLIP rerank scope for each detection")
    parser.add_argument("--ocr-policy", default="always", choices=["always", "review", "never"], help="When to run OCR on detected crops")
    parser.add_argument("--ocr-max-variants", default=0, type=int, help="Max OCR preprocessing variants; 0 means all")
    parser.add_argument("--fast-mode", action="store_true", help="Prefer 1-10s/image by keeping full-res tiles, disabling inline OCR, and deduplicating labels")
    parser.add_argument("--max-images", default=0, type=int, help="Limit photos for smoke tests; 0 means all")
    parser.add_argument("--catalog-only", action="store_true", help="Only extract catalog and stop")
    parser.add_argument("--allow-missing-models", action="store_true", help="Write catalog outputs even if model deps are missing")
    parser.add_argument("--require-sam3", action="store_true", help="Fail unless a SAM3 adapter is configured")
    parser.add_argument("--require-ocr", action="store_true", help="Fail unless an OCR backend is available")
    return parser.parse_args()


def main() -> int:
    configure_runtime_env()
    args = parse_args()
    image_inputs = [value for value in (args.image, args.image_dir, args.image_file) if value is not None]
    if not args.catalog_only:
        if not image_inputs:
            raise SystemExit("Provide --image with either an image file or a directory")
        if len(image_inputs) > 1:
            raise SystemExit("Use only one image input: --image, --image-dir, or --image-file")
        image_input = image_inputs[0]
        if not image_input.exists():
            raise SystemExit(f"Image input not found: {image_input}")
        if image_input.is_file():
            args.image_file = image_input
            args.image_dir = None
        elif image_input.is_dir():
            args.image_dir = image_input
            args.image_file = None
        else:
            raise SystemExit(f"Image input is neither file nor directory: {image_input}")
    if args.fast_mode:
        if args.ocr_policy == "always":
            args.ocr_policy = "never"
        if args.ocr_max_variants == 0:
            args.ocr_max_variants = 1
        if args.class_agnostic_iou == 0.0:
            args.class_agnostic_iou = 0.85
        if args.containment_threshold == 0.0:
            args.containment_threshold = 0.82
        if args.visual_candidate_scope == "detected_name":
            args.visual_candidate_scope = "global"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    catalog = build_catalog(args.catalog_xlsx, args.catalog_image_dir, sheet_name=args.sheet_name)
    if args.use_cv_reference_images:
        segmenter = None
        if args.sam3_module and _needs_cv_reference_generation(catalog, args.catalog_cv_image_dir, args.cv_reference_max_items):
            import importlib

            module = importlib.import_module(args.sam3_module)
            segmenter = module.SAM3Adapter()
        catalog = with_preprocessed_references(
            catalog,
            args.catalog_cv_image_dir,
            segmenter=segmenter,
            padding_ratio=args.cv_reference_padding,
            strip_variants=args.cv_reference_strip_variants,
            max_items=args.cv_reference_max_items,
        )
    catalog.save(args.output_dir / "catalog.json")

    if args.catalog_only:
        print(f"Catalog written: {args.output_dir / 'catalog.json'}")
        print(f"Items: {len(catalog.items)}; unique names: {len(catalog.by_name)}")
        return 0

    config = PipelineConfig(
        catalog=catalog,
        image_dir=args.image_dir,
        image_file=args.image_file,
        output_dir=args.output_dir,
        yoloe_weights=args.yoloe_weights,
        siglip_model=args.siglip_model or None,
        siglip_cache_path=args.siglip_cache,
        sam3_module=args.sam3_module or None,
        detector_mode=args.detector_mode,
        sam3_prompts=args.sam3_prompts,
        sam3_threshold=args.sam3_threshold,
        sam3_mask_threshold=args.sam3_mask_threshold,
        sam3_min_area_ratio=args.sam3_min_area_ratio,
        sam3_max_area_ratio=args.sam3_max_area_ratio,
        device=args.device,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        resize_long_side=args.resize_long_side,
        conf_threshold=args.conf_threshold,
        spec_threshold=args.spec_threshold,
        ambiguous_margin=args.ambiguous_margin,
        max_images=args.max_images,
        prompt_batch_size=args.prompt_batch_size,
        class_agnostic_iou=args.class_agnostic_iou,
        containment_threshold=args.containment_threshold,
        visual_candidate_scope=args.visual_candidate_scope,
        ocr_policy=args.ocr_policy,
        ocr_max_variants=args.ocr_max_variants,
        allow_missing_models=args.allow_missing_models,
        require_sam3=args.require_sam3,
        require_ocr=args.require_ocr,
    )
    run_pipeline(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
