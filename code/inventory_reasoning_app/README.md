# Inventory Reasoning App

## SAM white-background crops and MobileCLIP2-S4

The WebUI classifier selector preserves Qwen (local/API) and adds an independent
MobileCLIP2-S4 image + text prototype classifier. Qwen remains the default.
SAM mask pixels outside each instance are painted white and saved losslessly in
`crops/*.png`; `raw_crops/*.png` preserves the original rectangular crop.
The preview offers an original-crop disclosure. An invalid mask is never silently
replaced with an unmasked image. SAM false positives remain possible.

Install optional dependencies with the existing inventory Python environment:

```powershell
python -m pip install -r code/inventory_reasoning_app/requirements-mobileclip.txt
python code/inventory_reasoning_app/download_mobileclip.py
```

Official weights: https://huggingface.co/apple/MobileCLIP2-S4, revision
`6ded45853e73bf3d0d5ccd245c3493cdd694e015`. License is included beside the weights.
The tested runtime is OpenCLIP 3.3.0, timm 1.0.29, Torch 2.11.0+cu128.

Use the enhanced XLSX catalog and its paired `catalog_images_cv/catalog_cv.json`.
References are matched by exact name, specification and row. Original workbook
files are not modified. Offline English names and visual-attribute translations
are auditable in `mobileclip_classifier.py`; generated descriptions are auxiliary,
not ground truth. Unrecognized names require an English entry, not a remote API.

Image/text embeddings are independently averaged and normalized per name/spec.
The fused prototype is normalize(alpha * image + (1-alpha) * text), default 0.5.
Missing image references explicitly use text-only prototypes. Cache/audit files
live in `.cache/mobileclip2`; model/content/preprocessing changes invalidate the
cache, while alpha changes reuse image/text embeddings. The WebUI cache button
builds or validates the cache and reports missing references.

`POST /api/classify` selects `config.classifier_type` (`qwen` or `mobileclip2`);
`POST /api/qwen/classify` remains Qwen-only. MobileCLIP uses
`mobileclip_model_dir`, `mobileclip_alpha`, and `mobileclip_cache_dir`.
`POST /api/mobileclip/prototypes` builds/checks prototypes for the loaded catalog.
Results include `top5`, cosine `fusion_score`, `prototype_source` and
`classification_confirmed`. Cosines are not probabilities: all MobileCLIP
predictions require review until independently calibrated. Object count does
not mean its class/specification is confirmed. Qwen end-to-end remains unchanged.

Acceptance commands (no warehouse images sent to remote services):

```powershell
python -m unittest discover -s code/inventory_reasoning_app/tests -p test_mobileclip_contract.py
python code/inventory_reasoning_app/tests/accept_mobileclip.py sam
# Review contact sheets and freeze labels.json before evaluation.
python code/inventory_reasoning_app/tests/accept_mobileclip.py evaluate
```

See `outputs/mobileclip_acceptance/` for the fixed six-image acceptance results.
Fusion did not outperform image-only retrieval on this small engineering sample.

This is an isolated SAM3 + SigLIP + Qwen3.5-4B int8 prototype. It does not replace
`code/inventory_count_app`.

## Single Image

```powershell
python code\inventory_reasoning_app\run_reasoning_count.py `
  --catalog-xlsx "F:\密集库\data\inventory_dataset\catalogs\密集库物资种类管理(2).xlsx" `
  --image "F:\密集库\test\1.jpeg" `
  --output-dir "F:\密集库\outputs\reasoning_qwen_1"
```

## Directory

```powershell
python code\inventory_reasoning_app\run_reasoning_count.py `
  --catalog-xlsx "F:\密集库\data\inventory_dataset\catalogs\密集库物资种类管理(2).xlsx" `
  --image "F:\密集库\data\inventory_dataset\images\密集库" `
  --output-dir "F:\密集库\outputs\reasoning_batch" `
  --max-images 5
```

## Outputs

- `reasoning_detections.jsonl`
- `reasoning_count.xlsx`
- `annotations/*.jpg`
- `crops/*.jpg`
- `masks/*.png`
- `run_manifest.json`

Qwen is constrained to choose from SigLIP top-K catalog candidates. If Qwen does
not return parseable JSON, the runner keeps the SigLIP top-1 result but marks it
as `review_required`.

## WebUI

```powershell
python code\inventory_reasoning_app\web_app.py --port 7860
```

Open `http://127.0.0.1:7860`.

The WebUI uses only the Excel text catalog for Qwen classification. It does not
use SigLIP or Excel reference images.

The default enhanced catalog includes a `Qwen视觉判别描述` column. Classification
loads it progressively in two inference stages: a compact name-only shortlist,
then a detail pass containing only the top candidate names, their specs, and
their visual descriptions. This keeps the prompt small while using the richer
descriptions for the final name/spec decision.

End-to-end recognition uses the same progressive strategy on the whole image:
the first pass proposes boxes and candidate names, and the second pass loads
only those names' specs and visual descriptions to refine boxes and produce the
final classification.

## Qwen Backend

The text-prompt classifier supports four Qwen backends:

- `transformers`: default local int8 backend using the existing local model.
- `siliconflow`: optional remote vision API backend; no local Qwen weights are loaded while selected.
- `vllm`: optional local CUDA inference backend.
- `auto`: try `vllm` first, then fall back to `transformers`.

SiliconFlow uses `Qwen/Qwen3.6-35B-A3B` by default. Keep the API key out of
`webui_config.json`; provide it through the WebUI password field or the process
environment:

```powershell
$env:SILICONFLOW_API_KEY = "your-api-key"
$env:SILICONFLOW_MODEL = "Qwen/Qwen3.6-35B-A3B"
$env:SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"
python code\inventory_reasoning_app\web_app.py --port 7860
```

CLI example:

```powershell
python code\inventory_reasoning_app\run_text_prompt_count.py `
  --catalog-xlsx "F:\密集库\data\inventory_dataset\catalogs\密集库物资种类管理(2).xlsx" `
  --image "F:\密集库\test\1.jpeg" `
  --output-dir "F:\密集库\outputs\text_prompt_vllm" `
  --qwen-backend vllm
```

If vLLM is not installed in the active environment, select `transformers` in the
WebUI or pass `--qwen-backend transformers`.
