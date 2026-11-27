# Inventory Reasoning App

## 当前盘库清单与迁移

WebUI 默认使用工程根目录下 `data/密集库1-8库.xlsx` 的 `Sheet2`。
物资记录的名称、规格、数量、库位和照片索引以此表为准；照片通过工作簿
内部关系按库位关联，照片是库位参考，不证明画面里每件物资的分类或数量。
无照片的库位保持无照片。系统不会修改原始工作簿。

`test/Excel_参考图/` 存放从该表无损提取的 56 张库位照片，`test/2026-11-10_相机/`、`test/2026-11-11_相机/` 存放按库位命名的采集照片及原始记录，`test/2026-11-11-2_相机/` 存放含 RGB（`2592x1944`）与配对深度图 `<库位>_depth.png`（`640x400`，`16UC1` 毫米）的 64 个库位数据，来源见各目录 `图片索引.json`。原来的 `test/2.1.1.png` 等 28 条路径仍保留，便于旧代码使用。1 号柜有采集照片，但此 Excel 没有对应参考图。详见 `test/图片使用说明.md`。
最新版照片对比直接从 XLSX 读取对应库位内嵌图，不会借用其他库位的图片。
导出工具 `scripts/export_test_images.py` 默认只检查，使用
`--execute` 时不会覆盖已有文件，也不会删除旧文件。

配置中的目录、测试图片、模型和输出路径相对于工程根目录解析，与启动目录
无关。文件如果是工程目录外的自定义绝对路径，仍可使用，但需要自行迁移
或重新设置。迁移时需同时复制代码、上述 XLSX、所需模型以及测试或实际图片。
不同操作系统/CPU 架构的 Python 环境不可直接复用；Ubuntu/Jetson 需自行安装
兼容该设备的 Python、PyTorch、CUDA 等依赖，并实际验证。Windows 的 BAT
仅适用于 Windows。在工程根目录启动（使用目标机器已安装的兼容环境）：

```bash
python code/inventory_reasoning_app/web_app.py --host 127.0.0.1 --port 7860
```

清单为有限类别集合，表中没有的物资可能被误归类；名称、规格和库位结果均
仅为候选，必须人工复核，数量不自动代表当前库存或 RFID 盘点结果。

## SAM 提示词和面积下限

WebUI 的默认通用提示词为 `equipment,package`，最小面积为 `0.002`，表示候选
**边界框**占整张图片面积的下限，而不是掩码面积或置信度。可在界面直接调整，
例如小件漏检时尝试更小的值；候选及误检也可能明显增加。下拉框保留“原完整
prompts（兼容）”以及自定义模式，切换提示词不会自动更改当前面积设置。

默认值是依据现有 28 张库位图片的有限对照选出的折中，见
`outputs/sam_all_location_probe/测试报告.md`。当输入图片存在配对深度图（如 `test/2026-11-11-2_相机/<库位>_depth.png`）且启用“启用 Depth 深度图 + 层位前景 ROI 分割”（默认开启，`use_depth_roi=True`）时，`depth_roi.py` 会将 `640x400` 深度图按等比例像素缩放到 `2592x1944` RGB 分辨率，并结合库位编号（`<柜>.<层>.<格>`，如 `2.1.2` 为一层、`1.2.1` 为二层）的层位窗口与前景深度阈值分割出当前层前景掩码，自动过滤穿透货架看到的后排背景货架及非当前层区域；无深度图的旧图片自动回退原流程。包装掩码不证明包装内部物品，候选覆盖不等同于分割准确率。无照片库位不能参与此次图像测试。

WebUI 的 SAM 参数由所有候选分类器共用，面积等参数位于“高级分割参数”。
候选分类设置会随 Qwen / MobileCLIP2 的选择切换；Qwen 的本地和 API 字段
也按运行方式显示。MobileCLIP2 模式仍可展开“Qwen 端到端设置”，因为
端到端识别始终使用 Qwen，不会切换成 MobileCLIP2。切换面板不会清空未保存的输入。

## 后端候选 + MobileCLIP 测试

`backend_presence_test.py` 是按**后端每一种物资**逐项检查的测试入口：先用
SAM 分割 Excel 中指定的照片，再将后端名称原文与每张白底候选图计算图文余弦
相似度。每一种物资分别输出最高分及是否达到阈值；不输出清单外物品。
即使同一张候选图对多个名称都达到阈值，也只是共享证据并标为复核，不能认定
多个物品都存在；不同 SAM 提示词产生的重叠候选也不能作为数量。

下面是以 Excel 的 2.1.1 照片和六个模拟后端物资为例，输出目录必须是新目录：

```bash
python code/inventory_reasoning_app/backend_presence_test.py \
  --backend-json code/inventory_reasoning_app/tests/backend_presence_2_1_1.mock.json \
  --workbook-cell E2 --output outputs/presence_test_new --threshold 0.25
```

这个输入 JSON 是模拟/适配格式，不代表真实后端协议；不连接后端、不写库存。
阈值 0.25 未校准，`candidate_found` 是待复核候选，`not_detected` 不代表
物资不存在。WebUI 的“后端清单逐项匹配（模拟）”复用这一逐项名称匹配逻辑；
其模拟清单从当前已加载目录按库位生成，也可以编辑返回的 JSON，尚未连接真实后端。

WebUI 操作：选择该模式，输入库位并点击“获取模拟清单”，加载对应图片、运行
SAM，然后点击“匹配清单物品”。它使用全部有效白底候选，不受预览中复选框影响；
MobileCLIP2 仅比较物品名称原文与候选图片，融合权重与图像原型不参与此模式。
每项显示最高余弦相似度和最相似裁剪（即使未达阈值），同一裁剪被多个名称使用
时提示复核。仅当图片与目录中唯一库位原图的内容一致才显示已核验；已知其他库位
的原图会被拒绝，自行上传或修改的图片可能无法核验，需人工确认。
结果仅在当前页面保留，不写后端、不检测清单外物资，也不能确认规格或数量。

`backend_inventory_test.py` 是旧的逐候选 Top-1 入口，保留供对照：

`backend_inventory_test.py` 是独立测试入口，不会调用后端，也不会更改库存。
给它一份已由调用方适配的 JSON，例如
`tests/backend_items.mock.json`（这是模拟数据，**不是已确认的后端协议**）。
JSON 只需 `items` 数组，每项有 `name`，可选 `spec` 与 `item_id`。
名称/规格与当前表格精确对应；未指定规格时按名称匹配全部表内规格，但不确认
物品尺寸。后端名称或规格无法映射时明确报错，不会扩大到完整表格。

在工程根目录运行（使用已安装的项目 Python 环境）：

```bash
python code/inventory_reasoning_app/backend_inventory_test.py \
  --backend-json code/inventory_reasoning_app/tests/backend_items.mock.json \
  --image test/2.1.1.png --prompts "rope" --threshold 0.25
```

也可以用 `--crops crop1.png crop2.png` 传入已有的 SAM 白底图，代替
`--image`。在后端限定的物资原型里排名，分数大于或等于阈值才输出；低于阈值
的候选不生成未知物品反馈。空后端列表不启动模型。输出是待复核候选，不写入
后端、也不代表物品数量或规格已确认。

阈值默认 0.25 仅作测试占位，分数是未校准的余弦相似度，不是置信概率；
必须用实际场景带正负标签的样本校准。当前表格只提供库位照片而没有经过核实的
单品原型，部分中文文本原型也未校准。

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

For the current inventory workbook, location photos may contain multiple items
and are not used as single-item image prototypes. MobileCLIP falls back to
text-only prototypes. For names lacking a reviewed English phrase it uses Chinese
text with an explicit warning; this model's performance on those phrases has not
been calibrated. The legacy enhanced catalog retains its exact row/name/spec
reference-image mapping. No runtime translation API is used.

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

Unit test command (no warehouse images sent to remote services):

```powershell
python -m unittest discover -s code/inventory_reasoning_app/tests -p test_mobileclip_contract.py
```

The legacy `accept_mobileclip.py` and `accept_webui_mobileclip.py` were tied
to the deleted `test/1.jpeg`–`test/6.jpeg` images and cannot reproduce their
old evaluations using the new location images; do not reuse their old labels.
The old acceptance output was removed during the requested cleanup. Prior
results do not establish accuracy for the current inventory workbook.

The sections below describe the older SigLIP-based CLI, which is separate from
the current WebUI and should not be assumed to support the new workbook.

## Single Image

```powershell
python code\inventory_reasoning_app\run_reasoning_count.py `
  --catalog-xlsx "data/inventory_dataset/catalogs/密集库物资种类管理(2).xlsx" `
  --image "test/2.1.1.png" `
  --output-dir "outputs/reasoning_qwen_1"
```

## Directory

```powershell
python code\inventory_reasoning_app\run_reasoning_count.py `
  --catalog-xlsx "data/inventory_dataset/catalogs/密集库物资种类管理(2).xlsx" `
  --image "data/inventory_dataset/images/密集库" `
  --output-dir "outputs/reasoning_batch" `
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

The WebUI uses the current Excel catalog in two progressive Qwen stages:
a compact name shortlist and a detail pass for the shortlisted specifications.
The current inventory workbook has no generated visual-description column.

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
  --catalog-xlsx "data/密集库1-8库.xlsx" `
  --sheet-name "Sheet2" `
  --image "test/2.1.1.png" `
  --output-dir "outputs/text_prompt_vllm" `
  --qwen-backend vllm
```

If vLLM is not installed in the active environment, select `transformers` in the
WebUI or pass `--qwen-backend transformers`.

## 固定机位照片变化对比（试验功能）

选择“照片变化对比（固定机位）”，选择一个已有参考图的库位，分别手动选择上次盘库和最新采集的图片。检查两张图上的红框，确认同库位、同机位后开始比较。可在该库位的历史列表中重新打开记录。不会自动把最新照片设为基准，也不会调用 Qwen、联网服务或真实库存后端。

预设框见 `code/inventory_reasoning_app/lower_shelf_rois.json`，依照最新工作簿的 56 张库位照片及编号中间段的层数设置。当上次照片或最新照片存在配对深度图（`<库位>_depth.png`，或通过 `test/*_相机/图片索引.json` SHA-256 自动匹配）且启用 Depth 前景 ROI 时，系统会将 `640x400` 深度图缩放对齐到 RGB 分辨率，按柜号/层号/格号窗口与前景深度提取当前层紧致 ROI 掩码及外接框（覆盖旧固定框，并在预览图和标注图中绘制青色前景轮廓与橙色库位边界框），用于 ECC/SIFT 配准、像素变化掩码裁剪和 SAM3 候选过滤（含 1 号柜 `1.1.*` / `1.2.*` 等相机同机位对比）。经用户确认，`6.2.2`、`8.2.1`–`8.2.4` 也允许对比，但其参考图存在截断或过曝，页面和结果会保留警示，只能比较可见区域。固定矩形在透视重叠场景下不能保证完全排除邻层，部分高件也可能超出红框，请使用前仔细检查。

默认在配准或参考图位置核验未通过后继续 SAM 和 MobileCLIP，尝试曝光增强后的对齐；若尝试失败则使用缩放后的原位置。原始照片不变，页面会明确标注对齐未核验及具体原因，最终状态为不可靠，不能把输出当作库存增减或“无变化”结论。取消“配准检查未通过时仍继续”可恢复严格阻断。数据损坏、已知图片所属库位不匹配、缺少已确认固定框和实际运行错误仍不会被当成有效比较。参考图直接读取该版本工作簿，若文件内容变化，固定框须重新核对。

程序先将两张图对齐，然后分阶段运行本地 SAM3 和 MobileCLIP2-S4 图像编码；画面差异及候选对应仅给出疑似新增、移除、移动或方向不明的变化，不识别物品名称，不确认库存数量。参数是未经真实场景校准的实验阈值，不是概率；漏分割、遮挡、反光和邻层物品都可能造成误报或漏报，结果必须人工复核。没有发现明显变化也不代表库存完全一致。

实体对比流程优先匹配两次 SAM 掩码对应的白底候选，批量提取图像特征；变化图中的红、绿轮廓来自 SAM 候选，不再把原始画面差异直接画成物品框。SAM 本身可能把一个物品拆成多块，或把货架等背景误分割为候选，因此轮廓不等于已确认的完整物品。拆分、合并、被库位边界截断或找不到可靠对应的候选在页面列为待复核；不能归属候选的画面差异也只作提醒，需查看原图。

可调整 MobileCLIP 批大小（默认 4），显存不足时自动减小批次；SAM 与 MobileCLIP 不同时常驻显存。系统只缓存用户手动选择的上次照片的分割结果和图像特征，不自动替换基准；原图、固定框、分割参数、模型文件、关键处理代码或依赖版本变化会使缓存失效。模型文件首次指纹计算可能较慢，后续相同条件下可跳过对上次照片的分割和编码。缓存存于工程内 `.cache/photo_change_refs`，磁盘不足时可在服务停止后清理，不影响原图和历史记录。

配准优先使用 ECC，并对非完全相同的两图额外核对货架背景特征；当原方法失败时，会尝试 SIFT 特征定位、稳健拟合和 ECC 精化。小幅画幅比例差异可尝试配准，但仍需满足 ECC、旋转、位移、背景特征和固定框可见范围条件。ECC 路径保留原来的平移定义；带缩放的特征路径使用图像中心位移衡量，记录中会标明方法。对能与工作簿原图字节完全匹配的照片，如已知属于其他库位则拒绝；这不能识别所有重新编码或未知来源的错库位照片。用户仍必须检查两图同库位和同机位。特征门槛依据现有样本初步设定，并非经独立数据校准的置信概率。

每次完成或无法可靠比较的记录写入 `outputs/photo_change_runs/<记录号>/`，包含字节不变的两张原始图片副本（`.original`）、预览 PNG、标注图（如有）和相对路径形式的 `result.json`。不会覆盖源照片或旧记录。可用 `tests/test_photo_change.py` 运行基础检查，隔离验收脚本位于 `tests/accept_photo_change_*`。本功能使用已有 SAM3、MobileCLIP2-S4 权重，Python 环境还需安装 `requirements-mobileclip.txt` 中的 scipy；不需新模型下载。
