# 物资分类计数管线

离线批量处理入口：

```powershell
.\scripts\activate_inventory.ps1
python run_inventory_count.py `
  --catalog-xlsx "F:\密集库\data\inventory_dataset\catalogs\密集库物资种类管理(2).xlsx" `
  --image "F:\密集库\data\inventory_dataset\images\密集库" `
  --output-dir "F:\密集库\outputs\inventory_count" `
  --require-sam3 `
  --sam3-module sam3_modelscope_adapter
```

当前实现包含：

- 从 Excel 抽取物资名称、规格型号、货架位置和内嵌样例图。
- 按物资名称建立一级类目，按名称 + 规格型号建立二级规格候选。
- 对规格文本提取尺寸、单位、材质、型号等 token。
- YOLOE 检测适配层，使用 `ultralytics.YOLOE`。
- SigLIP 样例图 embedding 预计算和缓存。
- OCR 适配层，优先使用 PaddleOCR；不确定规格进入待复核。
- SAM3 ModelScope adapter：`sam3_modelscope_adapter`。
- 输出 `inventory_count.xlsx`、`detections.jsonl`、`annotations/*.jpg`、`masks/*.png` 和 `run_manifest.json`。

## 目录结构

```text
F:\密集库
├─ code\inventory_count_app      # 源码、脚本、测试、说明
├─ data\inventory_dataset        # Excel 目录、仓库照片、统一样例图、原始压缩包
├─ models                        # YOLOE、SAM3、MobileCLIP 等模型文件
├─ outputs                       # 正式输出结果
├─ .venv_inventory               # Python venv
├─ .cache                        # 本项目工具缓存
├─ scripts\activate_inventory.ps1 # 根目录兼容激活脚本
└─ run_inventory_count.py         # 根目录兼容入口
```

Excel 内嵌的物资对比样例图统一导出到：

```text
F:\密集库\data\inventory_dataset\catalog_images
```

SigLIP 对比 embedding 统一缓存到：

```text
F:\密集库\.cache\inventory_count\catalog_siglip_embeddings.npz
```

每个 `--output-dir` 只保存本次运行结果，不再额外生成 `catalog_images` 或 `cache`。

## SAM + CV 样例图实验

识别效果不稳定时，可以先只对 1 张 Excel 样例图生成 SAM3 分割、padding 裁剪、灰度二值化副本：

```powershell
python code\inventory_count_app\scripts\preprocess_reference_images.py `
  --catalog-xlsx "F:\密集库\data\inventory_dataset\catalogs\密集库物资种类管理(2).xlsx" `
  --max-items 1 `
  --sam3-module sam3_modelscope_adapter
```

生成目录：

```text
F:\密集库\data\inventory_dataset\catalog_images_cv
```

要让主流程使用这些 CV 样例图做 SigLIP 对比，增加：

```powershell
--use-cv-reference-images --cv-reference-max-items 1
```

## 1-10 秒快速配置

测试机 RTX 4060 8GB 上，单张 4032x3024 原图使用 YOLOE + SigLIP + SAM3、关闭内联 OCR 的处理时间为 8.48 秒，显存峰值约 2.4GB。严格控制在 1-10 秒时使用：

```powershell
.\scripts\activate_inventory.ps1
python run_inventory_count.py `
  --catalog-xlsx "F:\密集库\data\inventory_dataset\catalogs\密集库物资种类管理(2).xlsx" `
  --image "F:\密集库\data\inventory_dataset\images\密集库" `
  --output-dir "F:\密集库\outputs\inventory_count_fast" `
  --device cuda `
  --fast-mode `
  --require-sam3 `
  --sam3-module sam3_modelscope_adapter
```

`--fast-mode` 保持原图 tile 推理，不做缩图；默认关闭内联 OCR，并启用跨类别去重。规格文字识别建议作为第二阶段复核任务运行，否则 OCR 会把单图耗时推到约 10-12 秒。

## 图片输入

统一使用 `--image`。传入文件夹时批量处理；传入单张图片时只处理该图片。输出仍然包含 Excel、JSONL、标注图和 manifest：

```powershell
.\scripts\activate_inventory.ps1
python run_inventory_count.py `
  --catalog-xlsx "F:\密集库\data\inventory_dataset\catalogs\密集库物资种类管理(2).xlsx" `
  --image "F:\密集库\data\inventory_dataset\images\密集库\2026-06-30_163513.jpg" `
  --output-dir "F:\密集库\outputs\single_image" `
  --device cuda `
  --fast-mode `
  --require-sam3 `
  --sam3-module sam3_modelscope_adapter
```

需要在同一轮里做少量 OCR 复核时，可以显式覆盖：

```powershell
--ocr-policy review --ocr-max-variants 1
```

## 目录抽取验证

```powershell
.\scripts\activate_inventory.ps1
python run_inventory_count.py `
  --catalog-xlsx "F:\密集库\data\inventory_dataset\catalogs\密集库物资种类管理(2).xlsx" `
  --image "F:\密集库\data\inventory_dataset\images\密集库" `
  --output-dir "F:\密集库\outputs\inventory_count" `
  --catalog-only
```

## SAM3

SAM3 ModelScope 权重位于 `models/sam3/facebook_sam3`，adapter 模块为 `sam3_modelscope_adapter`。正式启用 SAM3 时添加：

```powershell
--require-sam3 --sam3-module sam3_modelscope_adapter
```

如果 SAM3 不可用，正式运行会失败并写入 manifest；不会替换为 SAM2。

## 环境验证

```powershell
.\scripts\activate_inventory.ps1
python code\inventory_count_app\scripts\verify_inventory_env.py
```
