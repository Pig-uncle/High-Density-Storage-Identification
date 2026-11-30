# AGENTS.md — Codex / AI 助手接手开发指南

## 1. 核心代码地图
1. `code/inventory_reasoning_app/photo_change.py`：变化检测主流程（Depth ROI、抗反光配准、像素差异、SAM3/MobileCLIP2 内存常驻秒切、二次比对接入、标注库分类与前后计数汇总）。
2. `code/inventory_reasoning_app/photo_change_matching.py`：一阶段匹配 `match()` 与二阶段 `resolve_secondary_matches()`（多候选拆分、抗过曝高重叠配对、相邻深度静止防错配、SAM 碎片吸收、单侧同位补齐）。
3. `code/inventory_reasoning_app/mobileclip_classifier.py`：`load_labeling_sheet()`、`LabelPrototypeIndex`（Top-K + 质心 + `local_first` 同库位优先与错放逃逸）、内存/磁盘双层指纹缓存与计数汇总。
4. `code/inventory_reasoning_app/depth_roi.py`：基于深度图的自适应货架 ROI。
5. `code/inventory_reasoning_app/web_app.py`：FastAPI 后端入口与配置读写。
6. `code/inventory_reasoning_app/web/static/index.html`：单页 WebUI（默认直达照片变化对比、点击类别高亮图中对应物品）。
7. `code/inventory_count_app/sam3_concept_adapter.py`：SAM3 推理适配器（支持 `to_device()` CPU↔GPU 快速切换）。

## 2. 常用命令
```powershell
# 运行变化检测与标注库分类纯单测（无需模型/数据）
.\.venv_inventory\Scripts\python.exe -m unittest discover -s code/inventory_reasoning_app/tests -p "test_photo_change_*.py"
.\.venv_inventory\Scripts\python.exe -m unittest discover -s code/inventory_reasoning_app/tests -p "test_label_sheet_classifier.py"

# 全量单测
.\.venv_inventory\Scripts\python.exe -m unittest discover -s code/inventory_reasoning_app/tests -p "test_*.py"
```

## 3. 开发红线与防踩坑
1. **保持相对路径**：`web_app.py` 默认配置与 `webui_config.example.json` 一律使用相对路径，禁止写死本机盘符。
2. **保留 `ws="none"`**：`web_app.py` 底部 `uvicorn.run(app, host=cli.host, port=cli.port, ws="none")` 用于兼容跨环境 `websockets` 版本冲突，勿删。
3. **保留 `depth_active` 无 Excel 兼容**：无 `data/密集库1-8库.xlsx` 时不得阻断 Depth ROI 对比。
4. **保持 CPU↔GPU 秒切释放显存**：8GB 显卡环境下不要让 SAM3 与 MobileCLIP2 同时常驻 GPU，推理结束后需 `to_device("cpu")` + `clear_cuda()`。
5. **严禁提交大文件与密钥**：`models/`、`data/`、`test/`、`outputs/`、`.venv*/`、`webui_config.json` 与任何 API Key 均不可入库。
