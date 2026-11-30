# High-Density-Storage-Identification（密集库视觉盘库与照片变化检测系统）

基于 **SAM3 + MobileCLIP2-S4 + Depth（深度图自适应 ROI）+ 人工标注原型库** 的密集库货架视觉盘库与前后历史照片变化检测系统（FastAPI 后端 + 单页矢量联动 WebUI）。

---

## 1. 核心能力与算法特性

1. **前后历史照片变化检测（Depth 增强配准 + 抗反光/视差过滤）**：
   - 支持 RGB + Depth 自适应前景货架 ROI，启用 Depth ROI 时跳过旧静态 Excel 强校验；
   - 深度掩码抗反光配准与前景视差精修（默认最低背景配准质量 `min_ecc = 0.65`），不可靠配准时自动禁止全局相机偏移误判为单件移动；
   - 毫米级深度变化校验 + 双深度光照过滤（默认最小未归属变化面积占比 `0.005`），消除静止货架高光、阴影与缝隙抖动误报；
   - 允许跨 ROI 边界的物体保留完整 SAM 掩码并正常参与比对。
2. **二次比对 + SAM 碎片吸收 + 单侧同位补齐**：
   - 自动拆分「分割粒度不一致」多候选组件，提取高相似主物体进入可靠一一对应（`二次匹配`，视觉相似度 `≥ 0.82` 且 `IoU ≥ 0.30` 或包含度 `≥ 0.55`），并吸收被覆盖 `≥ 50%` 的多余 SAM 碎片（不重复计数）；
   - 禁止低 IoU（`< 0.15`）相邻深度静止物体跨位错配；支持强反光过曝的高重叠深度静止匹配（`IoU ≥ 0.65` + 双侧深度静止 + 相似度 `≥ 0.65`）；
   - 对单侧漏分割物体自动做对侧同位视觉+深度核验，满足「视觉 `≥ 0.85` 且深度静止」或「反光/深度空洞兜底：视觉 `≥ 0.90` 且深度差 `≤ 55mm`」即晋升为 `同位补齐`，并在缺失侧同步补计 1 件。
3. **人工标注原型库分类与前后计数（同库位优先 + 错放逃逸）**：
   - 直接读取 `data/labeling_sheet.xlsx` + `data/label_crops_white/`，支持持续补充标注（自动跳过空白行与非“有效”行）；
   - **多样本 Top-K（0.65）+ 类别质心（0.35）**融合，默认启用 **`local_first` 同库位优先 + 错放逃逸机制**：
     - 当当前库位在标注表中有已标注类别时，优先在本库位类别中匹配，大幅消除跨库位相似外观误分；
     - 若某物体确实是从别的库位错放过来的（本库位最高视觉分 `< 0.70` 且全局最高视觉分 `≥ 0.92` 且领先幅度 `≥ 0.12`），自动触发 `foreign_location_escape` 逃逸到全局真实类别；
   - 始终归入 Top-1 类别，视觉相似度低于阈值（默认 `0.75`）时标黄提示 `低置信度`；
   - 自动按文件内容哈希构建磁盘 + 内存双层原型缓存，覆盖更新 `data/labeling_sheet.xlsx` 后下次推理自动重建。
4. **纯无损提速（内存常驻 CPU↔GPU 秒切）**：
   - 多 GB 模型权重采用轻量快速指纹（`size + mtime + 首尾 64KB`），跳过全盘重算 SHA-256；
   - SAM3 与 MobileCLIP2 常驻系统内存，推理前秒切 GPU、推理完自动移回 CPU 释放显存，兼顾 8GB 笔记本与 16GB Jetson Orin，单格热运行可压至 ~19 秒。
5. **交互式 WebUI 与远程访问**：
   - 默认直达「照片变化对比（历史对比 + 分类计数）」模式，左侧模型参数与旧版台账默认折叠；
   - 右侧三层递进：顶部结论横幅 → **前后类别计数对比表（点击任意类别可高亮双图中该类全部物品）** → 并排矢量联动 / 卷帘滑块 / 闪烁叠印视图与对应卡片；
   - 启动脚本默认监听 `0.0.0.0:7860`，支持本机、局域网及 **Tailscale** 远程访问。

---

## 2. 目录结构

```text
.
├── README.md
├── AGENTS.md                                      # 给 Codex / AI 助手的开发规范与代码地图
├── requirements.txt                               # 核心依赖（不含 CUDA 绑定 PyTorch）
├── requirements-lock.txt                          # 源机精确版本锁（Python 3.12.3 + cu128）
├── start_webui.bat                                # Windows 后台启动（自动重启 + 输出 Tailscale 地址）
├── start_webui_foreground.bat                     # Windows 前台启动（实时看控制台输出）
├── status_webui.bat / stop_webui.bat              # Windows 状态检查与一键停止
├── scripts/
│   ├── export_sam_crops_for_labeling.py           # 批量导出 SAM 白底抠图与 labeling_sheet.xlsx
│   ├── import_camera_zip.py                       # 导入相机 RGB+Depth zip
│   └── ...
└── code/
    ├── inventory_reasoning_app/
    │   ├── web_app.py                             # FastAPI 服务入口（端口 7860）
    │   ├── web/static/index.html                  # 前端单页 WebUI
    │   ├── webui_config.example.json              # 配置模板（复制为 webui_config.json 使用）
    │   ├── photo_change.py                        # 变化检测与分类计数主流程
    │   ├── photo_change_matching.py               # 一阶段匹配 + 二次比对/碎片吸收/同位补齐
    │   ├── photo_change_visualization.py          # 对应关系渲染
    │   ├── photo_change_cache.py                  # 参考照片特征与快速指纹缓存
    │   ├── depth_roi.py                           # 深度图自适应货架 ROI
    │   ├── mobileclip_classifier.py               # MobileCLIP2-S4 标注库原型分类与计数汇总
    │   ├── run_text_prompt_count.py               # SAM3 分割与单图盘库主流程
    │   └── tests/                                 # 单元测试（85 个用例）
    └── inventory_count_app/                       # SAM3 adapter 与盘库计数模块
```

> 注：`models/`、`data/`、`test/`、`outputs/`、`.venv*/`、`.cache/`、`webui_config.json` 均在 `.gitignore` 中排除，不会入库。

---

## 3. 环境搭建（Windows）

推荐 **Python 3.12**（开发机已验证：`Python 3.12.3` + `PyTorch 2.11.0+cu128` + RTX 4060 8GB）。

```powershell
# 1. 创建并激活虚拟环境（建议命名为 .venv_inventory，直接匹配 start_webui.bat）
python -m venv .venv_inventory
.\.venv_inventory\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 2. 先安装与本机 NVIDIA 驱动匹配的 PyTorch（三选一）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
# pip install torch torchvision torchaudio   # 无 GPU / 仅跑纯代码单测

# 3. 安装项目核心依赖
pip install -r requirements.txt

# 4. 复制默认配置模板
Copy-Item code\inventory_reasoning_app\webui_config.example.json code\inventory_reasoning_app\webui_config.json
```

---

## 4. 模型与数据放置规范

```text
models/
├── sam3/facebook_sam3/                # SAM3 权重（必需）
├── mobileclip2/MobileCLIP2-S4/        # MobileCLIP2-S4 权重（必需）
└── qwen/Qwen3-VL-2B-Instruct/         # 可选（仅切到 Qwen 分类时需要）

data/
├── labeling_sheet.xlsx                # 人工标注表（更新覆盖后自动按哈希重建原型缓存）
└── label_crops_white/                 # 标注表对应的白底参考抠图

test/
├── 2026-11-18-1_相机/                  # 上次盘库批次（RGB + Depth）
└── 2026-11-18-2_相机/                  # 最新采集批次（RGB + Depth）
```

### 如何持续更新人工标注表（`labeling_sheet.xlsx`）
1. 直接将新标好的 Excel 覆盖保存到 `data/labeling_sheet.xlsx`（建议先将旧版备份，例如 `labeling_sheet_v1_backup.xlsx`）。
2. **无需改任何代码**：下次运行对比/分类，或在 WebUI 左侧「模型、标注库与 SAM 分割设置」中点击 **「构建 / 检查标注原型缓存」**，系统会自动检测文件内容变化并重建最新向量缓存（首次约 15–45 秒，后续秒级命中）。
3. 若需为新采集批次导出待标注抠图与表格模板：
   ```powershell
   .\.venv_inventory\Scripts\python.exe scripts\export_sam_crops_for_labeling.py --input-dir <图片目录> --output-dir <输出目录> --zip
   ```

---

## 5. 启动服务与远程访问（局域网 / Tailscale）

```powershell
# 后台启动 WebUI（若 7860 已在运行会自动重启以加载最新代码）
.\start_webui.bat

# 前台启动（查看实时控制台日志）
.\start_webui_foreground.bat

# 查看运行状态 / 一键停止
.\status_webui.bat
.\stop_webui.bat
```

- **本机访问**：`http://127.0.0.1:7860`
- **局域网 / Tailscale 远程访问**：启动脚本默认监听 `0.0.0.0:7860`，若本机已安装并登录 Tailscale，脚本会自动打印 `http://<Tailscale-IP>:7860`。
- **Windows 防火墙放行（首次远程访问若连不上时以管理员运行 PowerShell）**：
  ```powershell
  New-NetFirewallRule -DisplayName "Mijiku WebUI 7860" -Direction Inbound -Protocol TCP -LocalPort 7860 -Action Allow
  ```

---

## 6. 单元测试与关键默认参数

```powershell
# 运行纯代码单元测试（无需模型和数据集）
.\.venv_inventory\Scripts\python.exe -m unittest discover -s code/inventory_reasoning_app/tests -p "test_photo_change_*.py"
.\.venv_inventory\Scripts\python.exe -m unittest discover -s code/inventory_reasoning_app/tests -p "test_label_sheet_classifier.py"

# 放入测试数据后运行全量单元测试（85 项）
.\.venv_inventory\Scripts\python.exe -m unittest discover -s code/inventory_reasoning_app/tests -p "test_*.py"
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `classifier_type` | `mobileclip2` | 默认走人工标注库 MobileCLIP2 原型分类 |
| `mobileclip_low_conf_threshold` | `0.75` | 低于此视觉相似度标黄提示「低置信度」（仍归入 Top-1） |
| `location_prior_mode` | `local_first` | 同库位优先；异库位需 `local < 0.70` 且 `global ≥ 0.92` 且差值 `≥ 0.12` 才逃逸 |
| `min_ecc`（页面 `#changeEcc`） | `0.65` | 最低背景配准质量 |
| `min_change_fraction`（页面 `#changeArea`） | `0.005` | 框外未归属残余像素差异复核阈值（0.5%） |
| `sam3_prompts` / `sam3_long_side` | `equipment,package` / `1600` | SAM3 分割默认提示词与输入长边 |
