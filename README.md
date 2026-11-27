# High-Density-Storage-Identification（密集库视觉盘库与照片变化检测系统）

基于 **SAM3 + MobileCLIP2-S4 + Depth（深度图自适应 ROI）+ 人工标注原型库** 的密集库货架视觉盘库与前后历史照片变化检测系统（FastAPI 后端 + 单页矢量联动 WebUI）。

---

## 1. 核心能力

1. **前后历史照片变化检测（Depth 增强配准 + 抗反光/视差过滤）**：
   - 支持 RGB + Depth 自适应前景货架 ROI，跳过旧静态 Excel 强校验；
   - 深度掩码抗反光配准与前景视差精修，不可靠配准时自动禁止全局相机偏移误判为单件移动；
   - 毫米级深度变化校验 + 双深度光照过滤，消除静止货架高光/阴影误报；
   - 允许跨 ROI 边界的物体保留完整 SAM 掩码并正常参与比对。
2. **二次比对 + SAM 碎片吸收 + 单侧同位补齐**：
   - 自动拆分「分割粒度不一致」多候选组件，提取高相似主物体进入可靠一一对应（`二次匹配`），并吸收被覆盖 `≥50%` 的多余 SAM 碎片（不重复计数）；
   - 禁止低 IoU 相邻深度静止物体错位配对，支持强反光过曝的高重叠深度静止匹配；
   - 对单侧漏分割物体自动做对侧同位视觉+深度核验，高相似即晋升为 `同位补齐` 并在缺失侧同步补计。
3. **人工标注原型库分类与前后数量统计（`labeling_sheet.xlsx`）**：
   - 支持不完整/持续迭代的标注表（自动跳过空白行与非“有效”行）；
   - 多样本 Top-K + 类别质心融合 + 同库位轻微加权（默认 `+0.05`），始终归入 Top-1 并对低于阈值（默认 `0.75`）的项标黄提示；
   - 自动按文件内容哈希缓存原型向量，覆盖更新 `data/labeling_sheet.xlsx` 后自动重建缓存。
4. **纯无损提速（内存常驻 CPU↔GPU 秒切）**：
   - 多 GB 权重文件采用轻量快速指纹（`size + mtime + 首尾 64KB`），标注原型库支持内存级缓存；
   - SAM3 与 MobileCLIP2 常驻系统内存，推理前秒切 GPU、推理完自动移回 CPU 释放显存，兼顾 8GB 笔记本与 16GB Jetson Orin。
5. **交互式 WebUI**：
   - 默认直达「照片变化对比（历史对比 + 分类计数）」模式，左侧配置与旧版台账默认折叠；
   - 右侧三层递进：顶部结论横幅 → **前后类别计数对比表（点击任意类别可高亮双图中该类全部物品）** → 并排矢量联动 / 卷帘滑块 / 闪烁叠印视图与卡片。

---

## 2. 目录结构

```text
.
├── README.md
├── AGENTS.md                                      # 给 Codex / AI 助手的开发规范与代码地图
├── requirements.txt                               # 核心依赖（不含 CUDA 绑定 PyTorch）
├── requirements-lock.txt                          # 源机精确版本锁（Python 3.12.3 + cu128）
├── start_webui.bat / start_webui_foreground.bat   # Windows 启动脚本
├── status_webui.bat / stop_webui.bat              # Windows 状态与停止脚本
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
    │   └── tests/                                 # 单元测试（84 个用例）
    └── inventory_count_app/                       # SAM3 adapter 与盘库计数模块
```

> 注：`models/`、`data/`、`test/`、`outputs/`、`.venv*/`、`.cache/`、`webui_config.json` 已在 `.gitignore` 中排除，不在仓库内。

---

## 3. 环境搭建（Windows）

推荐 **Python 3.12**（源机已验证 `Python 3.12.3` + `PyTorch 2.11.0+cu128`）。

```powershell
# 1. 创建并激活虚拟环境（建议命名为 .venv_inventory，匹配 start_webui.bat）
python -m venv .venv_inventory
.\.venv_inventory\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 2. 安装与本机 CUDA 匹配的 PyTorch（三选一）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
# pip install torch torchvision torchaudio   # 无 GPU / 仅 CPU 单测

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
└── qwen/Qwen3-VL-2B-Instruct/         # 可选（仅使用 Qwen 分类时需要）

data/
├── labeling_sheet.xlsx                # 人工标注表（更新后自动按哈希重建原型缓存）
└── label_crops_white/                 # 标注表对应的白底参考抠图

test/
├── 2026-11-18-1_相机/                  # 上次盘库批次（RGB + Depth）
└── 2026-11-18-2_相机/                  # 最新采集批次（RGB + Depth）
```

---

## 5. 启动与测试

```powershell
# 启动 WebUI（http://127.0.0.1:7860）
.\start_webui.bat
# 或前台启动查看实时日志
.\start_webui_foreground.bat

# 运行纯代码单元测试（无需模型和数据集）
.\.venv_inventory\Scripts\python.exe -m unittest discover -s code/inventory_reasoning_app/tests -p "test_photo_change_*.py"
.\.venv_inventory\Scripts\python.exe -m unittest discover -s code/inventory_reasoning_app/tests -p "test_label_sheet_classifier.py"

# 放入测试数据后运行全量单元测试
.\.venv_inventory\Scripts\python.exe -m unittest discover -s code/inventory_reasoning_app/tests -p "test_*.py"
```
