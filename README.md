# Waymo 3DVG Agent

Waymo 3DVG Agent 基于 Waymo Perception v2.0.1，为原生三维目标生成英文指代表达，并将有效标注导出为 **Waymo-3DRef** 数据集。

| 样本组成 | 内容 |
| --- | --- |
| 训练输入 | 完整单帧点云、一句英文描述、实际来源相机的同帧原图及标定 |
| 监督 | 描述所指目标的同帧原生 7-DOF 三维框 |

工作台覆盖自动标注、人工审核、反馈返工、独立盲评和数据导出。模型训练由下游项目完成。

## 快速开始

| 组件 | 环境要求 |
| --- | --- |
| 主应用 | Python 3.11 或以上、uv |
| 前端构建 | Node.js 22.12 或以上、npm |
| 模型服务 | 支持图像输入的 OpenAI 兼容接口 |
| 官方点云转换 | 独立的 Linux 或 WSL x86_64 环境、Python 3.10、Waymo 官方 SDK |

以下命令在项目根目录的 Windows PowerShell 中执行。官方转换环境的安装方式见[技术方案](docs/waymo-3dvg-agent技术方案.md)。

### 1. 安装依赖并构建前端

```powershell
uv sync --locked
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
```

### 2. 配置模型服务

首次运行时，从模板创建 `.env`，再填入模型服务配置。

```powershell
if (-not (Test-Path -LiteralPath .env)) {
    Copy-Item -LiteralPath .env.example -Destination .env
}
```

| 配置项 | 说明 |
| --- | --- |
| `DASHSCOPE_API_KEY` | 模型服务密钥，保存在本地环境中 |
| `DASHSCOPE_BASE_URL` | 与密钥所属服务、区域和套餐匹配的兼容接口地址 |
| `DASHSCOPE_MODEL` | 模型名称，默认 `qwen3.8-flash` |
| `ANNOTATION_MODEL_CONCURRENCY` | 模型请求并发上限，默认 4，范围为 1–4 |

进程环境变量优先于 `.env`。修改后端或模型配置后需要重启服务。

### 3. 启动工作台

```powershell
uv run uvicorn app.main:app
```

- 工作台 <http://127.0.0.1:8000>
- API 文档 <http://127.0.0.1:8000/docs>
- 服务健康与版本检查 <http://127.0.0.1:8000/api/health>

后端单实例运行，并直接提供 `frontend/dist` 中的构建产物。修改前端后重新构建并刷新页面。

如需通过 ngrok 访问工作台，先在本机配置 ngrok，再将账号绑定的 HTTPS 域名写入本地 `.env` 的 `WAYMO_NGROK_URL`。隧道随服务启动和关闭。

## 数据准备

按 Waymo 官方划分放置原始 Parquet，保留文件名前缀。训练集和验证集各包含同名的 13 个组件目录。

```text
waymo_trainset/<component>/training_<component>_<context>.parquet
waymo_valset/<component>/validation_<component>_<context>.parquet
```

```powershell
.venv/Scripts/python.exe -B -m scripts.check_dataset
.venv/Scripts/python.exe -B -m scripts.build_catalog
```

先检查数据完整性，再生成用于创建任务的候选目录。点云按任务需要转换。创建任务时冻结官方数据划分，返工继承该划分。

## 标注与审核

1. 在「自动标注」选择官方训练集或验证集，设置期望的有效描述数量并启动任务。执行器忙时，任务进入持久化队列。
2. 系统结合原图、原生三维框和身份关联生成英文描述，再用两轮独立上下文的盲定位检查唯一性。两轮都须支持原文并唯一命中同一已核实目标。
3. 在「结果审核」查看点云与原图、确认目标定位、提交审核决定或发起反馈返工。
4. 在「质量评估」执行独立人工盲评。研究评估和发布流程见[科研验收协议](docs/科研验收协议.md)。

一条合格描述应自然、真实、有证据，并能唯一指向原生三维目标。外观依据来自实际来源图像，空间关系依据原生框、坐标和朝向。未观察或身份未决的候选仍参与消歧。`calibration_hold` 表示内部自动核验通过。独立质量结论由独立盲评提供。

人工审批以正确定位为前提，并绑定当前文本、来源帧和原生目标。反馈返工在原任务内执行。若本轮未生成新描述，原文仅供查看和再次提交反馈。任务达到目标数量后，须先腾出一个有效标注名额才能返工。操作细节见[人工验收路径](docs/标注Agent开发.md)。

## 任务运行与额度

| 项目 | 默认值与约束 |
| --- | --- |
| 单任务目标 | 1–2000 条有效描述，实际产出受候选池与核验结果影响 |
| 并发 | 目标和模型请求各默认 4、上限均为 4，原生证据准备和换帧最多并行两路，官方点云转换串行 |
| 调用额度 | 任务总调用额度默认不限，每目标及同轨迹跨任务累计默认最多 12 次 |
| 反馈返工 | 每个获准的返工轮次最多 12 次，重复提交同一轮反馈沿用原额度 |

重试、格式补正、换视角和改写均计入额度。已有的任务总调用上限按原配置执行。

后台执行独立于浏览器页面。关闭服务前，先暂停任务，等已发请求保存并确认执行器退出。重启后核对服务版本，再从原任务继续。任务记录保留既有结果、调用账本和冻结方法。结果未知的请求仅保留历史记录。

## 数据导出与合并

导出面向已完成且执行器已退出的任务。训练集和验证集分别打包。样本须通过身份和资源完整性检查，并具有通过自动核验或当前版本显式人工审批的可用描述。所选任务范围内，每个 `(context, track_id)` 保留最新有效标注。

### 导出结构

```text
manifest.json
samples.jsonl
loader.py
merge.py
scenes/<scene_id>/
  scene.json
  points.npz
  calibration.json
  objects.json
  camera-<id>.jpg
```

`points.npz` 保留完整单帧五雷达双回波点云。每条样本引用一张实际来源相机的原图，同场景资源保存被引用相机的并集。`objects.json` 中的原生框作为监督。公开包收录训练输入、监督和加载所需的元数据，任务和审核账本保存在本地运行环境。字段、数组、坐标系及框定义见[技术方案](docs/waymo-3dvg-agent技术方案.md)。

### 加载与合并

将导出包内的 `merge.py` 与 `loader.py` 放在同一目录，再按官方划分分别合并。

```powershell
python -m pip install numpy pillow
python merge.py --output trainset trainset1.zip trainset2.zip
python merge.py --output valset valset1.zip valset2.zip
python trainset/loader.py --root trainset
```

合并支持 ZIP、解压目录、通配符和增量追加。同一 `sample_id` 会去重，轨迹版本冲突、资源冲突或跨划分片段会明确报错。`loader.py` 可以独立读取导出包。

## 开发与验证

后端核心测试使用本地替身，覆盖标注核验、任务恢复、审核、数据读取、合并和引用保护。前端验证包括静态检查、构建和行为测试。

```powershell
.venv/Scripts/python.exe -B -m pytest tests/test_core.py -q -p no:cacheprovider --basetemp .t-core-check
npm.cmd --prefix frontend run lint
npm.cmd --prefix frontend run build
node --experimental-strip-types --test frontend/tests/core.test.mjs
```

应用诊断日志位于 `runtime/annotation/logs/application.jsonl`。可用以下命令查看最近运行的准备、核验和模型调用耗时，也可通过 `--run` 或 `--job` 查询指定记录。

```powershell
.venv/Scripts/python.exe -B -m scripts.profile_annotation --recent 80
```

运行数据库、调用账本、冻结方法、审核记录及被引用的场景和证据都存放在本地运行目录。任务删除以工作台确认的范围为准，系统会保留存续任务的引用和累计调用记录。

## 项目结构

| 路径 | 职责 |
| --- | --- |
| `app/agent/` | 标注执行、模型调用、任务编排与恢复 |
| `app/datasets/` | Waymo 数据读取、证据准备、导出与合并 |
| `app/quality/` | 证据核验、人工审核规则与科研评估 |
| `app/infrastructure/` | 持久化、并发控制、诊断和资源清理 |
| `app/routers/` | HTTP 接口 |
| `frontend/` | 标注、审核和质量评估工作台 |
| `preprocessing/` | Waymo 官方点云转换环境 |
| `scripts/` | 数据检查、目录构建、转换与性能分析 |

## 进一步阅读

- 数据协议、转换环境、坐标与几何定义见[技术方案](docs/waymo-3dvg-agent技术方案.md)。
- 工作台操作和结果核验见[人工验收路径](docs/标注Agent开发.md)。
- 独立盲评和研究发布见[科研验收协议](docs/科研验收协议.md)。
- 当前范围和后续工作见[实施任务清单](docs/实施任务清单.md)。
