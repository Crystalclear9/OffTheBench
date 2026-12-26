# OffTheBench

OffTheBench 用一张任务计划把 Coding、Research 和 Gaming 委托投给同一推理服务。公共控制器记录请求、工具调用、交付时间和验收结果。场景各自管理客户端、工作空间和判分规则。

| 目录 | 内容 |
| --- | --- |
| [otb](otb) | 投递、模型网关、事件记录、回放、结果核验与容量统计 |
| [coding](coding) | 代码交付、公开测试、独立验收和联合发布检查 |
| [research](research) | 研究题、资料检索、实验、写作、评审、修订和独立验收 |
| [gaming](gaming) | Screeps、KAZ、gym-cooking、Flatland 及动作工具 |
| [plans](plans) | 单场景、混合投递和环境检查的 JSON 计划 |
| [tests](tests) | 控制器、流式回放、场景扩展和原生 CLI 联调测试 |

## 1. 最小安装

在仓库根目录执行。控制器使用 Python 3.12。单元测试默认访问本机回环服务，缺少完整场景依赖时会跳过相应测试。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B -m unittest discover -s tests -v
./run.sh list --scene coding
./run.sh list --scene gaming
```

完整场景使用 Linux x86-64。请使用独立、非特权的运行环境，准备支持 Landlock 和 seccomp 的内核、libseccomp、Git、curl、Node.js、npm 及 pytest。模型生成的代码在受限子进程中运行。环境无法应用限制时应先排查运行条件。不要向执行环境挂载个人凭据。

## 2. 准备场景

### Coding

[题目文件](coding/queries/marble.jsonl)收录了 [MARBLE 固定版本](https://github.com/MultiagentBench/MARBLE/blob/8892e9cfb69282db568e6b018f2b1cd8eec31ba6/multiagentbench/coding/coding_main.jsonl) 的 100 道产品需求，保留题号、场景和任务字段。[上游许可](coding/queries/LICENSE)随题目提供。

- `marble-open/001` 至 `marble-open/100` 运行完整需求，保留代码与自测。自测完成后记为 `unverified`，交给独立评审。
- [contracts.json](coding/contracts.json) 定义三个派生功能任务。每份委托提交 `solution.py` 中的 `solve(x)`。客户端可见公开用例，交付后在新进程中运行公开及留出用例。
- [release.py](coding/release.py) 定义三个 Click 发布候选。每个候选对同一份产品代码分别应用两套测试，按独立复核的结果验收发布或阻断决定。准备脚本从 [Click](https://github.com/pallets/click/tree/d8763b93021c416549b5f8b4b5497234619410db) 和 [CooperBench](https://github.com/CooperBench/CooperBench/tree/63b9d44d9f39a02fccf5bf0052db48a917a011fd/dataset/pallets_click_task/task2800) 下载指定版本并校验摘要。

```bash
.venv/bin/python -m coding.prepare
.venv/bin/python -m coding.prepare --offline
./run.sh run plans/coding-check.json --out results/coding-check
./run.sh check results/coding-check
```

已有 Click 素材可通过 `OTB_CLICK2800` 指向包含 `base.tgz`、两份需求和四个补丁的目录。默认测试解释器为 `/usr/bin/python3`，可用 `OTB_PYTEST_PYTHON` 指向装有 pytest 的解释器。默认项目路径为 `coding/sources/click2800/`。

### Research

[题目注册表](research/scenarios/__init__.py)将 [A 类委托](research/scenarios/research/folktables) 与 [B、C 类委托](research/scenarios/research/panels/briefs.py) 展开为可投递实例。运行包和数据构建工具各自有依赖清单。

```bash
cd research
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
# 有已校验的七份输入时，直接放入 assets/inputs/，跳过以下五行。
.venv/bin/python -m pip install -r scripts/requirements-build.txt
.venv/bin/python scripts/prepare.py
.venv/bin/python scripts/prepare_panels.py
.venv/bin/python scripts/prepare_literature.py
.venv/bin/python scripts/prepare_corpus.py
./scripts/bootstrap.sh
cd ..
./run.sh list --scene research
```

数据准备会访问公开数据和文献源，需要下载多个分片。脚本用 [基础快照](research/scripts/snapshot.sha256)、[面板数据](research/scripts/panels.sha256)和[文献快照](research/scripts/literature.sha256)核对七份输入。校验失败时请检查数据源和生成依赖。构建产物、留出数据、签名密钥和评审记录仅存放在本机。

### Gaming

```bash
python3.12 -m venv gaming/.local/venv
gaming/.local/venv/bin/python -m pip install -r gaming/requirements.txt
gaming/.local/venv/bin/python gaming/prepare.py
```

[基础任务](gaming/cases.jsonl) 带有控制序列。[候补调度](gaming/extension.jsonl) 和[附加地图](gaming/levels.jsonl) 走在线客户端。准备脚本获取固定版本的 [gym-cooking](https://github.com/rosewang2008/gym-cooking/tree/74570c1f1a88fabf8fb7d3ddec10aaf2274a2403) 和 [Screeps 所需组件](gaming/screeps/lab-sources.json)。运行时保留各自的环境时钟和终态检查。

### 真实 CLI 与跨场景测试

OpenCode 依赖由 [npm 锁文件](research/otb/opencode/package-lock.json) 固定。以下命令在首次配置时执行，Coding 和 Research 共享客户端安装，Gaming 通过 PATH 查找同一可执行文件。

```bash
npm ci --prefix research/otb/opencode
ln -s ../research/otb/opencode/node_modules coding/node_modules
export PATH="$PWD/research/otb/opencode/node_modules/.bin:$PATH"
export OTB_TMPDIR="$(mktemp -d)"
export TMPDIR="$OTB_TMPDIR"
.venv/bin/python -B -m unittest discover -s tests -v
(cd gaming && .local/venv/bin/python -B -m unittest -v test_suite test_harnesses)
(cd research && ./otb.sh unittest discover -s tests -v)
./run.sh run plans/three-check.json --out results/check
./run.sh check results/check
./run.sh analyze results/check
```

临时目录应为当前用户独占的短路径，供 Unix 域套接字使用。自定义解释器可设置 `OTB_PYTHON`、`OTB_RESEARCH_PYTHON` 和 `OTB_GAMING_PYTHON`。在共享服务器上将临时目录和运行目录放在自己的工作区。运行结束后可清理本次创建的空临时目录。

## 3. 运行和回放

先启动支持工具调用与流式输出的 OpenAI 兼容服务。将计划中的 `model` 替换为该服务实际提供的模型名，并检查上下文、输出上限和服务支持的 `request_defaults`。如需鉴权，通过环境变量 `OTB_ENGINE_KEY` 提供。控制器不会启动推理引擎。

```bash
export OTB_UPSTREAM=http://127.0.0.1:8000/v1
./run.sh run plans/three-live.json --out results/online
./run.sh check results/online
./run.sh analyze results/online
./run.sh replay results/online --service-id service-2 --run-id replay-1 --out results/replay
./run.sh check results/replay --source results/online
```

- `profile=check` 调用参考实现或控制序列，适合检查安装。真实运行使用 `profile=live`。[三场景计划](plans/three-live.json)每类一份委托。[扩展计划](plans/three-extended.json)覆盖六项可自动验收的 Coding 任务、研究题和游戏。
- 每行的 `episode_id` 唯一，`case_ref` 可以重复。`at_s` 是从批次起点计算的到达时间，`slo_s` 是交付目标，`timeout_s` 是硬截止。计时从计划到达开始，扩充团队和修订都沿用同一截止时间。
- 启用 `capture` 会保存完整请求正文，其中可能包含提示、工具输出和私有材料。只在受信目录内保存和回放。每次运行选择一个全新的输出目录。
- 回放重发相同请求体，按照可观测会话和显式依赖调度。流式委派用工具序号、名称和完整 JSON 参数匹配。回放不重新运行客户端或业务工具。`check --source` 核对原始请求、成员、接口、摘要、成功数和缺失数。需分别查看未解析依赖以及输入、输出长度覆盖率。

### 输出文件

| 路径 | 用途 |
| --- | --- |
| `plan.json` | 实际投递的版本、时间、限额与场景选项 |
| `events.jsonl` | 模型请求、工具、委派和交付的时间线 |
| `verdicts.jsonl` | 每份委托唯一终态、验收版本及证据引用 |
| `report.json` | 批次及分场景的完成量、时延、按时率、在途重叠和用量覆盖 |
| `analysis.json` | 在线委托的模型、工具、重叠及其余时间分解，积压和排空 |
| `episodes/` | 隔离工作区、可用版本、回执及可选的请求副本 |

用户等待时间采用最终验收版本首次可用时间减计划到达时间。成功交付分位数与失败数量一起阅读。按时率的分母包括所有设定交付目标的委托。批后审计单独记录。请求侧首段时间取首次可见内容、推理或工具增量，协议头不计入。

用 `arrivals` 配置重复负载，例如 `{"kind":"fixed","rate_per_s":0.2,"repetitions":3}`。泊松到达使用 `kind=poisson` 和 `seed`。将同一模型、服务、题目与预算的多档重复结果交给 `./run.sh capacity policy.json <批次目录...>`。策略文件包含 `min_batches`、`min_quality`、`min_on_time`、`max_backlog_slope_per_s`、`max_drain_s`，可选 `scene_min_on_time`。报告给出从低负载起连续通过的最高实测到达率。每档至少两批，所有委托须有交付目标。

## 4. 接入新题和场景

- Coding 的外部 JSON 题包通过 `OTB_CODING_PACKS` 指定。沿用功能题数组格式，独立题可省略 `source`，保留唯一题号、任务说明、参考实现和公开及留出用例。
- Gaming 通过 `OTB_GAMING_PACKS` 指定 JSONL，计划的 `options.dataset` 使用文件主名。两种题包均可用系统路径分隔符指定多份。
- Research 在原生注册表中增加任务、输入材料和验收规则。研究工具和审稿状态由 [Research 适配器](research/scene_bridge.py) 管理。
- 独立场景模块需定义 `SCENARIO`、`cases()`、`validate(case_ref, options, plan)`、`async run_one(case_ref, ctx)` 和 `verify(path, version, slot)`。用 `./run.sh --adapter my_package.scene list` 加载。后续运行与检查使用同一模块。只加载受信代码，计划文件不能指定可执行模块。

场景在 `ctx.workdir` 保存证据，通过 `ctx.base_url(member)` 请求模型，用 `ctx.emit` 记录业务事件，并向 `ctx.cleanup` 登记回收动作。交付时用 `ctx.available(version)` 标记版本，返回 `Verdict` 或等待批后检查的 `Pending`。可参阅 [Coding 实现](coding/scene.py) 和[扩展测试](tests/test_extensible.py)。
