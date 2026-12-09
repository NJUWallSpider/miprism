# miprism

miprism 在 Linux x86_64 上运行可复现的单机 MILP 测评，支持 HiGHS 和 SCIP。v0.2.0 默认采集模型结构、求解进度和 cgroup 资源轨迹。

## 安装与启动

在源码目录中安装。安装任一求解器 extra 即可使用 HiGHS 作为模型画像的统一读取器。

```bash
uv tool install '.[highs,scip]'
miprism doctor
miprism run
```

`doctor` 用 BenchExec 实测 CPU 绑核、内存和外部时限。需要 Linux cgroups v2，并为执行进程委托 `cpu`、`cpuset` 和 `memory`。 [BenchExec Linux 安装文档](https://github.com/sosy-lab/benchexec/blob/3.38/doc/INSTALL.md#setting-up-cgroups-v2-on-machines-with-systemd)

如果 `doctor` 发现当前账户的 systemd 委托不足，会在终端询问是否有 sudo 权限。输入 `Y` 后按本机 `sudo` 提示认证，程序会配置委托、刷新用户级 systemd 并重跑自检。输入 `N` 或在无终端环境执行时，程序会打印可交给管理员的配置命令并退出。管理员配置后再以普通账户运行 `miprism doctor`。

`run` 的配置向导和 `run`、`resume` 的实时看板都使用 Textual。带 PTY 的 SSH 会话可使用 TUI。无 PTY 或指定 `--no-tui` 时，批任务用普通文本报告进度。按 `Ctrl+C` 停止派发新任务，等待正在运行的任务清理进程树，再返回已保存的实验路径。

## 算例来源

`smoke` 自带 5 个模型，安装后可直接运行。`quick-v1` 由 MIPLIB 截取 10 例。`miplib2017-v2` 对应官方 Benchmark v2 的 240 例。标准套件按名称和解压后 MPS 字节的 SHA-256 核验。既有目录和 ZIP 就地使用，登记表记录路径与清单哈希。自定义模型可通过 `--instances` 提供单个 `.mps`、`.mps.gz` 或目录。 [MIPLIB 官方下载页](https://miplib.zib.de/download.html)

发行清单中已识别的 gzip 副本可直接核对压缩字节的 SHA-256，其他编码会解压核对。重复核验会复用文件标识、大小和时间戳均相符的指纹记录，仅重新读取有变化的文件。指纹索引位于 `${XDG_STATE_HOME:-~/.local/state}/miprism/fingerprints.sqlite3`。要重新读一遍内容，可运行 `miprism fetch miplib2017-v2 --recheck`。

```bash
miprism fetch miplib2017-v2 --suite-path /data/MIPLIB-Benchmark
miprism run --suite miplib2017-v2 --solver highs --threads 1 --jobs 4 --no-tui
miprism run --instances ./models/example.mps --solver highs --no-tui
```

缺少本地路径时，交互界面先询问已有路径。只有选择没有可用的本地数据、指定目标目录并确认下载大小后，才会发起下载。脚本预览将绝对目标路径、下载与解压大小、所需空间和确认码作为 JSON 输出。

```bash
miprism fetch miplib2017-v2 --no-local --download-to /data/miprism --preview
miprism fetch miplib2017-v2 --no-local --download-to /data/miprism --confirm "$miprism_confirmation"
```

审阅预览后，将 `confirm` 字段提供给第二条命令。确认码绑定来源、清单版本、大小和绝对目标路径。下载写入目录为 `ROOT/SUITE`，完成校验后才发布。数据和下载暂存均位于明确选择的目录，目标禁止落在 `~/.cache` 或 `XDG_CACHE_HOME`。验证使用的注册表位于 `${XDG_CONFIG_HOME:-~/.config}/miprism/suites.json`。

## 批量运行与恢复

CLI 支持逗号分隔的求解器、线程数和 seed。用 `--repetitions N` 或 `benchmark.repetitions` 为每个组合安排 N 次独立运行，默认一次。使用 TOML 可为各求解器传递不同的原生参数。统一参数与原生参数有冲突时，预检会返回错误。gap 为相对比例，结果保留各求解器的原生语义。

新实验默认保存在 `~/.miprism/runs/<实验 UUID>/`。保存位置按 `--runs-dir`、用户级默认目录、`$MIPRISM_HOME/runs`、内置默认位置的顺序选择。用户级设置保存在 `${XDG_CONFIG_HOME:-~/.config}/miprism/settings.toml`。

```bash
miprism run --set-default-runs-dir /data/miprism/runs
miprism run --suite smoke --runs-dir /data/miprism/one-off
```

```bash
miprism plan examples/experiment.toml
miprism_run_dir=$(miprism run examples/experiment.toml --no-tui)
miprism runs --json
miprism status "$miprism_run_dir"
miprism resume "$miprism_run_dir" --no-tui
miprism export "$miprism_run_dir" --format jsonl
miprism export "$miprism_run_dir" --format csv --view primary
miprism export "$miprism_run_dir" --format csv --all-attempts
```

实验目录中的 `state.sqlite` 保存完整计划、配置、算例指纹、每次执行会话的环境和所有尝试。默认续跑待运行和中断任务，`--retry-failed` 追加失败任务的重试。导出位于 `exports/`，可按最新尝试、首次尝试或完整历史读取。`status`、`resume`、`export` 和 `pack` 也接受实验 UUID 或唯一短前缀。SQLite v1 实验继续使用其 MBP 1.0/1.1 格式查看、导出、打包和发布，包含历史 Gurobi 结果。续跑这些实验使用原版 CLI。更早期的归档可使用原有导出查阅。

默认求解器时限 60 秒。BenchExec 的墙钟时限默认多 30 秒，涵盖模型载入和结果写出，可通过 `--wall-limit` 覆盖。求解器正常返回时限是已完成的测评结果，外部墙钟超时或 cgroup OOM 记为失败。缺失的数据在 JSONL 中为 `null`，在 CSV 中为空。

`--container` 启用 BenchExec namespaces，需要主机提供相应的命名空间和 overlay 支持。可以先用 `miprism doctor --container` 验证。容器内的异常退出无法保证回收全部观测记录，因此使用容器时须显式指定 `--observe off`。

## 模型画像与求解轨迹

```bash
miprism solvers --threads 1,4,8 --json
miprism features --suite miplib2017-v2 --suite-path /data/MIPLIB-Benchmark
miprism profile "$miprism_run_dir" --instance glass-sc
miprism trace "$miprism_run_dir" --run RUN_ID --format jsonl --stream progress
miprism trace "$miprism_run_dir" --run RUN_ID --raw-log
```

`features` 独立提取模型结构。默认每个模型使用 1 核、2 GiB、120 秒，支持 `--feature-time-limit` 和 `--feature-memory-limit`。成功画像按解压模型哈希、读取器构建和配置缓存于 `$MIPRISM_HOME/features`，内置位置为 `~/.miprism/features`。提取失败记录原因，求解继续按计划执行。实验保留自己的特征产物。

`profile` 在终端打开 Textual 回放。选择实例与 Attempt 后，用左右方向键、Home、End 或鼠标移动时间游标。上下界、gap、阶段、节点和内存按实际观测显示。非终端可用 `--json` 获取摘要，再用 `trace` 按流读取原始观测点。求解器原生时间和 BenchExec 墙钟时间分别保留。

配置文件使用 schema 2。默认 `[observability]` profile 为 `standard-v1`，常规进度和 cgroup 采样间隔为一秒。用 `--observe off` 或在配置里把 profile 设为 `"off"` 做 L0 对照。观测策略在实验创建时冻结。HiGHS 的 LP 迭代数来自确认过的日志列。SCIP 串行从原生事件取动态指标，并行从同步显示读取全局界，原生计数标注作用域。预检对选定构建与线程数进行实际探测。

本地 `observations/<run_id>/` 保存不可变摘要、压缩观测块和限额内的原生日志。求解正常返回、中断、资源超限和观测覆盖率各自记录。求解和资源采样的缺失值有相应原因。

## 离线分享 MBP

```bash
miprism pack --latest
miprism pack "$miprism_run_dir" --profile private --archive --output ~/experiment.miprism-package.zip
miprism inspect ~/experiment.miprism-package.zip
miprism validate ~/experiment.miprism-package.zip --json
```

新实验的 MBP 1.2 包默认写入 `bundles/` 下的 `.miprism-package/`。包包含完整计划、已终结的全部 Attempt、引用环境、特征和观测摘要，以及内容寻址的分块。可以用 `--archive` 生成便携 ZIP。相同快照的目录与 ZIP 使用同一个 Bundle ID。运行中的实验可先按 Ctrl+C 保存进度再打包。脚本用实验 ID 或 `--latest` 选取实验。

`public` 为默认模式。已登记实例凭清单中的名称、大小和哈希确认资格。自定义模型的特征和轨迹默认标记为 `withheld`，可在首次 public 打包时分别指定 `--public-features` 和 `--public-telemetry`。标准套件也可用 `--withhold-features` 或 `--withhold-telemetry` 隐去该类数据。公开标签、披露选择和政策版本随首次有效快照冻结。L0 最终界仍属于结果。模型文件、日志、路径和凭证保留在本地。

版本化 Schema、特征和指标注册表以及合成一致性样例随 wheel 分发。校验是对格式、引用、摘要与披露政策的检查，数学结果的证据来源仍是求解器报告。 [MBP 1.2 对接契约](docs/mbp-1.2.md)

## 发布到 Community Benchmarks

在交互界面选择自定义算例路径时填写算例组名称。脚本使用 `--suite-name`，TOML 使用 `[instances]` 下的 `suite_name`。上传审核通过后可在网站的 Suite 筛选中找到该组。

```bash
miprism run --instances ./models --suite-name 'Lab models' --solver highs --no-tui
```

受邀后，在网站的 [Account 页面](https://118.195.234.214/account) 创建 publish token。
安装可选的 `publish` extra 可使用系统凭证库。CLI 也支持权限为 0600 的本机凭证文件，
以及通过 `MIPRISM_PUBLISH_TOKEN` 从环境提供临时凭证。

```bash
miprism login
miprism publish --latest
miprism publication status --latest
miprism logout
```

CLI 默认连接 Community Benchmarks。使用其他部署时，可通过 `miprism login --server URL` 保存服务器地址，
或用 `--server` 和 `MIPRISM_SERVER` 为当前调用指定地址。

`publish` 支持实验 ID、实验目录和已有的 public MBP 包。MBP 1.2 客户端先查询网站能力及容量。网站未声明支持 1.2 时，命令给出已保存的本地包路径。旧版 ZIP 使用既有发布接口。发布前会展示固定快照与条款，
脚本可用 `--accept-policy community-policy-v1` 明确授权。回执按服务器、账号和 Bundle ID 保存。
网站审核通过后，回执会包含公开实验链接。已提交的原包也可通过
`miprism publication status /path/to/bundle.miprism.zip` 查询。

## 开发与验收

```bash
uv sync --all-extras
uv run ruff check src tests scripts
uv run pytest
uv build
```

在具备独立 cgroups v2 委托的 Linux x86_64 环境中运行 `MIPRISM_TEST_LINUX=1 uv run pytest`，额外检查实际墙钟时限、内存限制和子进程回收。测试用例的数据下载使用小型 ZIP 夹具。


可以在有委托 cgroup v2 的 Linux 机器上复现配对开销实验。默认在 6 个求解器与线程组合上运行 20 个模型、3 个 seed，每个组合用独立固定的物理 CPU 集合。全部模式需要 26 个可用物理核，可用 `--modes highs:1 scip:1` 限定组合，或用 `--instances PATH` 选择特定算例。报告按组合区分可比较耗时、终止状态变化、节点数变化和观测丢点。 [V100 实测报告](docs/observability-v0.2.0-benchmark.md)

```bash
uv run python scripts/measure_observability.py \
  --suite-path /data/MIPLIB-Benchmark --output "$HOME/.miprism/overhead-v020" \
  --seconds 15
```
