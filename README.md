# miprism

miprism 在 Linux x86_64 上运行可复现的单机 MILP 测评，支持 HiGHS、Gurobi 和 SCIP。

## 安装与启动

在源码目录中安装，可选 extras 为 `highs`、`gurobi` 和 `scip`。

```bash
uv tool install '.[highs]'
miprism doctor
miprism run
```

`doctor` 用 BenchExec 实测 CPU 绑核、内存和外部时限。需要 Linux cgroups v2，并为执行进程委托 `cpu`、`cpuset` 和 `memory`。Gurobi 的许可证由当前求解器环境提供。 [BenchExec Linux 安装文档](https://github.com/sosy-lab/benchexec/blob/3.38/doc/INSTALL.md#setting-up-cgroups-v2-on-machines-with-systemd)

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

CLI 支持逗号分隔的求解器、线程数和 seed。使用 TOML 可为各求解器传递不同的原生参数。统一参数与原生参数有冲突时，预检会返回错误。gap 为相对比例，结果保留各求解器的原生语义。

```bash
miprism plan examples/experiment.toml
miprism run examples/experiment.toml --no-tui
miprism status "$miprism_run_dir"
miprism resume "$miprism_run_dir" --no-tui
miprism export "$miprism_run_dir" --format jsonl
miprism export "$miprism_run_dir" --format csv --all-attempts
```

把 `miprism_run_dir` 设置为 `run` 打印的目录。实验目录包含解析后的 TOML、包含算例指纹的计划、环境快照和 SQLite。默认续跑待运行和中断任务，`--retry-failed` 可追加重试。导出默认每任务包含最近一次已提交尝试，`--all-attempts` 可查看尝试历史。

默认求解器时限 60 秒。BenchExec 的墙钟时限默认多 30 秒，涵盖模型载入和结果写出，可通过 `--wall-limit` 覆盖。求解器正常返回时限是已完成的测评结果，外部墙钟超时或 cgroup OOM 记为失败。缺失的数据在 JSONL 中为 `null`，在 CSV 中为空。

`--container` 启用 BenchExec namespaces，需要主机提供相应的命名空间和 overlay 支持。可以先用 `miprism doctor --container` 验证。网络许可证通常应使用默认的非容器执行模式。

## 开发与验收

```bash
uv sync --all-extras
uv run ruff check src tests
uv run pytest
uv build
```

在具备独立 cgroups v2 委托的 Linux x86_64 环境中运行 `MIPRISM_TEST_LINUX=1 uv run pytest`，额外检查实际墙钟时限、内存限制和子进程回收。测试用例的数据下载使用小型 ZIP 夹具。
