# MBP 1.2 对接契约

MBP 1.2 包含一个 `index.miprism.zip` 和一个 `blobs/` 目录。便携 ZIP 只存放这两类已压缩的成员。入口文件名、数据上限、对象引用和隐私政策由验证器核对。Schema 和注册表随 wheel 交付。 [Schema 与注册表](../src/miprism/protocol/schemas/1.2/)

## 内容与身份

- 索引复用 Experiment、Instance、Configuration、Task、Environment 和 Run。新增冻结的 `observation_plan.json`、每实例至多一条的 `feature_profiles.jsonl` 和每终态 Run 一条的 `observations.jsonl`。索引上限为 16 MiB 压缩、64 MiB 展开、10,000 个 Task 和 20,000 次 Attempt。
- `plan_digest` 绑定现有四个计划文件及 `observation_plan.json` 的原始 SHA-256。Bundle ID 为规范 Manifest 的 SHA-256。JSON 使用 RFC 8785，JSONL 每条以 LF 结束。Feature ID 包含采集时间与测量。
- 块名为 `<sha256>.jsonl.zst`，哈希覆盖解压后的规范 JSONL。每块最多 4 MiB 展开、32,768 条记录，每条最多 64 KiB。Zstandard 用于运输，重编码为等价的单帧不会改变 Bundle ID。
- 读取方先用 `miprism.protocol.package.read_index` 核验索引，再用 `validate_blobs` 核验实际块、跨文件引用和完整覆盖。完整目录或便携 ZIP 可直接传给 `validate_exchange`。旧版固定七文件 ZIP 仍可用 `miprism.protocol.bundle.validate_bundle`。
- `feature_profiles.jsonl` 和 `observations.jsonl` 中的 `withheld` 表示用户未公开对应数据。`not_collected` 表示观测关闭。外部超时、OOM、中断和缺失覆盖与 L0 终态共同呈现。

## 发布客户端与服务器

现有 ZIP 发布和回执路径继续接受 MBP 1.0/1.1。1.2 的分块流程在本地模拟服务验收，生产网站需部署对应能力后才能处理 1.2 包。

| 请求 | 合约 |
| --- | --- |
| `GET /api/v1/bundles/capabilities` | 无凭证能力查询。返回 `protocol_versions` 和 `mbp_1_2` 中的索引、任务、Attempt、单块和总量预算。现有站点可用 HTTP 404 表示此能力尚不可用。 |
| `POST /api/v1/bundles/sessions` | 以 `application/zip` 传已冻结索引。请求绑定账号、条款版本和 Bundle ID，响应包含 `upload_id`、`bundle_id` 与 `missing_blobs`，或已存在的有效回执。 |
| `PUT /api/v1/bundles/sessions/{upload_id}/blobs/{sha256}` | 以 `application/zstd` 上传协商所需的块。对同一会话和块幂等。服务器检查该块属于会话和索引，按账号验证并暂存。 |
| `POST /api/v1/bundles/sessions/{upload_id}/commit` | 核验全部成员后原子提交索引、对象引用与回执。回执含 `protocol_version`、`account_id`、`consent_version`、已接收块数量及现有回执字段。 |
| `GET /api/v1/bundles/{bundle_id}` | 从当前账号查询回执。网络中断或响应丢失时，客户端用这一路径确认是否已经提交。 |

客户端仅对已确认的冻结包发送索引与块。请求使用当前账号的 publish token。`Idempotency-Key` 是 Bundle ID，`Miprism-Consent-Version` 是用户明确接受的政策版本。服务端按账号隔离暂存块，只有完整提交后才登记包的成员关系。旧快照晚到只追加可验证的相同成员，冲突原子回滚。CLI 为限流、网络中断和服务端错误提供有限重试。

[合成 MBP 1.2 一致性样例](../src/miprism/protocol/conformance/synthetic-observability.miprism-package.zip)
