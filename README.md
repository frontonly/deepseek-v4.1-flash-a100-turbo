# DeepSeek-V4.1-Flash · Ampere Turbo for A100/A800

## 推荐部署 1214

单机 8×A800 80GB 首选 [vLLM Backport v0.14.4-sm80](https://github.com/wtdcode/vllm-backport/blob/d23f1e12bd5661a987815c80b5cb5f99845e19f4/README.md#L202-L220) 发布镜像。使用原生 SM80 内核、TP8、NVFP4 压缩 KV 和 DSpark5。保留原始权重和 API 别名 `deepseek-ai/DeepSeek-V4.1-Flash`。新入口只需 Python 3.10+ 标准库和支持 GPU 的 Docker，无需构建旧镜像。

在仓库根目录执行。下载路径可改。第一条命令只预览示例，不需要权重或 Docker。

```bash
python3 launch_1214.py --dry-run
modelscope download --model deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision master --local_dir /data/models/DeepSeek-V4.1-Flash-1214
MODEL=/data/models/DeepSeek-V4.1-Flash-1214
python3 launch_1214.py "$MODEL" --verify
python3 launch_1214.py "$MODEL" --dry-run
```

按[部署与回滚指南](docs/deploy-1214.zh-CN.md)检查主机。**单机只有八张卡时，先排空并停掉旧推理容器。** 确认八卡已释放后启动，默认仅监听宿主机 `127.0.0.1:18005`。

```bash
python3 launch_1214.py "$MODEL"
```

1214 方案尚未完成 GPU 验收。该镜像对文本里字面特殊 token 的处理与 1214 参考编码有差异。[网关接入](router/README.md)和[压测](benchmarks/README.md)均使用单个 rank 0。

## 旧版实测范围

以下速度和评测数据来自旧版单机 8×A800-SXM4-80GB 或各评测注明的配置。A100 尚未独立复测。请勿把这些结果当作 1214 的实测值。

[测试方法](benchmarks/README.md) · [优化补丁](patches/manifest.json) · [评测详情](docs/agent-evaluation.md)

## 推理速度

单机持续吞吐，包含 reasoning token。短 coding 输入 78–90 token，effort100、temperature1、固定输出 1,024 token；每档预热 60 秒，测量完整 180 秒。C 表示客户端并发数。

<!-- CONCURRENCY_TABLE -->
| 并发 C | 输出吞吐（tokens/s） |
|---:|---:|
| 1 | **115.01** |
| 2 | **217.93** |
| 4 | **389.32** |
| 8 | **635.42** |
| 16 | **995.44** |
| 32 | **1,459.17** |
| 64 | **2,102.14** |
| 128 | **3,039.88** |
| 256 | **3,040.71** |
<!-- /CONCURRENCY_TABLE -->

此负载下 C128 已基本饱和，C256 主要增加排队。

![单机吞吐与消融](benchmarks/figures/single-node.svg)

[完整曲线复现](benchmarks/run_sweep.py) · [测试输入](benchmarks/data/short-coding-effort100.json.gz) · [结果校验](benchmarks/evidence-manifest.json)

真实长历史持续回放（1M 配置）：C128 两次为 **1,918.16 / 1,972.81 tokens/s**。输入 20,593–73,688 token、自然 EOS、完整计时 600 秒；回放已有工具结果。[长请求与社区优化实测](docs/round16-optimization.zh-CN.md)

## 优化与消融

保留 Marlin、DSpark5、CUDA Graph、FP8 KV 和 EPLB，在同一台机器、同一组 C128 请求上，逐步加入 dense BF16 分派和 EP8 通信优化。每档重复两次，报告均值及相对上一档的变化。

<!-- ABLATION_TABLE -->
| 配置 | 吞吐均值（tokens/s） | 相对上一档 |
|---|---:|---:|
| 基础：Marlin dense + NCCL EP8 | **2,842.48** | — |
| + dense BF16 分派（≥32 行） | **2,926.08** | +2.94% |
| + custom EP8 AG/RS | **2,970.50** | +1.52% |
<!-- /ABLATION_TABLE -->

dense BF16 在加载时准备稠密权重，较大 batch 直接调用 BF16 GEMM；EP8 对满足条件的等长 BF16 消息启用 custom AllGather/ReduceScatter。

其他补丁包括 SM80 candidate-only MQA、稀疏 attention tile 调优、DSpark 草稿 EPLB 隔离，以及 DSML 流式工具调用修复。未单独测得整模收益的补丁不标注加速百分比。[消融明细](docs/concurrency-and-short-requests.zh-CN.md)

## Agent 与问答评测

| 测试 | 分数 | 口径 |
|---|---:|---|
| SWE-bench Verified | **87.0%**（87/100） | effort75；seed42 固定子集；环境复评后 |
| DeepSWE | **67.26%**（76/113） | effort75，512K；包含中断恢复 |
| GPQA Diamond | **88.89%**（176/198） | Pass@1，effort100 |
| GSM8K | **95.53%**（1,260/1,319） | 8-shot CoT，宽松提取 + 精确匹配 |

SWE-bench 的 87/100 是此前修复后完成的 100 题固定子集结果；独立的 effort100 全量 500 题收据为 406/500 原始、417/500 环境复评，详见[评测记录](docs/agent-evaluation.md)。

SWE500 实际处理过 345,995-token 输入，累计 29,964 模型轮、41,043 工具调用。[逐任务记录与评测协议](docs/agent-evaluation.md)

## 回退到 v0.13.0 自定义镜像

**TP4×DP2 · EP8 · DSpark5 · CUDA Graph · FP4 Marlin · FP8 MLA KV · GPU 前缀缓存**

显存预算 **0.90**，上下文 **1M（1,048,576）**，chunk **8,192**。先排空并停止新实例。优先重启保留的旧容器。仅在旧容器已删除时重新创建，缺少旧镜像时才需要构建。

```bash
pip install -r requirements.txt
docker image inspect deepseek-v41-sm80:local >/dev/null || docker build -t deepseek-v41-sm80:local .
python launch.py /path/to/existing/DeepSeek-V4.1-Flash --port 8083 --dry-run
python launch.py /path/to/existing/DeepSeek-V4.1-Flash --port 8083
```

Dockerfile 自动校验并安装补丁，启动器挂载已有权重。[参数](config/serve.json) · [环境变量](config/environment.json) · [构建验收状态](docs/release-plan.zh-CN.md)

```bash
curl http://127.0.0.1:8083/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"Implement an LRU cache in Python."}],"max_tokens":4096,"chat_template_kwargs":{"thinking":true,"reasoning_effort":100}}'
```

[Apache-2.0](LICENSE) · [第三方声明](NOTICE)
