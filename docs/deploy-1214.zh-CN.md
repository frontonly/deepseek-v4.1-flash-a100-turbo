# 单机 8×A800 80GB 部署 DeepSeek-V4.1-Flash-1214

本指南使用 [Backport v0.14.4](https://github.com/wtdcode/vllm-backport/blob/d23f1e12bd5661a987815c80b5cb5f99845e19f4/README.md#L202-L220) 的 TP8 示例。每台机器运行一个 DP rank。新入口直接启动发布镜像。旧 Dockerfile、补丁、TP4×DP2 配置和缓存均保留供回退。1214 仍需在部署机实测。

## 1. 预检部署机

在 Linux amd64 主机的仓库根目录运行。准备 Python 3.10+、Docker、NVIDIA Container Toolkit 和 ModelScope CLI。

```bash
uname -m
nvidia-smi --query-gpu=index,name,compute_cap,memory.total,memory.free,driver_version --format=csv
nvidia-smi topo -m
nvidia-container-cli --version
docker info --format '{{.Architecture}} {{json .Runtimes}} {{.DockerRootDir}}'
free -h
df -h /data/models /dev/shm "$(docker info --format '{{.DockerRootDir}}')"
docker system df
ss -ltn | grep -E ':(8083|18005|28180|30100|30101)\b'
```

- 确认 Docker 可见八张 CC 8.0 卡。核对 NVLink、P2P、NUMA 和 NVSwitch 主机的 Fabric Manager 状态。启动器使用 `--gpus all`，仅在分配给该实例的八卡主机使用。
- 新旧镜像均为 CUDA 13.0.3。优先使用可用的 R580 或更新驱动。无需为此安装宿主 CUDA Toolkit。若使用旧数据中心驱动，先对照[镜像说明](https://github.com/wtdcode/vllm-backport/blob/d23f1e12bd5661a987815c80b5cb5f99845e19f4/README.md#L36-L40)和 [NVIDIA 前向兼容矩阵](https://docs.nvidia.com/deploy/cuda-compatibility/latest/forward-compatibility.html)确认具体分支。只有在支持的组合上才加 `--cuda-compat`。它向容器传入 `VLLM_ENABLE_CUDA_COMPATIBILITY=1`，仍需检查 CUDA 库加载和 JIT。旧自定义镜像曾强制优先加载 compat 库。
- Engram 通过 UVA 读取锁页主存。按 [1214 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)估算，TP8 单份表及缩放因子约占 188.83 GiB，计算式为 `(384006168+384016682)×(256+8)` 字节。另留分配取整、加载、文件缓存及通信空间。检查容器内存上限。启动器保留 `memlock=-1` 和私有 IPC，`512g` 是容器共享内存上限。
- 新权重分片合计 510,296,712,944 字节，约 475.25 GiB。两版同时保留需要约 951 GiB，再另留临时文件、镜像解包和编译缓存空间。先记录旧容器、镜像 ID、挂载和网关配置。

## 2. 下载并校验

使用新的自包含目录，保留旧权重和索引。可先在没有模型的机器预览示例命令。

```bash
python3 launch_1214.py --dry-run
modelscope download --model deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision master --local_dir /data/models/DeepSeek-V4.1-Flash-1214
MODEL=/data/models/DeepSeek-V4.1-Flash-1214
python3 launch_1214.py "$MODEL" --verify
python3 launch_1214.py "$MODEL" --dry-run
```

[ModelScope](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214) 的 `master` 会移动。本次核对的提交是 `75a579cd8e242398f328cdafa8b696b67d64d56e`，与 [Hugging Face 固定快照](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) 的 48 个分片、模型配置、权重索引、两个 tokenizer 文件及 Jinja 模板的公开 SHA-256 和字节数一致。若 master 内容已变，使用上述固定版本重新准备干净目录。

`--verify` 只按[清单](../config/1214-manifest.json)流式计算 53 个文件的 SHA-256，成功后退出。请用普通文件，整个快照目录内不能含软链接。主机同一用户的 `$XDG_CACHE_HOME/dsv41-1214`（默认 `~/.cache/dsv41-1214`）记录验证结果。后续指定目录的预览和启动检查清单、路径、分片集合、大小、设备、inode、修改及状态变更时间，并重新散列五个小文件。缓存丢失或文件变更后重新执行 `--verify`。快速检查不能检测保留文件属性的底层数据损坏，可疑时重新全量校验。不要在运行或校验期间覆盖快照。

## 3. 排空旧服务再启动

先移除旧后端的流量入口，等待 SSE 完成、running 和 waiting 清零，再按原编排方式停止旧推理容器。保留旧容器及卷。**改端口不能让两套实例同时占用同一组八卡。** 用 `nvidia-smi` 确认八卡已释放后执行下列命令。

```bash
python3 launch_1214.py "$MODEL"
docker logs -f dsv41-1214-tp8-0144
```

默认端口为 `127.0.0.1:18005`，容器内为 8083。远端网关需要显式指定 `--bind <本机内网IPv4> --port 18005`，并限制来源。该入口没有配置鉴权。新卷为 `dsv41-1214-tp8-0144-runtime` 和 `dsv41-1214-tp8-0144-cache`。

[服务配置](../config/serve-1214.json)锁定 [Docker Hub 的 linux/amd64 子清单](https://hub.docker.com/v2/repositories/lazymio/vllm-backport/tags/v0.14.4-sm80) `sha256:2d190ca12fdf75509184f700a76e433b826d9e67fcc356f9b2c39d29b967d6b1`。标签索引为 `sha256:9eaf8c1451ada3f452ae849d4f2e3e65d8924980d907c0dbb25e9f5ea33f5438`。镜像入口已经是 `vllm serve`，镜像名后直接跟模型目录。不要把该镜像传给旧 `launch.py --image`。

## 4. 验收内核与接口

在启动日志里同时查找以下两行。

```text
Using DeepSeek's nvfp4_ds_mla KV cache format.
DSA indexer on SM80: MXFP4 cache, one decode row per token
```

[原生 SM80 路径](https://github.com/wtdcode/vllm-backport/blob/d23f1e12bd5661a987815c80b5cb5f99845e19f4/vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/__init__.py#L3-L17)用 CuTe DSL 解码，再由 BF16 Tensor Core 计算。省略 `--kv-cache-dtype` 后，[模型层](https://github.com/wtdcode/vllm-backport/blob/d23f1e12bd5661a987815c80b5cb5f99845e19f4/vllm/models/deepseek_v41/attention.py#L229-L259)选择 NVFP4 压缩记录，窗口仍是 MXFP8，索引键是 MXFP4。保留官方混合精度权重。不要指定普通 `nvfp4`、旧 `fp8_ds_mla`、注意力后端、稀疏索引 logits 或 `VLLM_DSV41_SM80_TRITON=1`。Triton 回退也能显式指定 NVFP4，所以还要核对索引器日志。

检查 Engram 锁页、DSpark5 本地 argmax 和两类图捕获。查找 `Capturing CUDA graphs (PIECEWISE)`、`Capturing CUDA graphs (FULL)` 及 `Graph capturing finished`，确认没有降级或 OOM。示例捕获列表在该版本可能提示弃用。自动启用 breakable 图时，torch.compile 的 mode 为 NONE 仍可捕获图。上游未固定最大并发数。先小流量预热，再按显存和排队情况逐级加压。

```bash
API=http://127.0.0.1:18005
curl -fsS "$API/health"
curl -fsS "$API/v1/models"
curl -fsS "$API/metrics" | grep -E 'vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|num_preemptions_total|generation_tokens_total)'
curl -fsS "$API/tokenize" -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"literal <think> and ｜DSML｜"}],"chat_template_kwargs":{"thinking":false}}'
```

**已知差异**　本标签的 Python 编码器仍将整段提示编码，未包含 [vLLM #68468](https://github.com/vllm-project/vllm/pull/68468)。按 [1214 参考协议](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md#L57-L66)，上述用户文本不应产生控制 ID 128821、128825。工具结果也应按普通文本处理，字面图像占位符可能报错。对比实际 token ID，单看渲染字符串无法判断。如果业务依赖这些语义，先等含修复的版本或单独移植并回归，不能只替换模板。

运行[工具及前缀检查](../benchmarks/README.md)，验证普通与流式响应、同轮双工具、参数分片和乱序回填。另测思考开关、截断或孤立的 invoke、图像、冷暖长文及实际并发。拒绝缺失权重、乱码、重复或遗漏调用、NCCL 错误和资源不足的实例。确认 [TP8 网关](../router/README.md) 只有 rank 0，直连与网关结果一致后再切流量。旧吞吐数字只用于历史对照。

## 5. 回退

摘除新后端并排空。新实例有 600 秒关闭宽限，Docker 停止超时为 660 秒。停掉新容器后确认显存释放，按原名称重启留存的旧容器，恢复原网关配置和两个 DP rank。若原容器已删除，用原权重和保留的旧镜像重新创建。

```bash
python launch.py /path/to/existing/DeepSeek-V4.1-Flash --port 8083 --dry-run
python launch.py /path/to/existing/DeepSeek-V4.1-Flash --port 8083
```

确认旧端口健康、模型别名和工具调用正常后恢复流量。再次创建同名新容器前先检查是否已有停止的同名容器，避免直接复用变更前的挂载。

## CPU 回归测试

在独立 Python 环境中执行。测试使用小型快照、记录参数的 Docker 替身和回环 HTTP 模拟后端，无需模型权重、Docker 或 GPU。

```bash
python -m pip install -r requirements.txt 'aiohttp>=3.9,<4' pytest
python -m pytest -q
```
