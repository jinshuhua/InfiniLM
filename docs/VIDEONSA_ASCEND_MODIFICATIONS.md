# VideoNSA Ascend 适配修改说明（InfiniLM）

- 分支：`cici/videonsa-ascend`
- 基线：`3a630d1`（`adapt/mamba-videonsa`）
- 作者：`cici <2408761464@qq.com>`
- 日期：2026-12-16
- 说明：本提交包含当前工作区中已经通过本轮 VideoNSA 测试的代码；Mamba 适配文件一并保留（Mamba 性能本轮不再优化）。

## 1. VideoNSA 真 NSA 路径

InfiniLM 的 VideoNSA 视频 token 在 prefill 阶段走真实 NSA（非 dense 回退），decode 保持 dense 路径。

- 短序列（压缩 block 数不超过 `kNsaSelectBlocks=32`，即全部 block 被选中）：走 `nsa_prefill_vision_batch` 的 all-selected FIA batch 路径。
- 长序列：走 `nsa_prefill_aclnn` / `NsaSelectedAttention` 官方 CANN 路径；官方 `global64` head 布局（28 query head 复制为 64，含 8 个零 head，最后成对平均）。
- 每段 prefill 遵守官方 `_mixed_attention` 语义：
  - 所有 query 计算 `NSA(vision_only_q, vision_only_k/v)`；
  - 文本 query 的 NSA 项为 `q=0, gates=sigmoid(0)=0.5`，不删除；
  - dense 项为 `(text_only_q, full_k/v)`；
  - 纯文本 segment 不进入 NSA。
- 本轮保留短/长两种实现，因为短序列的全选优化是当前 case3/case1/case4 性能的关键。

## 2. 主要实现与优化点

- `csrc/models/videonsa/nsa_aclnn.cpp`
  - 通过 InfiniOps `NsaSelectedAttention` 算子完成官方 CANN selected-attention 调用，模型侧只保留 padding、top-k、mask 与分支组合；
  - 提供短序列批量 all-selected 路径 `nsa_prefill_vision_batch` 与长序列 `nsa_prefill_aclnn`；
  - 用进程级共享标志在首次真实执行时打印一次 `[VNSA] nsa_check executed=1 path=...`。
- `csrc/models/videonsa/videonsa_attention.cpp` / `.hpp`
  - 接入真实 NSA prefill；按 segment 处理文本/视频 token；
  - 文本 segment 隔离、prefill 日志收敛（`VIDEONSA_PREFILL_MODE_LOG=1` 才输出详细路径）；
  - decode dense 路径、mask/缓存相关优化。
- `csrc/models/videonsa/videonsa_for_conditional_generation.*`、`videonsa_vision.*`
  - VideoNSA 模型/视觉编码器适配。
- `python/infinilm/processors/videonsa_processor.py`、`python/infinilm/server/inference_server.py`
  - 多模态输入、请求处理、服务启动适配。
- `csrc/engine/request_sampling.cpp`
  - greedy BF16 采样：保留 `INFINILM_BATCH_CAST_ARGMAX=1` 的整批 FP32 Cast + 逐行 Argmax，以及 `INFINILM_BATCH_ARGMAX_2D=1` 的 2D Argmax 路径；两者均为显式开关，默认关闭。
  - 已移除实测更慢的 `INFINILM_BATCH_TOPK` 实验分支。
- `csrc/models/mamba/mamba_for_causal_lm.*` 等
  - 保留已完成的 Mamba 适配；本轮 Mamba 性能不优化。
- `.gitmodules`
  - InfiniCore 子模块 URL 指向 `jinshuhua/InfiniCore`。

## 3. 构建要求

- xmake 使用部署包内的路径：
  - `/home/source/jsh/jiuge-model/small-model/deploy/pkg/xmake/xmake`
  - 需要 `XMAKE_PROGRAM_DIR=/home/source/jsh/jiuge-model/small-model/deploy/pkg/xmake/share/xmake`
- 必须设置 `INFINILM_CXX11_ABI=1`，与 PyTorch/InfiniOps 的 C++11 ABI 对齐；否则会遇到 `TopKTopPSamplingFromLogits::Make` 未定义符号。
- 本轮已验证的构建产物可通过 `python3 -c "import _infinilm"`（设置运行时库路径后）。

## 4. 测试说明

- 性能：4 个 case 的 InfiniLM/vLLM 单轮对比见 本文档第 8 节；InfiniLM 在 case1~4 全部满足 `E2E_InfiniLM <= 0.8 * E2E_vLLM`。
- 精度：文本 5 条全部正确；图像 5 条均返回合理描述，但细粒度计数/文字存在模型级差异，详见性能文档。
- 最终验收仍建议按 5 case × 3 轮取中位数执行。


## 5. 代码整理记录（2026-12-18）

- 清理 `nsa_aclnn.cpp` 中已无调用的 host/per-group 辅助实现、旧 `NsaInputs`/`build_padded_inputs` 链路、NSA parity 调试分支，以及对应的过期环境变量。Ascend 专用实现继续封装在 `nsa_aclnn.cpp` 的编译期后端保护之后；非 Ascend 构建仅保留原有显式失败/回退接口。
- 删除 `videonsa_attention.cpp` 中已经不可达的 `prefill_fallback` 分支、`VIDEONSA_PREFILL_IMPL`/`device_prefill` 旧分派，以及 `VIDEONSA_GATE_GATE_MAJOR`、`VIDEONSA_ACLNN_NO_TEXT_RESIDUAL` 等历史 A/B 开关；官方 NSA + dense residual 语义保持单一实现。
- 删除 `request_sampling.cpp` 中实测更慢且未采用的 `INFINILM_BATCH_TOPK` 实验分支；保留的采样优化（`INFINILM_BATCH_CAST_ARGMAX`、`INFINILM_BATCH_ARGMAX_2D`）均为显式环境变量开关，默认不改变其他后端/模型行为。
- 删除未进入默认路径、且实测无收益的长序列 varlen 合并实验代码；长序列继续走官方 `NsaSelectedAttention` 逐段路径。
- 清理 `python/infinilm/__init__.py` 中对应的过期配置项，并将 `nsa_aclnn.cpp` 的行尾统一为 LF。
- 源码树中的 `.bak_*` 调试备份已移出仓库；`multimodal.py` 保留 RGBA 图像白底合成修正，确保图像输入对白底透明图一致。

## 6. 构建开关与权重兼容整理（2026-12-19）

- Ascend ACLNN 支持改为显式开启：
  - 环境变量：`INFINILM_ENABLE_ASCEND=1`；
  - 或 xmake option：`xmake f --ascend=y`。
- 未开启时 `INFINILM_HAVE_ASCEND` 不定义，和普通非 Ascend 构建保持一致；开启时会检查 `ASCEND_ROOT` 下的 ACL 头文件，并链接 `opapi`/`ascendcl`。
- 删除 Mamba 的 `backbone.embedding.* → backbone.embeddings.*` 兼容映射；当前 `mamba-1.4b-hf` 权重本身使用复数 `backbone.embeddings`。旧版本的单数 key 权重不再自动兼容。

## 7. NSA selected attention 迁移到 InfiniOps（2026-12-19）

- InfiniOps 新增 `infini::ops::NsaSelectedAttention`：
  - base/operator 声明：`src/base/nsa_selected_attention.h`；
  - Ascend provider：`src/native/ascend/ops/nsa_selected_attention/kernel.h`；
  - 该 operator 内部封装 ACLNN，InfiniLM 不再直接包含 ACL/ACLNN 头文件、创建 ACL 描述符、管理 ACL stream/workspace。
- 同一适配分支还包含 InfiniOps 的 Mamba/NSA custom ops、FM9G70 flash-attention ABI patch，以及 batch sampling 需要的 2D row argmax provider。
- InfiniLM `nsa_aclnn.cpp` 改为调用 InfiniOps operator：
  ```cpp
  infini::ops::NsaSelectedAttention(...)
  ```
  保留模型侧需要负责的 global-64 padding、compressed block top-k、window 分支和 gate 组合。
- 同步更新依赖：
  - InfiniOps：`66c5cab`
  - InfiniCore：`9ed74d87`

---

## 8. 性能与精度测试记录

- 分支：`cici/videonsa-ascend`
- 测试日期：2026-12-16
- 环境：240 宿主机，容器 `infinilmrc1`，模型 `/home/source/VideoNSA`
- 服务：`infinilmrc1` 内 InfiniLM 服务，卡14/端口19860；vLLM 服务卡9/端口19850
- 方式：无 profiler、单轮、`vllm bench serve`，VideoNSA 真 NSA；mamba 测试进程已停止，避免争用
- 输出：所有结果目录位于 `/home/source/profiling_1216/perf_baseline/`

### 8.1 前四个 case 单轮 E2E 对比

| case | 并发 | 输入/输出 | prompts | InfiniLM E2E (ms) | vLLM E2E (ms) | InfiniLM/vLLM | 结果 |
|---|---:|---|---:|---:|---:|---:|---|
| case1 | 4 | 1280/1280 | 16 | 23,847.89 | 40,762.40 | 0.5850 | ≤0.8 |
| case2 | 4 | 4608/4608 | 16 | 99,701.32 | 151,439.62 | 0.6584 | ≤0.8 |
| case3 | 16 | 192/192 | 64 | 5,297.99 | 6,961.12 | 0.7611 | ≤0.8 |
| case4 | 16 | 1280/1280 | 16 | 37,135.37 | 51,723.29 | 0.7180 | ≤0.8 |

- 所有 case 均 `completed` 与预期一致（case1/2/4 为 16，case3 为 64）。
- vLLM 侧 `case3` 当前真实 NSA E2E 为 **6,961.12 ms**，低于 7 s；未完全达到 6.5 s 的目标。
- vLLM 当前真 NSA 的一次性证明日志：`[VNSA] nsa_check executed=1 model=videonsa`。
- InfiniLM 当前真 NSA 的一次性证明日志：`[VNSA] nsa_check executed=1 path=official_batch`（短序列）或 `path=official_global64`（长序列）。

### 8.2 case3 明细

| 指标 | InfiniLM | vLLM (true NSA) |
|---|---:|---:|
| E2E mean | 5,297.99 ms | 6,961.12 ms |
| TTFT mean | 129.84 ms | 964.53 ms |
| TPOT mean | 27.058 ms | 31.396 ms |

- InfiniLM case3 结果目录：`perf_baseline/case3_infinilm_20261216_150155/`
- vLLM case3 结果目录：`perf_baseline/case3_vllm_20261216_145258/`
- InfiniLM 当前以 `nsa_check executed=1 path=official_batch` 证明视频 prefill 走了真 NSA。
- vLLM 以 `nsa_check executed=1 model=videonsa` 证明；该服务在 eager 模式下运行，日志只有一条。

### 8.3 精度验证

测试脚本：`/home/source/jsh/jiuge-model/small-model/test_artifacts_1214/videonsa_infinilm/precision.sh`
（5 条文本 + 5 张真实图，temperature=0，max_tokens=250）。

- 文本 5/5 正确：
  - `中国的首都是北京。`
  - `1+1等于2。`
  - 机器学习定义
  - `The capital of France is Paris.`
  - `3+3=6.`
- 图像 5/5 有合理主题描述，但细粒度识别并非全部正确：
  - `image.png`：夕阳海面，正确。
  - `image1.png`：OCR 为 “Hello, AI world!”，正确。
  - `image2.png`：原文 “But, Safe is important!”；InfiniLM 输出“但是，安全是很重要的！”，语义可接受。
  - `rgba.png`：实际为 **4 颗骰子、白色背景**；InfiniLM 输出“五颗骰子……彩色条带”，**细节不正确**。
  - `vllm_helm_arch.png`：实际为 S3→持久卷、init container 等待、deployment container；InfiniLM 输出包含“阿里云容器服务、生产容器”等图中没有的内容，**部分不正确**。
- 与上一轮相同脚本的输出一致；本轮 InfiniLM 代码修改未表现出新的文本/图像回归，但图像计数/OCR 细微文字仍属模型级限制，不能宣称逐字/逐数量级完全正确。

当前栈的精度输出目录：
`/home/source/profiling_1216/precision_infinilm_20261216_225802/`

### 8.4 结论与未完成项

- 本轮按用户要求完成了 VideoNSA **前四个 case 的两个框架单轮对比**，InfiniLM 全部满足 `≤0.8 × vLLM`。
- 尚未执行最终 `5 case × 3 轮中位数` 验收；本文件中的数字均为单轮。
- Mamba 性能本轮不优化；历史 mamba 验收进程已停止，避免影响 VideoNSA 测量。

---

## 9. 图像精度问题定位与修复

- 日期：2026-12-17
- 分支：`cici/videonsa-ascend`

### 9.1 现象

标准精度测试（5 条文本 + 5 张图片）中：

- 文本全部正常；
- 大图描述出现明显细节缺失：
  - `rgba.png`（800×600，实际 4 颗骰子、白色背景）：InfiniLM 输出“5 颗骰子、彩色条带”；
  - `vllm_helm_arch.png`（实际 S3→持久卷、init/deployment container）：InfiniLM 输出包含“阿里云、生产容器”等图中没有的内容。

### 9.2 根因

- 模型 `preprocessor_config.json` 官方预处理配置：
  - `max_pixels = 12845056`
  - `min_pixels = 3136`
  - `patch_size = 14`，`merge_size = 2`
- InfiniLM `python/infinilm/base_config.py` 中 `--image-max-pixels` 默认值原为 **200704**（约 448×448），远低于官方值。
- 图像 token 数近似为 `pixels / (28*28)`，因此大图被压缩为少量图像 token：
  - `rgba.png`：InfiniLM prompt_tokens=263，vLLM=638；
  - `vllm_helm_arch.png`：InfiniLM prompt_tokens=263，vLLM=5423。

### 9.3 修复

- 将 `--image-max-pixels` 默认值改为 **2,000,000**，保留大图更多细节。
- 修复后：
  - `rgba.png` prompt_tokens=638，与 vLLM 一致；描述变为“三个骰子、彩色条带”，与 vLLM 真 NSA 一致（仍与 vLLM dense 的“四个骰子、白色背景”不同）。
  - `vllm_helm_arch.png` prompt_tokens=2507，输出改善为“Kubernetes 部署、初始化容器、持久卷、部署容器”等。
- 测试结果目录：
  `/home/source/profiling_1217/precision_infinilm_cap2000000_20261217_094930/`

### 9.4 仍存在的限制

- 若使用官方 12,845,056 上限，`vllm_helm_arch.png`（prompt_tokens=5423）会在 vision MLP/线性层大张量路径触发：

```text
Incompatible shape for view operation: old_shape=[21576,3420] old_strides=[3420,1] new_shape=[21576,3420]
```

- 3,000,000 上限（prompt_tokens=3825）仍失败；2,000,000（2507）通过。
- 该问题不是 NSA selection/window 数学问题；当前以 2M 安全上限规避。后续需要修复大图像 patch 数下的 view/vision-MLP 路径，才能恢复到官方 12.8M 上限。
- vLLM 使用官方 12.8M，图像 token 数明显更多；其真 NSA 与 dense 在骰子计数/架构描述上也有差异，因此图像细粒度质量的最终基准需要单独确认官方模型参考输出。
