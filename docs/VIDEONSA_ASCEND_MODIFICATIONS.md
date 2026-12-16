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
  - 增加官方 CANN NSA prefill 实现、ACLNN 调用、padding 与 mask 处理；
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
  - greedy 采样路径实验：`INFINILM_BATCH_TOPK=1` 的 batched TopK 分支保留但默认关闭（实测慢于逐行 Argmax，不作为默认配置）。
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

- 性能：4 个 case 的 InfiniLM/vLLM 单轮对比见 `VIDEONSA_ASCEND_PERF.md`；InfiniLM 在 case1~4 全部满足 `E2E_InfiniLM <= 0.8 * E2E_vLLM`。
- 精度：文本 5 条全部正确；图像 5 条均返回合理描述，但细粒度计数/文字存在模型级差异，详见性能文档。
- 最终验收仍建议按 5 case × 3 轮取中位数执行。
