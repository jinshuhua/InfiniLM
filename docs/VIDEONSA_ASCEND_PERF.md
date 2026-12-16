# VideoNSA Ascend 性能与精度测试（InfiniLM）

- 分支：`cici/videonsa-ascend`
- 测试日期：2026-12-16
- 环境：240 宿主机，容器 `infinilmrc1`，模型 `/home/source/VideoNSA`
- 服务：`infinilmrc1` 内 InfiniLM 服务，卡14/端口19860；vLLM 服务卡9/端口19850
- 方式：无 profiler、单轮、`vllm bench serve`，VideoNSA 真 NSA；mamba 测试进程已停止，避免争用
- 输出：所有结果目录位于 `/home/source/profiling_1216/perf_baseline/`

## 1. 前四个 case 单轮 E2E 对比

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

## 2. case3 明细

| 指标 | InfiniLM | vLLM (true NSA) |
|---|---:|---:|
| E2E mean | 5,297.99 ms | 6,961.12 ms |
| TTFT mean | 129.84 ms | 964.53 ms |
| TPOT mean | 27.058 ms | 31.396 ms |

- InfiniLM case3 结果目录：`perf_baseline/case3_infinilm_20261216_150155/`
- vLLM case3 结果目录：`perf_baseline/case3_vllm_20261216_145258/`
- InfiniLM 当前以 `nsa_check executed=1 path=official_batch` 证明视频 prefill 走了真 NSA。
- vLLM 以 `nsa_check executed=1 model=videonsa` 证明；该服务在 eager 模式下运行，日志只有一条。

## 3. 精度验证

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

## 4. 结论与未完成项

- 本轮按用户要求完成了 VideoNSA **前四个 case 的两个框架单轮对比**，InfiniLM 全部满足 `≤0.8 × vLLM`。
- 尚未执行最终 `5 case × 3 轮中位数` 验收；本文件中的数字均为单轮。
- Mamba 性能本轮不优化；历史 mamba 验收进程已停止，避免影响 VideoNSA 测量。
