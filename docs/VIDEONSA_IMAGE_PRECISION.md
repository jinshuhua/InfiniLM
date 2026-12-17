# VideoNSA 图像精度问题定位与修复

- 日期：2026-12-17
- 分支：`cici/videonsa-ascend`

## 1. 现象

标准精度测试（5 条文本 + 5 张图片）中：

- 文本全部正常；
- 大图描述出现明显细节缺失：
  - `rgba.png`（800×600，实际 4 颗骰子、白色背景）：InfiniLM 输出“5 颗骰子、彩色条带”；
  - `vllm_helm_arch.png`（实际 S3→持久卷、init/deployment container）：InfiniLM 输出包含“阿里云、生产容器”等图中没有的内容。

## 2. 根因

- 模型 `preprocessor_config.json` 官方预处理配置：
  - `max_pixels = 12845056`
  - `min_pixels = 3136`
  - `patch_size = 14`，`merge_size = 2`
- InfiniLM `python/infinilm/base_config.py` 中 `--image-max-pixels` 默认值原为 **200704**（约 448×448），远低于官方值。
- 图像 token 数近似为 `pixels / (28*28)`，因此大图被压缩为少量图像 token：
  - `rgba.png`：InfiniLM prompt_tokens=263，vLLM=638；
  - `vllm_helm_arch.png`：InfiniLM prompt_tokens=263，vLLM=5423。

## 3. 修复

- 将 `--image-max-pixels` 默认值改为 **2,000,000**，保留大图更多细节。
- 修复后：
  - `rgba.png` prompt_tokens=638，与 vLLM 一致；描述变为“三个骰子、彩色条带”，与 vLLM 真 NSA 一致（仍与 vLLM dense 的“四个骰子、白色背景”不同）。
  - `vllm_helm_arch.png` prompt_tokens=2507，输出改善为“Kubernetes 部署、初始化容器、持久卷、部署容器”等。
- 测试结果目录：
  `/home/source/profiling_1217/precision_infinilm_cap2000000_20261217_094930/`

## 4. 仍存在的限制

- 若使用官方 12,845,056 上限，`vllm_helm_arch.png`（prompt_tokens=5423）会在 vision MLP/线性层大张量路径触发：

```text
Incompatible shape for view operation: old_shape=[21576,3420] old_strides=[3420,1] new_shape=[21576,3420]
```

- 3,000,000 上限（prompt_tokens=3825）仍失败；2,000,000（2507）通过。
- 该问题不是 NSA selection/window 数学问题；当前以 2M 安全上限规避。后续需要修复大图像 patch 数下的 view/vision-MLP 路径，才能恢复到官方 12.8M 上限。
- vLLM 使用官方 12.8M，图像 token 数明显更多；其真 NSA 与 dense 在骰子计数/架构描述上也有差异，因此图像细粒度质量的最终基准需要单独确认官方模型参考输出。
