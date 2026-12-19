"""VRAM layer for scripts/train/moss.py, adapters on an 8 GB GPU: the `minimal` profile
(two resident streamed blocks, activation and gradient offload, host AdamW states) at
4608 tokens (two 768x768 pairs greedily batched to the cap); the text encoder stays
resident on the host, 8 batches per pass, because streaming its layers through the card
dies at the kernel-probe cuMemAlloc; a checkpoint every 30 minutes as well as every
SAVE_EVERY steps. Precision stays with the precision knobs. Composed after the algorithm
layer; see docs/guides/configs.md and docs/concepts/profiles.md."""

MEMORY_PROFILE = "minimal"
# 8 GB 上按 768² 训练：1024² 的激活加上流式权重会把卡吃穿（实测 1024² 在
# 这张卡上从没进过第一个 step）。tokens 也跟着收到 768² 的一张图 + 字幕。
TARGET_AREA = 589824
# 4608 = 两步 768² 拼一批（BATCHING='tokens' 贪心拼到上限）。2560 只够 1 张，
# 实测 4608 与 2560 步速相同（3.3 s/步）、峰值只多 0.03 GiB，等于白送一倍吞吐。
MAX_TOKENS = 4608
VAE_ENCODE = {"memory": "offload", "ahead": 8, "tile": True}
# 8 GB 上文本编码器只能放主机：DiT 已经把卡占满，`stream` 会把 9B 权重
# 逐层搬上 GPU，kernel 探测阶段（rms_norm / attention_varlen_causal …）
# 直接 cuMemAlloc 失败，run 在第一个 step 之前就死。放主机只慢这一次编码，
# 采样提示词编完就能复用；要更快的编码速度请换大显存档。
TEXT_ENCODE = {"memory": "cpu", "ahead": 8, "batch": 8, "max_tokens": 2048}
SAVE_MINUTES = 30
