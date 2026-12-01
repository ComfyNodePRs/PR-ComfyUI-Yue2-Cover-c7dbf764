# ComfyUI-Yue2-Cover

将 [Ornn8/yue2-cover](https://github.com/Ornn8/yue2-cover) 的 **零样本保持音色 AI 歌曲翻唱（Zero-Shot Voice-Prefix Cover）** 完整封装为原生 ComfyUI 插件，无缝结合 [ComfyUI 官方 YuE2 节点](https://docs.comfy.org/tutorials/audio/yue2/yue2) 使用。

无需训练歌手 LoRA、无需微调权重，仅需提供一段 **15–35 秒的目标歌手演唱音频 (`timbre`)**，即可在**保留原曲旋律与结构**（或演唱 AI 新创作乐谱）的同时，用**目标歌手的真实嗓音**配合**全新生成的编曲伴奏**完成整首歌曲演唱。

---

## 目录

1. [与传统换声翻唱及官方 YuE2 翻唱的区别](#1-与传统换声翻唱及官方-yue2-翻唱的区别)
2. [工作原理](#2-工作原理)
3. [安装说明](#3-安装说明)
4. [模型清单与目录结构（默认自动下载至 `checkpoints`）](#4-模型清单与目录结构默认自动下载至-checkpoints)
5. [节点参数全解：`YuE2 Voice Cover (保持音色翻唱)`](#5-节点参数全解yue2-voice-cover-保持音色翻唱)
6. [核心知识点与常见问题详解（必读）](#6-核心知识点与常见问题详解必读)
   - [6.1 `ckpt_name` 下拉选模型与接入 `model` / `clip` / `vae` 的优先级是什么？](#61-ckpt_name-下拉选模型与接入-model--clip--vae-的优先级是什么)
   - [6.2 `style` 是填原曲的风格，还是填改编后的风格？](#62-style-是填原曲的风格还是填改编后的风格)
   - [6.3 `lyrics` 和 `timbre_lyrics` 分别填什么？有什么区别？必须填吗？](#63-lyrics-和-timbre_lyrics-分别填什么有什么区别必须填吗)
   - [6.4 音色参考音频 `timbre` 怎么挑选？需要人声分离（干声）吗？](#64-音色参考音频-timbre-怎么挑选需要人声分离干声吗)
   - [6.5 上游官方节点的 `mode`（`full` vs `melody`）怎么选？](#65-上游官方节点的-modefull-vs-melody怎么选)
7. [典型工作流搭配指南](#7-典型工作流搭配指南)
8. [缓存机制与环境变量](#8-缓存机制与环境变量)
9. [致谢与许可协议](#9-致谢与许可协议)

---

## 1. 与传统换声翻唱及官方 YuE2 翻唱的区别

| 方案 | 人声音色来源 | 伴奏来源 | 是否需要分轨（UVR5/Demucs） | 能否改曲风编配 / 改歌词 |
| :--- | :--- | :--- | :--- | :--- |
| **RVC / So-VITS-SVC / SoulX-SVC** | 需训练目标歌手声学模型替换干声 | 沿用原曲分离出的旧伴奏 | 需要（易有分轨电音或和声残留） | 不能改伴奏风格，也不能改歌词 |
| **ComfyUI 官方 YuE2 Music Cover** | 仅靠 `style` 文本随机盲盒生成嗓音 | 按 `style` 全新生成伴奏 | 不需要 | 能改曲风与歌词，但**无法指定特定歌手音色** |
| **ComfyUI-Yue2-Cover（本插件）** | **零样本参考音频 (`timbre`) 锁定歌手音色** | **按 `style` 全新生成伴奏** | **不需要（无分轨残留）** | **既保留目标歌手音色，又能自由改曲风、改配器、改歌词** |

---

## 2. 工作原理

```text
[上游官方节点 SheetSage2AudioToABC 或 YuE2GenerateABC]
                        │
                        ▼  目标歌曲乐谱 abc (双声部旋律/和弦/BPM/段落)
                        │
[目标歌手参考音频 timbre] ──► SheetSage2 自动扒谱 & 最小二乘测速 (true_bpm) + 首音定位
                        ──► Whisper 自动识别参考音频歌词 (当 timbre_lyrics 留空时)
                        ──► 原速 / 半速 / 倍速匹配 + <=1.18x 无变调拉伸与首音采样级对齐
                        ──► MERT-v2-FullSong (L20) + Joint-v9 Head 编码为 25Hz 语义前缀 Token
                        │
                        ▼
        合成统一 BPM 乐谱: [参考片段小节 + 25Hz帧边界对齐休止] + [目标歌曲全部小节]
        合成段落对齐歌词: [Verse: 参考片段歌词] + [目标歌曲各段落歌词 (器乐段自动留空 + 中文拖腔连音线)]
                        │
                        ▼
        YuE2 AR 语义生成: 将歌手语义 Token 作为强制历史前缀 (Forced History) 注入 KV Cache，
                         模型顺着该歌手的嗓音与唱腔把后续目标乐谱与目标歌词完整唱完
                         （若发生早停，自动更换派生随机种子在显存内重试）
                        │
                        ▼
        YuE2 NAR 声学解码: 自动挂载 ComfyUI 原生格式 nar_lora_joint_v9_comfyui (32步 dpm_2 = 64 NFE)
                         + AudioOobleckVAE 解码 48kHz 立体声波形
                        │
                        ▼
        后处理精确裁剪:   在 25Hz 帧边界精确切掉开头的参考音频段 + 自动裁剪接缝静音 (trim_seam)
                        ──► 输出最终合成翻唱歌曲 (AUDIO)
```

---

## 3. 安装说明

### 前置要求
- **ComfyUI** `>= v0.36.0`（推荐最新版，已原生内置 YuE2 与 SheetSage2 支持）
- **Python** `>= 3.10`（推荐 3.12）与支持 CUDA 的 **PyTorch**（推荐显存 `>= 12 GB`，峰值显存约 `8.5 GB`；同时兼容 `--cpu` 模式）
- 系统环境变量中可调用 **`ffmpeg`**（用于高保真无变调 `atempo` 时间拉伸与采样级对齐；若未安装会自动回退至 `librosa`）

### 安装步骤

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/ahkimkoo/ComfyUI-Yue2-Cover.git ComfyUI-Yue2-Cover
pip install -r ComfyUI-Yue2-Cover/requirements.txt
```

重启 ComfyUI 后，在节点菜单 `audio/yue2` 分类下（或双击画布搜索 `YuE2 Voice Cover` / `音色翻唱`）即可找到 **`YuE2 Voice Cover (保持音色翻唱)`** 节点。

---

## 4. 模型清单、作用与手动下载命令（默认自动下载至 `checkpoints`）

本插件默认将所有所需模型保存在 **`ComfyUI/models/checkpoints`** 下。**首次运行节点时，若检测到本地缺失任一权重，插件会自动断点续传下载并校验 SHA-256**；如果网络受限或希望提前离线部署，可参考下表与命令手动下载。

### 4.1 所需模型与作用一览

| 模型文件 | 体积 | 存放路径（相对 `ComfyUI/models/`） | 核心作用 |
| :--- | :---: | :--- | :--- |
| **`yue2_3b_int8_convrot.safetensors`**（默认推荐） | `3.96 GB` | `checkpoints/yue2_3b_int8_convrot.safetensors` | **YuE2 3B 主模型（INT8-ConvRot 量化版，内含 AR + NAR + AudioOobleckVAE）**：核心歌声与伴奏合成引擎，显存占用低（~8.5 GB），兼顾速度与音质。 |
| **`yue2_3b_bf16.safetensors`**（可选高精度） | `7.10 GB` | `checkpoints/yue2_3b_bf16.safetensors` | **YuE2 3B 主模型（BF16 全精度版）**：与上方 INT8 版二选一；显存充裕（`>=16 GB`）时可在节点 `ckpt_name` 中切换使用。 |
| **`sheetsage2_bf16.safetensors`** | `1.39 GB` | `checkpoints/sheetsage2_bf16.safetensors`（同时建议软链至 `audio_encoders/`） | **SheetSage2 音频扒谱模型**：将**参考歌手音频**（以及官方 `SheetSage2 Audio to ABC` 节点中的**原曲**）转写为精确的双声部 ABC 乐谱、节拍 BPM、和弦与段落结构。 |
| **`mert_v2_fullsong.safetensors`** | `2.53 GB` | `checkpoints/yue2_cover/mert_v2_fullsong.safetensors` | **MERT-v2-FullSong 音乐声学表征骨干**：提取参考歌手音频的第 20 层（L20）25 Hz 深度声学特征，用于捕捉歌手音色、共振峰、咬字与唱腔。 |
| **`tokenizer_head_joint_v9.safetensors`** | `171 MB` | `checkpoints/yue2_cover/tokenizer_head_joint_v9.safetensors` | **Joint-v9 真实音频语义编码头**：将 MERT-v2 L20 特征映射为 YuE2 原生 32,768 词表语义 Token，作为强制历史前缀（Forced Prefix）注入 AR 模型。 |
| **`nar_lora_joint_v9_comfyui.safetensors`** | `108 MB` | `checkpoints/yue2_cover/nar_lora_joint_v9_comfyui.safetensors` | **Joint-v9 配套 NAR 解码器 LoRA（ComfyUI 原生格式）**：与 `tokenizer_head_joint_v9` 成对训练，大幅提升真实歌手音色在流匹配 NAR 声学解码阶段的保真度与清晰度。 |
| **`whisper-large-v3-turbo/`**（标准 HuggingFace Safetensors 目录） | `1.62 GB` | `whisper/whisper-large-v3-turbo/` | **Whisper 语音识别模型（HuggingFace `transformers` 标准格式，与 ComfyUI 其他 Whisper 节点完全共用）**：用于自动识别参考歌手 `timbre` 歌词、定位完整乐句结尾，以及 `source_audio` 免填歌词自动听歌识词。若 `models/whisper/` 下已有其他版本目录（如 `whisper-large-v3`、`whisper-medium`），会自动按优先级复用，无需重复下载。 |

### 4.2 目录结构

```text
📂 ComfyUI/
└── 📂 models/
    ├── 📂 checkpoints/
    │   ├── yue2_3b_int8_convrot.safetensors             # [3.96 GB] YuE2 3B 主模型 (默认)
    │   ├── sheetsage2_bf16.safetensors                  # [1.39 GB] SheetSage2 扒谱模型
    │   └── 📂 yue2_cover/                               # 本插件配套子权重与缓存目录（不干扰官方下拉列表）
    │       ├── mert_v2_fullsong.safetensors             # [2.53 GB] MERT-v2-FullSong
    │       ├── tokenizer_head_joint_v9.safetensors      # [171 MB]  Joint-v9 语义编码头
    │       ├── nar_lora_joint_v9_comfyui.safetensors    # [108 MB]  Joint-v9 NAR LoRA
    │       └── 📂 cache/                                # 歌手参考音频扒谱、歌词与语义前缀持久化缓存
    ├── 📂 whisper/
    │   └── 📂 whisper-large-v3-turbo/                   # [1.62 GB] 标准 HF Whisper 目录（与其他 ComfyUI 节点共享）
    └── 📂 audio_encoders/
        └── sheetsage2_bf16.safetensors                  # 软链接指向 checkpoints/sheetsage2_bf16.safetensors
```

### 4.3 手动下载命令（支持断点续传）

> 国内网络环境可将命令中的 `https://huggingface.co` 替换为镜像站 `https://hf-mirror.com`（或先执行 `export HF_ENDPOINT=https://hf-mirror.com`）。

```bash
# 设置你的 ComfyUI 根目录
export COMFY_DIR=/path/to/ComfyUI
export CKPT_DIR="$COMFY_DIR/models/checkpoints"
export COVER_DIR="$CKPT_DIR/yue2_cover"
mkdir -p "$CKPT_DIR" "$COVER_DIR" "$COMFY_DIR/models/audio_encoders"

# 1. YuE2 3B 主模型 (INT8-ConvRot 推荐版，3.96 GB)
curl -L -C - -o "$CKPT_DIR/yue2_3b_int8_convrot.safetensors" \
  "https://huggingface.co/Comfy-Org/YuE2/resolve/main/checkpoints/yue2_3b_int8_convrot.safetensors"

# （可选）如需 BF16 全精度版 (7.10 GB)，取消下一行注释：
# curl -L -C - -o "$CKPT_DIR/yue2_3b_bf16.safetensors" \
#   "https://huggingface.co/Comfy-Org/YuE2/resolve/main/checkpoints/yue2_3b_bf16.safetensors"

# 2. SheetSage2 BF16 音频扒谱模型 (1.39 GB) + 软链至 audio_encoders 供官方节点共用
curl -L -C - -o "$CKPT_DIR/sheetsage2_bf16.safetensors" \
  "https://huggingface.co/Comfy-Org/YuE2/resolve/main/audio_encoders/sheetsage2_bf16.safetensors"
ln -sf "$CKPT_DIR/sheetsage2_bf16.safetensors" "$COMFY_DIR/models/audio_encoders/sheetsage2_bf16.safetensors"

# 3. MERT-v2-FullSong 音频特征编码骨干 (2.53 GB)
curl -L -C - -o "$COVER_DIR/mert_v2_fullsong.safetensors" \
  "https://huggingface.co/m-a-p/MERT-v2-FullSong/resolve/d8ba1c745e733b3908ce6ad16ebeb17ac7600a42/model.safetensors"

# 4. Joint-v9 真实音频语义编码头 (171 MB)
curl -L -C - -o "$COVER_DIR/tokenizer_head_joint_v9.safetensors" \
  "https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4/resolve/e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5/tokenizer_head_joint_v9.safetensors"

# 5. Joint-v9 配套 NAR 解码器 LoRA (108 MB, ComfyUI 原生格式)
curl -L -C - -o "$COVER_DIR/nar_lora_joint_v9_comfyui.safetensors" \
  "https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4/resolve/e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5/nar_lora_joint_v9_comfyui.safetensors"

# 6. Whisper large-v3-turbo 标准 HuggingFace 目录 (1.62 GB，存放于 ComfyUI/models/whisper/ 与其他节点共享)
mkdir -p "$COMFY_DIR/models/whisper/whisper-large-v3-turbo"
huggingface-cli download openai/whisper-large-v3-turbo \
  --local-dir "$COMFY_DIR/models/whisper/whisper-large-v3-turbo" \
  --include "*.json" "*.txt" "*.safetensors"
```

> **提示**：如果你此前已按 ComfyUI 官方教程将 `sheetsage2_bf16.safetensors` 放在 `models/audio_encoders/` 下，插件也会自动识别并直接复用，不会重复下载。

---

## 5. 节点参数全解：`YuE2 Voice Cover (保持音色翻唱)`

### 5.1 三种音色工作模式（根据 `timbre` 接入数量自动切换）

| 接入的 `timbre*` 数量 | 自动触发的模式 | 行为说明 |
| :---: | :--- | :--- |
| **0 段**（全部不连线） | **纯 `style` 自由唱腔模式** | 不使用参考人声克隆、不挂载 v9 NAR LoRA；完全根据 `abc` 乐谱、`lyrics` 歌词与 `style` 风格描述直接生成完整歌曲。 |
| **1 段**（仅连 `timbre`） | **单参考音色翻唱模式** | 提取该音频的 MERT-v2 L20 + Joint-v9 语义前缀，零样本保持该歌手音色完成翻唱。 |
| **2–4 段**（连 `timbre` + `timbre_2..4`） | **多片段智能择优翻唱模式** | 自动分析每段参考音频的真实 BPM 与 HPSS 鼓点占比（`drums`），结合目标歌曲 BPM（及可选 `source_audio` 的鼓点密度）智能挑出拉伸最小、伴奏密度最贴合的一段作为参考前缀（移植自 `Ornn8/yue2-cover/features.py`）。 |

### 5.2 必选输入（Required）

| 参数名 | 类型 | 默认值 | 取值说明与作用 |
| :--- | :--- | :--- | :--- |
| **`abc`** | `STRING` | `""` | **目标歌曲的 ABC 乐谱（与 `source_audio` 二选一）**。可直接连接官方 `SheetSage2 Audio to ABC` / `YuE2 Generate ABC` 输出，也可手动粘贴；**若留空且连接了 `source_audio`**，节点会自动调用 SheetSage2 对 `source_audio` 扒谱生成 ABC。 |
| **`style`** | `STRING` | `Mandarin female vocal, emotional C-pop ballad, ...` | **目标编曲、曲风与人声风格标签**（英文逗号分隔效果最佳）。决定最终伴奏乐器、情绪与制作质感；在 **0 段参考音色模式** 下同时决定歌手音色；在 **有参考音色模式** 下节点会自动将 `female vocals`/`male vocals` 等人声标签前置，避免摇滚曲风词干扰目标性别。 |
| **`lyrics`** | `STRING` | `""` | **最终要唱出来的目标歌曲歌词**。支持三种格式：① `[Verse]`/`[Chorus]` 分段标签；② LRC `[mm:ss.xx]` 时间轴歌词；③ 普通逐行纯文本。**若连接了 `source_audio` 且此处留空**，插件会自动对原曲执行 Whisper 词级听写（含漏唱段二次重听）并联动 `lyrics_lookup` 获取标准时间轴 LRC！ |

### 5.3 可选控件参数（Optional Widgets）

| 参数名 | 类型 | 默认值 | 取值范围 / 选项 | 详细作用与推荐设置 |
| :--- | :--- | :---: | :--- | :--- |
| **`ckpt_name`** | `COMBO` | `yue2_3b_int8_convrot.safetensors` | `checkpoints/` 下的 YuE2 权重（`int8_convrot` / `bf16`） | 当未通过 `model`/`clip`/`vae` 端口连线时自动加载的 YuE2 主模型。`int8_convrot` 显存占用低（推荐 12–16 GB 显卡）；`bf16` 为全精度版（推荐 `>=16 GB` 显卡）。 |
| **`seed`** | `INT` | `42` | `0` ~ `2^64 - 1` | 随机种子。控制 AR 语义采样与 NAR 声学解码；更换种子可获得不同的演绎细节与伴奏编配。 |
| **`steps`** | `INT` | `32` | `4` ~ `128`（推荐 `24`–`48`） | NAR 流匹配去噪步数。内部使用二阶 `dpm_2` + `sgm_uniform`，`32` 步等效 `64` 次 ODE 评估（与原版精度一致）；调小可提速，调大可略微提升高频质感。 |
| **`max_retries`** | `INT` | `3` | `1` ~ `6`（推荐 `3`） | 早停自动重试次数。YuE2 有小概率在参考前缀结束后提前输出结束符，节点会在声学解码前即刻拦截并自动换派生种子重试。 |
| **`timbre_lyrics`** | `STRING` | `""`（留空） | 任意纯文本歌词 | 仅在**单段 `timbre`** 模式下生效：手动指定参考音频 `timbre` 里唱的歌词以覆盖 Whisper 自动识别。留空即可（自动由 Whisper `large-v3-turbo` 识别 + 缓存；传入 2 段以上参考音频时每段均自动独立识别）。 |
| **`trim_seam`** | `BOOLEAN` | `True` | `True` / `False` | 切除前导参考音频后，自动检测并切除开头 15 秒内可能残留的静音间隙（`<-60 dB` 且持续 `>=0.4s`）并做 30ms 平滑淡入。建议保持 `True`。 |
| **`auto_key_match`** | `BOOLEAN` | `True` | `True` / `False` | **跨性别/跨音域自动全谱移调**。当目标曲人声中位音高与参考歌手音域相差 `>=5` 半音时（如女声翻唱男声摇滚），自动同步移调人声、伴奏、和弦与调号，彻底防止低音切男声/高音切女声；同音域翻唱自动保持 `0` 移调。如需强制保留原调可关闭。 |
| **`lyrics_lookup`** | `BOOLEAN` | `True` | `True` / `False` | **在线歌词查询与纠错开关**（移植自 `Ornn8/yue2-cover/lyrics_step.py`）。开启后通过网易云公开接口自动检索标准带时间轴 LRC：① 纠正参考音色 `timbre` 的 Whisper 错别字；② 将未带时间轴的目标歌词自动升级为带时间轴 LRC 以实现精确分段对齐与中文句尾连音。离线环境、原创词或改词翻唱自动无损回退；需要纯离线运行时可设为 `False`。 |

### 5.4 可选音频与模型共享端口（Optional Inputs）

| 参数名 | 类型 | 默认状态 | 详细作用与推荐用法 |
| :--- | :--- | :---: | :--- |
| **`timbre`** | `AUDIO` | *(未连接)* | **第 1 段目标歌手音色参考音频**（推荐 15–35s 清晰人声演唱片段）。所有 `timbre*` 均不连接时自动进入**纯 `style` 模式**。 |
| **`timbre_2` ~ `timbre_4`** | `AUDIO` | *(未连接)* | **第 2–4 段同歌手参考音色音频**（例如该歌手的慢歌、摇滚、清唱等不同风格片段）。接入 2 段及以上时，自动按 BPM 拉伸率与鼓点占比（`drums`）智能选出最匹配目标曲的一段。 |
| **`source_audio`** | `AUDIO` | *(未连接)* | **原曲音频（可选）**。接入后解锁两项能力：① 当 `lyrics` 留空时，自动运行原曲 Whisper 词级转录 + 漏唱段二次重听（`asr_step`）并联动 `lyrics_lookup` 生成完整带时间轴歌词，实现**免填歌词全自动翻唱**；② 当接入 2+ 段 `timbre` 时，自动计算原曲鼓点占比以精准匹配最合适的参考片段。 |
| **`model` / `clip` / `vae`** | `MODEL` / `CLIP` / `VAE` | *(未连接)* | 可选：接入官方 `Load Checkpoint (YuE2)` 的对应输出以共享显存权重，优先级高于 `ckpt_name`。 |
| **`audio_encoder`** | `AUDIO_ENCODER` | *(未连接)* | 可选：接入官方 `Load Audio Encoder (sheetsage2)` 输出以复用同一个 SheetSage2 显存实例。 |

### 5.5 输出（Output）

| 输出名 | 类型 | 说明 |
| :--- | :--- | :--- |
| **`audio`** | `AUDIO` | 合成后的完整歌曲（`48000 Hz` 双声道立体声），可直接连接 `SaveAudio`、`PreviewAudio` 或 `SaveAudioAdvanced`。 |

---

## 6. 核心知识点与常见问题详解（必读）

### 6.1 `ckpt_name` 下拉选模型与接入 `model` / `clip` / `vae` 的优先级是什么？

**外部连线输入（`model`、`clip`、`vae`）的优先级高于节点面板上的 `ckpt_name` 下拉框**：

1. **三者全部连线时（推荐在“文生歌”工作流中使用）**：
   - 当画布上已经有官方 `CheckpointLoaderSimple`（例如为了给上游 `YuE2 Generate ABC` 提供 `CLIP`）时，把它的 `MODEL`、`CLIP`、`VAE` 一并连给本节点，本节点会**直接复用已加载的模型实例，完全忽略 `ckpt_name`**，避免同一份 YuE2 模型在显存/内存中加载两次。
2. **三者全不连线时（推荐在“原曲扒谱翻唱”工作流中使用）**：
   - 画布上无需额外放置 `CheckpointLoaderSimple`，节点会自动读取 `ckpt_name` 指定的模型（本地不存在时自动下载到 `ComfyUI/models/checkpoints`）并在内部完成缓存管理，连线更简洁。
3. **只连其中一部分时（混合使用）**：
   - **已连线的端口优先使用连线输入，未连线的端口自动用 `ckpt_name` 补齐**。例如你可以不连 `model` 和 `clip`（使用 `ckpt_name`），但单独在 `vae` 端口接入自定义的融合版 YuE2 VAE（如 `YuE2-Vae-merge-0.666`）。
   - 同理，`audio_encoder` 端口若接入了画布上的 `sheetsage2_bf16.safetensors` 加载器，也会优先复用连线实例，不重复加载。

---

### 6.2 `style` 是填原曲的风格，还是填改编后的风格？

**填“改编后（你希望最终生成）的目标编曲与曲风描述”！**

理解 YuE2 音色翻唱中三个输入的分工非常关键：
- **`abc`（乐谱）** 锁定了歌曲的 **人声主旋律、节拍速度（BPM）、调性与段落结构**；
- **`timbre`（音色音频）** 锁定了演唱者的 **嗓音特质、咬字习惯与真声质感**；
- **`style`（风格文本）** 决定的是模型为这次演唱 **全新生成的伴奏配器、曲风流派与录音氛围**。

因此：
- **想做风格改编翻唱**（例如原曲是摇滚，想改成木吉他民谣版）：直接在 `style` 中填写改编后的目标风格，例如：
  ```text
  Mandarin female vocal, intimate acoustic folk ballad, fingerstyle acoustic guitar, warm cello, soft piano, natural studio recording
  ```
- **想保持接近原曲的伴奏听感**：在 `style` 中描述与原曲一致的曲风、情绪和主要乐器即可，例如：
  ```text
  Mandarin female vocal, emotional C-pop ballad, 76 BPM, grand piano, lush strings, electric bass, live drums, warm studio production
  ```
- **写法建议**：
  - YuE2 对 **英文逗号分隔的音乐标签** 理解最准确（包含语种如 `Mandarin` / `English` / `Japanese`、流派、配器、氛围）。
  - 不要把音乐指示写进 `lyrics` 里，所有乐器与曲风描述都应放在 `style` 中。
  - 若将 `style` 留空，插件会根据识别到的歌词语种与 `abc` 乐谱速度自动生成一套通用流行抒情标签兜底。

---

### 6.3 `lyrics` 和 `timbre_lyrics` 分别填什么？有什么区别？必须填吗？

这两者对应的音频对象完全不同，切勿混淆：

| 参数 | 对应哪段旋律 | 填什么内容 | 是否必填 |
| :--- | :--- | :--- | :--- |
| **`lyrics`** | **目标歌曲 (`abc`)** | **你希望最终翻唱歌曲唱出来的完整歌词** | **人声歌曲必填**（原词翻唱填原曲词；改词翻唱填新词） |
| **`timbre_lyrics`** | **音色参考音频 (`timbre`)** | **那段 15–35 秒音色参考音频里歌手原本唱的那几句词** | **不必填（默认留空即可）** |

#### 深入理解两者的关系与原理
零样本保持音色的底层机制，是在推理时将 **`[音色参考片段 + 目标歌曲]`** 拼接成一个连续序列：先把音色参考音频的真实语义 Token 作为开头“强制历史”喂给模型，让模型误以为“开头第一段是我用这个嗓音唱的”，从而顺着同一个嗓音把后面的目标歌曲唱完，最后插件再在精确帧边界把前面的参考片段切掉。

- **为什么需要知道参考片段唱了什么词？**
  把参考片段的歌词放在内部拼接歌词的第一块，能让 YuE2 的歌词游标（Lyric Cursor）准确知道：“前导音频结束的那一刻，参考词刚好唱完；从下一拍目标歌曲的第一小节起，应该准时开口唱 `lyrics` 的第一句”，避免串词或漏句。
- **为什么 `timbre_lyrics` 默认留空就行？**
  当 `timbre_lyrics` 留空时，插件会自动调用内置的 **Whisper** 模型转写 `timbre` 音频里的歌词，过滤掉“作词/作曲/字幕”等幻觉词，并以音频 SHA-256 为键保存在本地缓存中（同一个歌手音频只在第一次花 1 秒识别一次）。**只有当你发现某段参考音频伴奏极度嘈杂导致 Whisper 听错严重、影响目标歌曲开头第一句入拍时，才需要手动把参考切片里的那几句词填进 `timbre_lyrics` 覆盖自动识别结果。**

#### `lyrics`（目标歌词）支持的三种填写格式
1. **官方 YuE2 分段标签格式（推荐）**：
   ```text
   [Verse]
   后来我总算学会了如何去爱
   可惜你早已远去消失在人海

   [Chorus]
   后来终于在眼泪中明白
   有些人一旦错过就不再
   ```
   > 插件会自动解析目标 `abc` 中的 `% intro`、`% interlude`、`% outro` 等纯器乐段落并自动留空对应块，无需手动数前奏间奏有几个空块。
2. **LRC 时间轴格式（适合原曲翻唱精准对时）**：
   ```text
   [00:14.20]后来我总算学会了如何去爱
   [00:20.85]可惜你早已远去消失在人海
   [00:27.50]后来终于在眼泪中明白
   [00:34.10]有些人一旦错过就不再
   ```
   > 传入 `>= 4` 行带时间戳的 LRC 歌词时，插件会自动将每句词对齐到 `abc` 旋律音符时间轴，并对中文句尾被拆分的同音高拖腔音符自动补齐连音线 `-`（防止模型把拖拍多唱一遍尾字）。
3. **普通逐行纯文本**：
   每行一句歌词，不带标签。插件会按各演唱段落的音符密度自动比例分配段落。

---

### 6.4 音色参考音频 `timbre` 怎么挑选？需要人声分离（干声）吗？

- **不要做人声分离（不要喂干声）！**
  直接截取目标歌手**带正常伴奏的正式发行歌曲片段**效果最好。因为 `MERT-v2` 与 `Joint-v9` 真实音频编码器就是在完整混音歌曲上联合训练的，传入 UVR5/Demucs 分离后的干声反而会让模型误以为参考音色没有伴奏空间感，导致生成质量下降。
- **最佳时长与起点**：
  建议截取 **20–35 秒** 吐字清晰、人声突出的段落（例如一段主歌或副歌），尽量从开口唱歌前 0.5–1 秒切入，不要包含十几秒的纯前奏。（如果直接传入一整首几分钟的歌，插件会自动帮你截取人声能量最强的约 28 秒窗口）。
- **速度（BPM）匹配建议**：
  插件会自动尝试原速、半速（`half-time`）和倍速（`double-time`）匹配，并将音频无变调拉伸限制在 **`1.18x`** 以内以保护歌手音色不变形。如果目标歌曲与参考音频速度差距实在过大，挑选一首速度与目标歌曲更接近的同歌手片段作为 `timbre`，音色还原度和稳定性会更高。

---

### 6.5 上游官方节点的 `mode`（`full` vs `melody`）怎么选？

无论是上游的官方 **`SheetSage2 Audio to ABC`** 还是 **`YuE2 Generate ABC`**，都有 `mode` 选项，本插件对两种模式**全部自动兼容**：

- **`full`（旋律 + 和弦）**：保留原曲的和弦进行（Harmony）。适合希望翻唱版保留原曲和声走向、但更换乐器音色与歌手音色的场景。
- **`melody`（仅旋律，不含和弦）**：只保留主旋律与副旋律，把和弦交给 YuE2 根据新的 `style` 自由重配。适合大幅度跨流派改编（例如流行改爵士）。

本节点会自动检测输入的 `abc` 是否包含和弦符号，自动同步切换参考乐谱的和弦剥离与 YuE2 的 `cot`（`full` / `melody`）推理指令。

---

## 7. 典型工作流搭配指南

插件已在 `example_workflows/` 目录及 ComfyUI 网页端左侧 **Workflows（用户保存工作流）** 中内置两条完整工作流：

### 工作流一：原曲扒谱 + 保持音色翻唱（`YuE2_音色翻唱_原曲扒谱(SheetSage2).json`）
适用于：拿一首现成歌曲，保留其旋律，换成目标歌手音色并重新编曲翻唱。
```text
[Load Audio Encoder (sheetsage2_bf16)] ──┬──► [SheetSage2 Audio to ABC] ──(abc)──┐
[LoadAudio (待翻唱原曲)] ─────────────────┘                                       ▼
[LoadAudio (目标歌手音色参考)] ──────────(timbre)──────────────────────► [YuE2 Voice Cover] ──► [SaveAudio]
```

### 工作流二：AI 文生谱 + 指定音色演唱（`YuE2_音色翻唱_文生歌(Text2Music).json`）
适用于：输入风格与原创歌词，先由官方节点创作曲谱，再用指定歌手的音色把这首新歌演唱出来。
```text
[CheckpointLoaderSimple (YuE2)] ──(CLIP)──► [YuE2 Generate ABC] ──(abc)──┐
       │                                                                 ▼
       └──(MODEL, CLIP, VAE 共享显存)──────────────────────────► [YuE2 Voice Cover] ──► [SaveAudio]
[LoadAudio (目标歌手音色参考)] ──────────(timbre)─────────────────────────▲
```

---

## 8. 缓存机制与环境变量

### 自动持久化缓存
- 每次传入一段 `timbre` 音频时，插件会计算其标准化 48 kHz 波形的 SHA-256 哈希，将 SheetSage2 扒谱结果、Whisper 识别歌词以及编码好的 `semantic_prefix_*.npy` 缓存在 `ComfyUI/models/checkpoints/yue2_cover/cache/<hash>/` 下。
- **二次使用同一段歌手音色翻唱其他歌曲或调整 `style` / `lyrics` / `seed` 时，前处理耗时接近 0 秒**。

### 可选环境变量
| 环境变量 | 说明 |
| :--- | :--- |
| `HF_ENDPOINT` | Hugging Face 镜像地址（如 `https://hf-mirror.com`），加速首次模型自动下载。 |
| `YUE2_COVER_CHECKPOINTS_DIR` | 自定义模型下载与读取根目录（未设置时默认使用 ComfyUI 的 `models/checkpoints`）。 |
| `YUE2_COVER_WHISPER` | 强制指定自动识别 `timbre_lyrics` 所用的 Whisper 模型名（如 `base`、`small`、`turbo`）。 |

---

## 9. 致谢与许可协议

### 致谢
- 核心零样本保持音色翻唱流程与对齐算法源自 [Ornn8/yue2-cover](https://github.com/Ornn8/yue2-cover)。
- 基础音乐生成与扒谱模型来自 M-A-P（Multimodal Art Projection）开源的 [YuE2](https://huggingface.co/m-a-p/YuE2-3B)、[SheetSage2](https://huggingface.co/m-a-p/SheetSage2) 与 [MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong)，以及 Comfy-Org 打包的原生节点与权重 [Comfy-Org/YuE2](https://huggingface.co/Comfy-Org/YuE2)。
- 真实音频语义 Tokenizer Head 与 NAR 解码器 LoRA 来自 [Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4](https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4)。

### 许可协议
- **本仓库代码**：遵循 **Apache License 2.0** 开源协议。
- **模型权重**：插件下载与调用的模型权重（YuE2-3B、YuE2-Vae、SheetSage2、MERT-v2-FullSong 及 realaudio-tokenizer-v4）**并非 Apache 协议**，均遵循各自发布方的 **CC BY-NC 4.0（非商业使用）** 许可（其中 M-A-P 对个人创作者有额外补充授权说明，企业或商业产品使用需向模型版权方另行获取商业授权）。
- **版权合规提示**：请仅使用你拥有合法授权的人声音色与词曲素材进行生成，翻唱作品本身不代表获得原词曲的商业授权。
