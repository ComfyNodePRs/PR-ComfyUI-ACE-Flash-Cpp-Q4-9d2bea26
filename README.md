# ComfyUI-ACE-Flash-Cpp-Q4

ComfyUI wrapper that runs ACE Music Flash LM sampling (plan / ABC / music) on Q4 GGUF via `acemusic-lm`. Official INT8 CLIP encode and DiT/VAE stay in ComfyUI.

The node does **not** ship model weights or `acemusic-lm`. On first run it downloads the matching binary from [GitHub Releases](https://github.com/theSharque/ComfyUI-ACE-Flash-Cpp-Q4/releases) into `bin/<target>/`.

## Install the node

Needs a current ComfyUI with native ACE Music Flash (`TextEncodeAceMusicFlash`, `EmptyAceMusicFlashLatentAudio`, sampler `ab3`). No other custom nodes. ComfyUI-GGUF is optional; GGUF can live in `models/diffusion_models/`.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/theSharque/ComfyUI-ACE-Flash-Cpp-Q4.git
```

Restart ComfyUI. Nodes: **Load ACE Music Flash (INT8 + cpp Q4)**, **ACE Music Flash CLIP (cpp Q4)** (`audio/ace`).

No extra Python packages.

First run needs internet for `acemusic-lm-<target>.zip`. NVIDIA Windows: Vulkan comes with the Game Ready driver; the LM uses Vulkan (or CPU), not CUDA.

## Models you download yourself

Two files. Different folders. Different licenses ([ACE Music v1 Flash Community License](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE)).

### 1. INT8 Comfy checkpoint (CLIP + DiT + VAE)

Same file as the official ComfyUI Flash template.

- File: `ace_music_v1_flash_int8_convrot.safetensors` (~6.92 GB)
- From: [Comfy-Org/ACE-Music-V1-Flash](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash)
- Direct: [checkpoints/ace_music_v1_flash_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/resolve/main/checkpoints/ace_music_v1_flash_int8_convrot.safetensors)
- Put it in:

```
ComfyUI/models/checkpoints/ace_music_v1_flash_int8_convrot.safetensors
```

Docs: [ACE Music V1 Flash in ComfyUI](https://docs.comfy.org/tutorials/audio/ace-music/ace-music-v1-flash).

### 2. Q4 LM GGUF (`acemusic-lm`)

The node looks for **`lm-Q4_K_M.gguf`** (filename matters).

Put it in either:

```
ComfyUI/models/unet_gguf/lm-Q4_K_M.gguf
```

or, if that folder type is missing:

```
ComfyUI/models/diffusion_models/lm-Q4_K_M.gguf
```

ACE does not publish this GGUF. Convert the official `lm/` tree with ACE’s C++ converter, then quantize:

- Weights: [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) (`lm/` folder)
- Steps: [Prepare GGUF weights](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/acemusic/backend/README.md) → `lm.gguf` → `llama-quantize … Q4_K_M` → `lm-Q4_K_M.gguf`

If you already converted it with ACE Music desktop / `acemusic`, copy that `lm-Q4_K_M.gguf` into one of the folders above.

Do not drop in a random community Flash GGUF unless it was built with the same ACE `convert_lm.py` + `llama-quantize` path. Other packs (phone / WebGPU / runo.cpp) can have a different layout and will not load.

Optional: if `loop/config.json` sits next to the GGUF (or at `../lm/loop/config.json`), the worker passes `--expect-ortho-eps`. Missing file is fine.

## Example workflow

File: [`workflows/ace-flash-example.json`](workflows/ace-flash-example.json).

In ComfyUI: **Workflow → Open** (or drag the JSON onto the canvas). Put the two model files in place first, then Queue.

The graph is the working layout. Only the caption is a generic demo (lo-fi jazz cafe, instrumental). Lyrics are `[Instrumental]`.

| Node | Role |
| --- | --- |
| **Load ACE Music Flash (INT8 + cpp Q4)** | INT8 ckpt + `lm-Q4_K_M.gguf` |
| Caption / Lyrics | User text |
| Seed | Shared by LM encode and KSampler |
| **ACE Music Flash Generate Music** | Plan + music tokens via `acemusic-lm`; `plan_mode=generate`, ABC off |
| Empty ACE Music Flash Latent Audio | Length from `seconds` |
| KSampler | `ab3` / `simple`, 15 steps, cfg 1 |
| VAE Decode (Audio) | Waveform |
| Save Audio | `output/audio/ace_music_flash_*.mp3` |

Besides this pack, every node in that graph is **comfy-core**. Do not install extra Manager packs for it.

Without the example JSON: **Load ACE Music Flash (INT8 + cpp Q4)**, or **CheckpointLoaderSimple** → **ACE Music Flash CLIP (cpp Q4)** on CLIP, then the same stock Flash nodes.

## Binaries

Built by Actions on tag `v*` and attached to the GitHub release. Cached under `bin/` (gitignored). Manual drop-in is the same path.

`bin/<target>/acemusic-lm` (`.exe` on Windows):

| Target | When used |
| --- | --- |
| `linux-x64-vulkan` | Linux x86-64 with Vulkan loader |
| `linux-x64-cpu` | Linux x86-64 without Vulkan |
| `linux-arm64-cpu` | Linux ARM64 |
| `windows-x64-vulkan` | Windows x64 with Vulkan |
| `windows-x64-cpu` | Windows x64 without Vulkan |
| `macos-arm64-metal` | Apple silicon |

## License

Python node: [MIT](LICENSE). `acemusic-lm` and third-party notices: [NOTICE](NOTICE). Flash weights: ACE Community License (not in this repo).

## Publish (Comfy Registry)

1. Repo secret: `REGISTRY_ACCESS_TOKEN`
2. Tag `v0.1.0` and push. Workflows build binaries, attach them to the GitHub release, then `comfy node publish`.
