from pathlib import Path

import folder_paths
import comfy.sd

from .worker import GGUF_NAME, default_gguf, get_worker


def gguf_choices():
    try:
        names = folder_paths.get_filename_list("unet_gguf")
    except KeyError:
        names = [n for n in folder_paths.get_filename_list("diffusion_models") if n.lower().endswith(".gguf")]
    default = GGUF_NAME
    if default in names:
        names = [default] + [n for n in names if n != default]
    elif not names:
        names = [default]
    return names


def resolve_gguf(gguf):
    if not gguf:
        return str(default_gguf())
    path = Path(gguf)
    if path.is_file():
        return str(path)
    for folder in ("unet_gguf", "unet", "diffusion_models"):
        found = folder_paths.get_full_path(folder, gguf)
        if found:
            return found
    raise FileNotFoundError(gguf)


class CppClip:
    def __init__(self, clip, worker):
        object.__setattr__(self, "_clip", clip)
        object.__setattr__(self, "_worker", worker)
        object.__setattr__(self, "_ace_cpp_q4", True)

    def __getattr__(self, name):
        return getattr(self._clip, name)

    def __setattr__(self, name, value):
        if name in ("_clip", "_worker", "_ace_cpp_q4"):
            object.__setattr__(self, name, value)
            return
        setattr(self._clip, name, value)

    def _bind(self):
        model = self._clip.cond_stage_model
        orig = model._run_stage
        worker = self._worker

        def _run_stage(tokens, prefix, stage, limit, seed, sampling=None):
            return worker.run_stage(tokens, prefix, stage, limit, seed, sampling)

        return model, orig, _run_stage

    def encode_from_tokens(self, *args, **kwargs):
        model, orig, patched = self._bind()
        model._run_stage = patched
        try:
            return self._clip.encode_from_tokens(*args, **kwargs)
        finally:
            model._run_stage = orig

    def encode_from_tokens_scheduled(self, *args, **kwargs):
        model, orig, patched = self._bind()
        model._run_stage = patched
        try:
            return self._clip.encode_from_tokens_scheduled(*args, **kwargs)
        finally:
            model._run_stage = orig

    def generate(self, *args, **kwargs):
        model, orig, patched = self._bind()
        model._run_stage = patched
        try:
            return self._clip.generate(*args, **kwargs)
        finally:
            model._run_stage = orig

    def clone(self, *args, **kwargs):
        return CppClip(self._clip.clone(*args, **kwargs), self._worker)


class AceFlashClipCppQ4:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
            },
            "optional": {
                "gguf": (gguf_choices(),),
            },
        }

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "patch"
    CATEGORY = "audio/ace"
    TITLE = "ACE Music Flash CLIP (cpp Q4)"

    def patch(self, clip, gguf=""):
        if getattr(clip, "_ace_cpp_q4", False):
            return (clip,)
        worker = get_worker("", resolve_gguf(gguf))
        return (CppClip(clip, worker),)


class AceFlashLoaderCppQ4:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ckpt_name": (folder_paths.get_filename_list("checkpoints"),),
                "gguf": (gguf_choices(),),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    FUNCTION = "load"
    CATEGORY = "audio/ace"
    TITLE = "Load ACE Music Flash (INT8 + cpp Q4)"
    SEARCH_ALIASES = ["ace flash", "ace music", "load checkpoint ace"]

    def load(self, ckpt_name, gguf=""):
        ckpt_path = folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)
        model, clip, vae = comfy.sd.load_checkpoint_guess_config(
            ckpt_path, output_vae=True, output_clip=True,
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
        )[:3]
        worker = get_worker("", resolve_gguf(gguf))
        return (model, CppClip(clip, worker), vae)


NODE_CLASS_MAPPINGS = {
    "AceFlashClipCppQ4": AceFlashClipCppQ4,
    "AceFlashLoaderCppQ4": AceFlashLoaderCppQ4,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AceFlashClipCppQ4": "ACE Music Flash CLIP (cpp Q4)",
    "AceFlashLoaderCppQ4": "Load ACE Music Flash (INT8 + cpp Q4)",
}
