"""Encode native H3 AV conditioning: text, frames, timed clips/audio and references."""

import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "runtime"))
from geometry import as_metadata, from_seconds
from model_assets import selected_weights
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "runtime" / "src"))
from conditioning import encode_condition
from media import image as read_image, video as read_video, audio as read_audio

MANIFEST = Path(__file__).resolve().parents[2] / "runtime" / "models" / "manifest.json"

# 官方条件编码器直接输出 5120 维隐状态，与 H3 主干 condition_proj 的输入维度一致。
# 社区 4B 通道只有 2560 维，需要 ClipProj 把它第 24 层的输出映射到同一维度。
TEXT_ENCODERS = {
    "4b": {
        "file": "qwen3vl_4b_int8_convrot.safetensors",
        "clip_type": "krea2",
        "projection": True,
        "prefix24": True,
        "reserve_vram": 4.5,
        "dynamic_vram": False,
    },
    "32b": {
        "file": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "clip_type": "minimax",
        "projection": False,
        "prefix24": False,
        # 32B 权重 15.7GB 比 16GB 显卡的整张显存还大。关掉动态显存，走 ComfyUI 的
        # 分块加载：放不下的层留在内存里，按层搬到显存上算；4.5GB 留作反量化临时空间。
        "reserve_vram": 4.5,
        "dynamic_vram": False,
    },
}


def load_projection(plugin_root):
    spec = importlib.util.spec_from_file_location(
        "h3_workbench_clipproj", plugin_root / "__init__.py",
        submodule_search_locations=[str(plugin_root)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.NODE_CLASS_MAPPINGS["ClipProjApply"]()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comfy", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--reserve-vram", type=float, default=None)
    parser.add_argument("--workbench", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--text-encoder", choices=sorted(TEXT_ENCODERS),
                        default=os.getenv("H3_TEXT_ENCODER", "4b"),
                        help="H3 条件编码器 (H3_TEXT_ENCODER)")
    parser.add_argument("--projection", choices=("v3-mlp", "v3.1"),
                        default=os.getenv("H3_CLIPPROJ_VERSION", "v3.1"),
                        help="ClipProj condition encoder (H3_CLIPPROJ_VERSION for ComfyUI)")
    args = parser.parse_args()
    encoder = TEXT_ENCODERS[args.text_encoder]
    task = args.request.parent
    request = json.loads(args.request.read_text(encoding="utf-8"))
    geometry = from_seconds(request.get("duration_s", 5.0),
                            width=int(request.get("width", 832)), height=int(request.get("height", 480)),
                            output_fps=int(request.get("output_fps", 24)))
    guides = request.get("guides", [])
    refs = request.get("references", {})
    if not isinstance(guides, list) or not isinstance(refs, dict):
        raise ValueError("guides must be a list and references must be an object")
    comfy = args.comfy
    condition_models = args.workbench / "condition-models"
    archive_models = args.models

    sys.path.insert(1, str(comfy))
    reserve_vram = args.reserve_vram if args.reserve_vram is not None else encoder["reserve_vram"]
    sys.argv = [sys.argv[0], "--fp16-vae", "--reserve-vram", str(reserve_vram), "--disable-xformers",
                "--use-ck-attention"]
    if os.getenv("H3_PINNED_MEMORY", "0") != "1":
        sys.argv.append("--disable-pinned-memory")
    if not encoder["dynamic_vram"]:
        sys.argv.append("--disable-dynamic-vram")
    import comfy.options
    comfy.options.enable_args_parsing()

    from safetensors.torch import save_file
    import torch
    import folder_paths
    import nodes
    from comfy import model_management
    from comfy_extras.nodes_minimax_h3 import (
        MiniMaxH3ImageToVideo, MiniMaxH3ReferenceToVideo, MiniMaxH3AddGuide,
    )
    from prefix_patch import install_prefix24

    torch.set_num_threads(2)
    torch.manual_seed(int(request.get("seed", 4106)))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for text and image conditioning")
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()

    projection = load_projection(args.workbench / "ClipProj") if encoder["projection"] else None
    for category in ("text_encoders", "clip_projections"):
        folder_paths.add_model_folder_path(category, str(condition_models), is_default=True)
    folder_paths.add_model_folder_path("vae", str(archive_models), is_default=True)

    frames = {key: read_image(request[key]) for key in ("first_frame", "last_frame") if request.get(key)}
    timeline = []
    for guide in guides:
        if "frame_idx" in guide:
            index = int(guide["frame_idx"])
        else:
            index = round(float(guide["at_seconds"]) * 24)
        guide_image = None
        if guide.get("image"):
            guide_image = read_image(guide["image"])
        elif guide.get("images"):
            import torch
            guide_image = torch.cat([read_image(path) for path in guide["images"]], dim=0)
        elif guide.get("video"):
            guide_image = read_video(guide["video"])
        guide_audio = read_audio(guide["audio"]) if guide.get("audio") else None
        if guide_image is None and guide_audio is None:
            raise ValueError("A timeline guide needs an image, video or audio")
        timeline.append((index, guide_image, guide_audio))

    reference_images = {f"ref_image_{i}": read_image(item) for i, item in enumerate(refs.get("images", []))}
    reference_videos, reference_video_audio = {}, {}
    for i, item in enumerate(refs.get("videos", [])):
        descriptor = {"path": item} if isinstance(item, str) else item
        reference_videos[f"ref_video_{i}"] = read_video(descriptor["path"])
        if descriptor.get("audio"):
            audio_path = descriptor["path"] if descriptor["audio"] is True else descriptor["audio"]
            reference_video_audio[f"ref_video_audio_{i}"] = read_audio(audio_path)
    reference_audios = {f"ref_audio_{i}": read_audio(item) for i, item in enumerate(refs.get("audios", []))}
    has_references = bool(reference_images or reference_videos or reference_audios)
    needs_video_vae = bool(frames or reference_images or reference_videos or any(img is not None for _, img, _ in timeline))
    needs_audio_vae = bool(reference_audios or reference_video_audio or any(sound is not None for _, _, sound in timeline))

    if encoder["prefix24"]:
        install_prefix24()
    with torch.inference_mode():
        clip, = nodes.CLIPLoader().load_clip(encoder["file"], encoder["clip_type"])
        if projection is not None:
            projection_file = {
                "v3-mlp": "mmh3-4b-ClipProj-v3-mlp.safetensors",
                "v3.1": "mmh3-4b-ClipProj-v3.1.safetensors",
            }[args.projection]
            clip, = projection.apply(clip, projection_file)
        vae = None
        audio_vae = None
        if needs_video_vae:
            manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
            video_vae = next(entry["name"] for entry in selected_weights(manifest, "fl2va")
                             if entry["id"] == "video_vae")
            vae, = nodes.VAELoader().load_vae(video_vae)
            original_encode = vae.encode
            released = False

            def encode_with_gpu_release(pixels):
                nonlocal released
                if not released:
                    model_management.unload_all_models()
                    gc.collect()
                    model_management.soft_empty_cache()
                    released = True
                return original_encode(pixels)

            vae.encode = encode_with_gpu_release
        if needs_audio_vae:
            if os.getenv("H3_AUDIO_VAE_FP32", "0") == "1":
                with patch.object(model_management.args, "fp16_vae", False), patch.object(
                    model_management.args, "fp32_vae", True
                ):
                    audio_vae, = nodes.VAELoader().load_vae("minimax_h3_audio_vae_fp32.safetensors")
                if audio_vae.vae_dtype != torch.float32:
                    raise RuntimeError("Requested FP32 H3 reference audio VAE was not loaded")
            else:
                audio_vae, = nodes.VAELoader().load_vae("minimax_h3_audio_vae_fp32.safetensors")
        if has_references:
            positive, latent = MiniMaxH3ReferenceToVideo.execute(
                clip, request["prompt"], geometry.width, geometry.height, geometry.native_frames,
                ref_image_size=refs.get("image_size", "match"),
                vae=vae, audio_vae=audio_vae,
                ref_images=reference_images, ref_videos=reference_videos,
                ref_video_audios=reference_video_audio, ref_audios=reference_audios,
            ).result
            if frames.get("first_frame") is not None:
                timeline.insert(0, (0, frames["first_frame"], None))
            if frames.get("last_frame") is not None:
                timeline.append((geometry.native_frames - 1, frames["last_frame"], None))
        else:
            positive, latent = MiniMaxH3ImageToVideo.execute(
                clip, vae, request["prompt"], geometry.width, geometry.height, geometry.native_frames, **frames
            ).result
        for frame_idx, pixels, soundtrack in timeline:
            positive, = MiniMaxH3AddGuide.execute(
                positive, latent, frame_idx, vae=vae, audio_vae=audio_vae,
                image=pixels, audio=soundtrack,
            ).result
        if len(positive) != 1:
            raise RuntimeError("条件编码返回了非单段的提示词")
        text, metadata = positive[0]
        video, audio = latent["samples"].unbind()
        if tuple(video.shape) != geometry.shapes["video"] or tuple(audio.shape) != geometry.shapes["audio"]:
            raise RuntimeError("H3 encoder returned an unexpected output latent shape")
        states, state_metadata = encode_condition(positive, latent)
        save_file(states, str(task / "condition.safetensors"), metadata=state_metadata)

    torch.cuda.synchronize()
    result = {
        "encoder": encoder["file"],
        "text_encoder": args.text_encoder,
        "projection": args.projection if projection is not None else None,
        "audio_vae_fp32": os.getenv("H3_AUDIO_VAE_FP32", "0") == "1",
        "anchors": [anchor["resolved_frame_index"] for anchor in metadata.get("minimax_keyframes", ())],
        "references": len(metadata.get("minimax_refs", ())),
        "geometry": as_metadata(geometry),
        "text_tokens": text.shape[1],
        "wall_s": perf_counter() - start,
        "torch_peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "rss_peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    (task / "condition.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
