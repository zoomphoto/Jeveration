r"""Gradio GUI for Jeveration text-to-image generation with count/size dropdowns, sampling controls, and optional 4-step SDXL-Lightning refiner + LoRA support.

    .\.venv\Scripts\python.exe gui.py
    .\.venv\Scripts\python.exe gui.py --open       # open automatically in the default browser
    .\.venv\Scripts\python.exe gui.py --port 7860
"""
import argparse
import datetime
import os
import random
import time

# Default caches to D:\jeveration-cache (keeps large Hugging Face downloads off C:)
DEFAULT_CACHE_ROOT = r"D:\jeveration-cache"
DEFAULT_WEIGHTS_DIR = os.path.join(DEFAULT_CACHE_ROOT, "weights")
if os.path.isdir(DEFAULT_CACHE_ROOT):
    os.environ.setdefault("HF_HOME", os.path.join(DEFAULT_CACHE_ROOT, "hf-home"))
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(DEFAULT_CACHE_ROOT, "triton-cache"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(DEFAULT_CACHE_ROOT, "torchinductor-cache"))

from PIL import Image, ImageOps
import torch

from app import T2I_EXAMPLES, WEIGHTS_REPO
from refiner import SDXLLightningRefiner, move_jeveration, sample_jeveration

SIZE_OPTIONS = {
    "256 × 256": (256, 256),
    "512 × 512 (Native)": (512, 512),
    "768 × 768": (768, 768),
    "1024 × 1024": (1024, 1024),
    "1280 × 720 (16:9)": (1280, 720),
    "720 × 1280 (9:16)": (720, 1280),
    "1024 × 768 (4:3)": (1024, 768),
    "768 × 1024 (3:4)": (768, 1024),
}
DEFAULT_SIZE = "512 × 512 (Native)"
COUNT_OPTIONS = [1, 2, 3, 4, 6, 8, 9, 12, 16]
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT_DIR = os.path.join(REPO_ROOT, "outputs")
DEFAULT_LORAS_DIR = os.path.join(REPO_ROOT, "loras")
LORA_EXTENSIONS = (".safetensors", ".pt", ".bin")


def list_local_loras(loras_dir=DEFAULT_LORAS_DIR):
    choices = ["None"]
    if os.path.isdir(loras_dir):
        for name in sorted(os.listdir(loras_dir)):
            if name.lower().endswith(LORA_EXTENSIONS):
                choices.append(name)
    return choices


def resize_output(image_array, width, height):
    """Convert uint8 [512, 512, 3] numpy array to PIL Image resized cleanly to (width, height)."""
    img = Image.fromarray(image_array)
    if (width, height) == img.size:
        return img
    if width == height:
        return img.resize((width, height), Image.Resampling.LANCZOS)
    return ImageOps.fit(img, (width, height), method=Image.Resampling.LANCZOS)


def resolve_weight(explicit_path, filename, weights_dir):
    """Return an existing local weight path, or download it into weights_dir from Hugging Face."""
    if explicit_path:
        return explicit_path
    local_path = os.path.join(weights_dir, filename)
    if os.path.isfile(local_path):
        return local_path
    from huggingface_hub import hf_hub_download
    os.makedirs(weights_dir, exist_ok=True)
    return hf_hub_download(WEIGHTS_REPO, filename, local_dir=weights_dir)


def load_pipeline(args):
    from jeveration import JeverationPipeline
    weights_path = resolve_weight(args.weights, "jeveration.pt", args.weights_dir)
    decoder_path = resolve_weight(args.decoder, "decoder512.pt", args.weights_dir)
    print(f"Loading Jeveration pipeline on {args.device}...")
    print(f"  weights: {weights_path}")
    print(f"  decoder: {decoder_path}")
    pipe = JeverationPipeline(
        weights_path,
        decoder=decoder_path,
        backbone=args.backbone,
        tatitok=args.tatitok,
        clip=args.clip,
        device=args.device,
    )
    # Warm up once so the first interactive request is fast
    pipe.text_to_image([T2I_EXAMPLES[0]], pipe.generator(0))
    if pipe.device.type == "cuda":
        torch.cuda.synchronize(pipe.device)
    print("Pipeline ready.")
    return pipe


def generate_images(
    pipe,
    refiner,
    target_device,
    prompt,
    num_images,
    size_label,
    seed,
    randomize_seed,
    auto_save,
    jev_steps,
    cfg_scale,
    temperature,
    top_p,
    use_refiner,
    refiner_strength,
    refiner_steps,
    lora_choice,
    lora_custom,
    lora_scale,
    output_dir=DEFAULT_OUTPUT_DIR,
    loras_dir=DEFAULT_LORAS_DIR,
    progress=None,
):
    prompt = (prompt or "").strip()
    if not prompt:
        raise ValueError("Please enter a prompt.")

    count = int(num_images)
    width, height = SIZE_OPTIONS[size_label]
    base_seed = random.randint(0, 2**31 - 1) if randomize_seed else int(seed)
    dev = torch.device(target_device)
    cuda = dev.type == "cuda"

    # Resolve LoRA path / HF repo id
    lora_spec = (lora_custom or "").strip()
    if not lora_spec and lora_choice and lora_choice != "None":
        lora_spec = os.path.join(loras_dir, lora_choice)

    # Ensure Jeveration is on target device (and SDXL off GPU if previously used)
    if refiner is not None and cuda and pipe.device.type != "cuda":
        refiner.to_device("cpu")
        move_jeveration(pipe, dev)

    if cuda:
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    raw_images = []
    seeds_used = []
    for i in range(count):
        if progress is not None:
            progress((i, count * (2 if use_refiner else 1)), desc=f"Jeveration {i + 1}/{count}...")
        s = base_seed + i
        seeds_used.append(s)
        arr = sample_jeveration(
            pipe,
            prompt,
            s,
            steps=int(jev_steps),
            cfg_scale=float(cfg_scale),
            temperature=float(temperature),
            top_p=float(top_p),
        )
        raw_images.append(arr)

    if cuda:
        torch.cuda.synchronize(dev)
    jev_ms = (time.perf_counter() - t0) * 1000.0

    refiner_ms = 0.0
    if use_refiner:
        if refiner is None:
            raise ValueError("Refiner is not initialized.")
        t_ref = time.perf_counter()
        if cuda:
            move_jeveration(pipe, "cpu")
        pil_drafts = [Image.fromarray(arr) for arr in raw_images]

        def ref_prog(idx, total):
            if progress is not None:
                progress((count + idx, count * 2), desc=f"SDXL Refiner {idx + 1}/{total}...")

        final_images = refiner.refine_batch(
            pil_drafts,
            prompt=prompt,
            seeds=seeds_used,
            target_size=(width, height),
            strength=float(refiner_strength),
            steps=int(refiner_steps),
            guidance_scale=0.0,
            lora_spec=lora_spec,
            lora_scale=float(lora_scale),
            progress_cb=ref_prog,
        )
        if cuda:
            torch.cuda.synchronize(dev)
        refiner_ms = (time.perf_counter() - t_ref) * 1000.0
    else:
        final_images = [resize_output(arr, width, height) for arr in raw_images]

    total_ms = (time.perf_counter() - t0) * 1000.0

    save_dir = None
    if auto_save:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = os.path.join(output_dir, stamp)
        os.makedirs(save_dir, exist_ok=True)

    results = []
    for i, (img, s) in enumerate(zip(final_images, seeds_used)):
        if save_dir is not None:
            suffix = "_refined" if use_refiner else ""
            img.save(os.path.join(save_dir, f"{i:02d}_seed{s}_{width}x{height}{suffix}.png"))
        tag = f"Seed {s} • {width}×{height}" + (" • SDXL Refined" if use_refiner else "")
        results.append((img, tag))

    device_name = torch.cuda.get_device_name(dev) if cuda else "CPU"
    seed_desc = f"seed {seeds_used[0]}" if count == 1 else f"seeds {seeds_used[0]}–{seeds_used[-1]}"

    timing_detail = (
        f"Jeveration {jev_ms:.0f} ms + SDXL Refiner {refiner_ms:.0f} ms"
        if use_refiner
        else f"{total_ms / count:.0f} ms/img"
    )
    status = (
        f"Generated **{count}** image{'s' if count != 1 else ''} at **{width} × {height}** "
        f"in **{total_ms:.0f} ms** ({timing_detail}) on {device_name} ({seed_desc})."
    )
    if use_refiner and lora_spec:
        status += f"  \nLoRA: `{os.path.basename(lora_spec)}` (scale {float(lora_scale):.2f})"
    if save_dir is not None:
        status += f"  \nSaved to `{save_dir}`"

    return results, base_seed, status


def build_ui(pipe, refiner, target_device="cuda", output_dir=DEFAULT_OUTPUT_DIR, loras_dir=DEFAULT_LORAS_DIR):
    import gradio as gr

    def on_generate(
        prompt,
        num_images,
        size_label,
        seed,
        randomize_seed,
        auto_save,
        jev_steps,
        cfg_scale,
        temperature,
        top_p,
        use_refiner,
        refiner_strength,
        refiner_steps,
        lora_choice,
        lora_custom,
        lora_scale,
        progress=gr.Progress(),
    ):
        try:
            return generate_images(
                pipe=pipe,
                refiner=refiner,
                target_device=target_device,
                prompt=prompt,
                num_images=num_images,
                size_label=size_label,
                seed=seed,
                randomize_seed=randomize_seed,
                auto_save=auto_save,
                jev_steps=jev_steps,
                cfg_scale=cfg_scale,
                temperature=temperature,
                top_p=top_p,
                use_refiner=use_refiner,
                refiner_strength=refiner_strength,
                refiner_steps=refiner_steps,
                lora_choice=lora_choice,
                lora_custom=lora_custom,
                lora_scale=lora_scale,
                output_dir=output_dir,
                loras_dir=loras_dir,
                progress=progress,
            )
        except Exception as exc:
            raise gr.Error(str(exc))

    def refresh_loras():
        choices = list_local_loras(loras_dir)
        return gr.Dropdown(choices=choices, value="None")

    with gr.Blocks(title="Jeveration Image Generator") as demo:
        gr.Markdown(
            "# Jeveration Image Generator\n"
            "Fast text-to-image generation with **CFG / multi-step remasking** controls and an optional "
            "**4-step SDXL-Lightning Refiner + SDXL LoRA** stage for photorealistic high-res detail."
        )

        with gr.Row():
            with gr.Column(scale=2):
                prompt = gr.Textbox(
                    label="Prompt",
                    placeholder="Describe the image you want to create...",
                    lines=4,
                )
                with gr.Row():
                    num_images = gr.Dropdown(
                        label="Number of images",
                        choices=COUNT_OPTIONS,
                        value=1,
                    )
                    size = gr.Dropdown(
                        label="Image size",
                        choices=list(SIZE_OPTIONS.keys()),
                        value=DEFAULT_SIZE,
                    )
                with gr.Row():
                    seed = gr.Number(label="Seed", value=0, precision=0)
                    randomize_seed = gr.Checkbox(label="Randomize seed", value=True)
                    auto_save = gr.Checkbox(label="Auto-save PNGs", value=True)

                with gr.Accordion("Jeveration Quality Settings (CFG, Steps, Sampling)", open=True):
                    with gr.Row():
                        jev_steps = gr.Slider(
                            label="Jeveration Steps (iterative remasking)",
                            minimum=1,
                            maximum=4,
                            step=1,
                            value=1,
                            info="1 = fastest; 4 = better hands & fine structure",
                        )
                        cfg_scale = gr.Slider(
                            label="CFG Scale",
                            minimum=1.0,
                            maximum=4.0,
                            step=0.25,
                            value=2.0,
                            info="2.0–3.0 = sharper realism; 1.0 = raw baseline",
                        )
                    with gr.Row():
                        temperature = gr.Slider(
                            label="Temperature",
                            minimum=0.2,
                            maximum=1.2,
                            step=0.05,
                            value=0.85,
                        )
                        top_p = gr.Slider(
                            label="Top-p",
                            minimum=0.5,
                            maximum=1.0,
                            step=0.05,
                            value=0.95,
                        )

                with gr.Accordion("4-Step SDXL-Lightning Refiner + LoRA (Optional)", open=False):
                    use_refiner = gr.Checkbox(
                        label="Enable 4-step SDXL-Lightning Refiner (downloads on first use)",
                        value=False,
                    )
                    with gr.Row():
                        refiner_strength = gr.Slider(
                            label="Refiner Strength (denoise)",
                            minimum=0.15,
                            maximum=0.75,
                            step=0.05,
                            value=0.35,
                            info="0.25–0.40 keeps layout while adding realistic texture",
                        )
                        refiner_steps = gr.Slider(
                            label="Refiner Steps",
                            minimum=2,
                            maximum=8,
                            step=1,
                            value=4,
                        )
                    with gr.Row():
                        lora_choice = gr.Dropdown(
                            label="Local SDXL LoRA (from loras/ folder)",
                            choices=list_local_loras(loras_dir),
                            value="None",
                            scale=3,
                        )
                        refresh_btn = gr.Button("Refresh", scale=1)
                    lora_custom = gr.Textbox(
                        label="Or Custom LoRA Path / Hugging Face Repo ID",
                        placeholder="e.g. D:\\loras\\realism.safetensors  or  repo/name:weights.safetensors",
                    )
                    lora_scale = gr.Slider(
                        label="LoRA Strength",
                        minimum=0.0,
                        maximum=1.5,
                        step=0.05,
                        value=0.8,
                    )

                generate_btn = gr.Button("Generate", variant="primary", size="lg")
                status = gr.Markdown()

            with gr.Column(scale=3):
                gallery = gr.Gallery(
                    label="Generated Images",
                    format="png",
                    columns=2,
                    height=680,
                    object_fit="contain",
                    buttons=["download", "download_all", "fullscreen"],
                )

        gr.Examples(
            examples=T2I_EXAMPLES[:12],
            inputs=prompt,
            label="Example Prompts",
            examples_per_page=12,
        )

        refresh_btn.click(refresh_loras, inputs=[], outputs=[lora_choice])
        inputs = [
            prompt,
            num_images,
            size,
            seed,
            randomize_seed,
            auto_save,
            jev_steps,
            cfg_scale,
            temperature,
            top_p,
            use_refiner,
            refiner_strength,
            refiner_steps,
            lora_choice,
            lora_custom,
            lora_scale,
        ]
        outputs = [gallery, seed, status]
        generate_btn.click(on_generate, inputs=inputs, outputs=outputs)
        prompt.submit(on_generate, inputs=inputs, outputs=outputs)

    return demo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=None, help="path to jeveration.pt (default: D:\\jeveration-cache\\weights\\jeveration.pt)")
    ap.add_argument("--decoder", default=None, help="path to decoder512.pt (default: D:\\jeveration-cache\\weights\\decoder512.pt)")
    ap.add_argument("--weights-dir", default=DEFAULT_WEIGHTS_DIR, help="directory for downloaded weights")
    ap.add_argument("--backbone", default=None, help="local copy of Qwen3.5-4B (default: Hugging Face Hub)")
    ap.add_argument("--tatitok", default=None, help="local copy of TA-TiTok VQ-128 (default: Hugging Face Hub)")
    ap.add_argument("--clip", default=None, help="local copy of CLIP ViT-L/14-336 (default: Hugging Face Hub)")
    ap.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="folder for auto-saved PNGs")
    ap.add_argument("--loras-dir", default=DEFAULT_LORAS_DIR, help="folder scanned for local SDXL LoRA files")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--open", action="store_true", help="open the GUI in the default browser on launch")
    ap.add_argument("--share", action="store_true", help="also create a temporary public gradio.live link")
    args = ap.parse_args()

    os.makedirs(args.loras_dir, exist_ok=True)
    pipe = load_pipeline(args)
    refiner = SDXLLightningRefiner(device=args.device)
    demo = build_ui(
        pipe,
        refiner,
        target_device=args.device,
        output_dir=args.output_dir,
        loras_dir=args.loras_dir,
    )
    demo.queue().launch(
        server_name=args.host,
        server_port=args.port,
        inbrowser=args.open,
        share=args.share,
        theme="soft",
    )


if __name__ == "__main__":
    main()
