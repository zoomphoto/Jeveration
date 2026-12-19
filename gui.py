r"""Gradio GUI for Jeveration text-to-image generation with image count and size dropdowns.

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
DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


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


def generate_images(pipe, prompt, num_images, size_label, seed, randomize_seed, auto_save, output_dir, progress=None):
    prompt = (prompt or "").strip()
    if not prompt:
        raise ValueError("Please enter a prompt.")

    count = int(num_images)
    width, height = SIZE_OPTIONS[size_label]
    base_seed = random.randint(0, 2**31 - 1) if randomize_seed else int(seed)

    save_dir = None
    if auto_save:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = os.path.join(output_dir, stamp)
        os.makedirs(save_dir, exist_ok=True)

    cuda = pipe.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(pipe.device)
    t0 = time.perf_counter()

    results = []
    seeds_used = []
    for i in range(count):
        if progress is not None:
            progress((i, count), desc=f"Generating image {i + 1}/{count}...")
        s = base_seed + i
        seeds_used.append(s)
        raw = pipe.text_to_image([prompt], pipe.generator(s))[0]
        img = resize_output(raw, width, height)
        if save_dir is not None:
            img.save(os.path.join(save_dir, f"{i:02d}_seed{s}_{width}x{height}.png"))
        results.append((img, f"Seed {s} • {width}×{height}"))

    if cuda:
        torch.cuda.synchronize(pipe.device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_img_ms = elapsed_ms / count
    device_name = torch.cuda.get_device_name(pipe.device) if cuda else "CPU"
    seed_desc = f"seed {seeds_used[0]}" if count == 1 else f"seeds {seeds_used[0]}–{seeds_used[-1]}"

    status = (
        f"Generated **{count}** image{'s' if count != 1 else ''} at **{width} × {height}** "
        f"in **{elapsed_ms:.0f} ms** ({per_img_ms:.0f} ms/img) on {device_name} ({seed_desc})."
    )
    if save_dir is not None:
        status += f"  \nSaved to `{save_dir}`"

    return results, base_seed, status


def build_ui(pipe, output_dir=DEFAULT_OUTPUT_DIR):
    import gradio as gr

    def on_generate(prompt, num_images, size_label, seed, randomize_seed, auto_save, progress=gr.Progress()):
        try:
            return generate_images(
                pipe,
                prompt,
                num_images,
                size_label,
                seed,
                randomize_seed,
                auto_save,
                output_dir,
                progress=progress,
            )
        except ValueError as exc:
            raise gr.Error(str(exc))

    with gr.Blocks(title="Jeveration Image Generator") as demo:
        gr.Markdown(
            "# Jeveration Image Generator\n"
            "Single-pass text-to-image generation. Native model output is **512 × 512**; "
            "other sizes in the dropdown are cleanly resized/cropped with Lanczos resampling."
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
                    auto_save = gr.Checkbox(label="Auto-save PNGs to outputs/", value=True)

                generate_btn = gr.Button("Generate", variant="primary", size="lg")
                status = gr.Markdown()

            with gr.Column(scale=3):
                gallery = gr.Gallery(
                    label="Generated Images",
                    format="png",
                    columns=2,
                    height=620,
                    object_fit="contain",
                    buttons=["download", "download_all", "fullscreen"],
                )

        gr.Examples(
            examples=T2I_EXAMPLES[:12],
            inputs=prompt,
            label="Example Prompts",
            examples_per_page=12,
        )

        inputs = [prompt, num_images, size, seed, randomize_seed, auto_save]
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
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--open", action="store_true", help="open the GUI in the default browser on launch")
    ap.add_argument("--share", action="store_true", help="also create a temporary public gradio.live link")
    args = ap.parse_args()

    pipe = load_pipeline(args)
    demo = build_ui(pipe, output_dir=args.output_dir)
    demo.queue().launch(
        server_name=args.host,
        server_port=args.port,
        inbrowser=args.open,
        share=args.share,
        theme="soft",
    )


if __name__ == "__main__":
    main()
