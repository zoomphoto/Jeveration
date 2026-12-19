"""Enhanced Jeveration sampling (temperature, top-p, CFG, iterative remasking) and optional 4-step SDXL-Lightning refiner with LoRA support."""
import gc
import math
import os

from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

from jeveration import config
from jeveration.images import to_uint8
from jeveration.random_state import sample_random_state

SDXL_BASE_REPO = "stabilityai/stable-diffusion-xl-base-1.0"
SDXL_LIGHTNING_REPO = "ByteDance/SDXL-Lightning"
SDXL_LIGHTNING_UNET = "sdxl_lightning_4step_unet.safetensors"


def _filter_top_p(logits, top_p=1.0, top_k=0):
    if top_k > 0:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits = logits.masked_fill(logits < v[..., -1:], float("-inf"))
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    return logits


@torch.no_grad()
def _sample_from_logits(logits, generator, temperature=1.0, top_p=1.0, top_k=0):
    b, n, k = logits.shape
    if temperature <= 0:
        return logits.argmax(dim=-1)
    scaled = logits.float() / temperature
    scaled = _filter_top_p(scaled, top_p=top_p, top_k=top_k)
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs.view(-1, k), 1, generator=generator).view(b, n)


@torch.no_grad()
def _code_logits_cfg(pipe, prompt, state, t, cfg_scale=1.0):
    if cfg_scale <= 1.0 + 1e-6:
        ids, mask = pipe.ptok([prompt])
        return pipe.model.code_logits(
            ids.to(pipe.device), mask.to(pipe.device), state, t, heads_in_autocast=True
        )
    ids, mask = pipe.ptok([prompt, ""])
    logits = pipe.model.code_logits(
        ids.to(pipe.device),
        mask.to(pipe.device),
        state.repeat(2, 1, 1),
        t.repeat(2),
        heads_in_autocast=True,
    )
    cond, uncond = logits[0:1], logits[1:2]
    return uncond + cfg_scale * (cond - uncond)


@torch.no_grad()
def sample_jeveration(
    pipe,
    prompt,
    seed,
    steps=1,
    cfg_scale=1.0,
    temperature=1.0,
    top_p=1.0,
):
    """Generate a single 512x512 uint8 numpy image using Jeveration with optional CFG, temperature/top-p, and iterative remasking."""
    gen = pipe.generator(int(seed))
    steps = max(1, int(steps))
    m = pipe.model

    if steps == 1 and abs(cfg_scale - 1.0) < 1e-6 and abs(temperature - 1.0) < 1e-6 and top_p >= 1.0:
        return pipe.text_to_image([prompt], gen)[0]

    state, t = sample_random_state(m.mask_emb, m.codebook_std, 1, gen)
    logits = _code_logits_cfg(pipe, prompt, state, t, cfg_scale=cfg_scale)
    codes = _sample_from_logits(logits, gen, temperature=temperature, top_p=top_p)

    if steps > 1:
        probs = F.softmax(logits.float() / max(temperature, 1e-4), dim=-1)
        conf = probs.gather(-1, codes.unsqueeze(-1)).squeeze(-1)
        n = config.NUM_CODES
        sigma = config.STATE_NOISE
        for step in range(1, steps):
            keep_frac = step / steps
            n_keep = int(round(n * keep_frac))
            order = torch.argsort(conf, dim=-1, descending=True)
            keep_mask = torch.zeros_like(conf, dtype=torch.bool)
            keep_mask.scatter_(1, order[:, :n_keep], True)
            remask = ~keep_mask
            next_state = torch.where(
                remask.unsqueeze(-1),
                m.mask_emb.view(1, 1, -1).float().expand(1, n, -1),
                m.codebook_std[codes],
            )
            s_noise = sigma * (1.0 - keep_frac)
            next_state = math.sqrt(1 - s_noise ** 2) * next_state + s_noise * torch.randn(
                next_state.shape, generator=gen, device=pipe.device
            )
            next_t = remask.float().mean(1)
            logits = _code_logits_cfg(pipe, prompt, next_state, next_t, cfg_scale=cfg_scale)
            new_codes = _sample_from_logits(logits, gen, temperature=temperature, top_p=top_p)
            codes = torch.where(remask, new_codes, codes)
            probs = F.softmax(logits.float() / max(temperature, 1e-4), dim=-1)
            new_conf = probs.gather(-1, codes.unsqueeze(-1)).squeeze(-1)
            conf = torch.where(remask, new_conf, torch.ones_like(conf))

    return to_uint8(pipe.codec.decode(codes, [prompt]))[0]


def _sdxl_work_size(width, height):
    """Compute an SDXL-friendly resolution (multiples of 64, min side >= 768) matching the target aspect ratio."""
    min_side = min(width, height)
    scale = 1.0 if min_side >= 768 else 768.0 / min_side
    w = max(512, int(round((width * scale) / 64.0)) * 64)
    h = max(512, int(round((height * scale) / 64.0)) * 64)
    return w, h


def _clear_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class SDXLLightningRefiner:
    """Lazy-loaded 4-step SDXL-Lightning img2img refiner with LoRA loading and VRAM-safe swapping."""

    def __init__(self, device="cuda"):
        self.device = torch.device(device)
        self.pipe = None
        self._active_lora = None

    def _ensure_loaded(self):
        if self.pipe is not None:
            return
        from diffusers import EulerDiscreteScheduler, StableDiffusionXLImg2ImgPipeline, UNet2DConditionModel
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        print("Loading 4-step SDXL-Lightning refiner (first run downloads weights to HF_HOME)...")
        unet_cfg = UNet2DConditionModel.load_config(SDXL_BASE_REPO, subfolder="unet")
        unet = UNet2DConditionModel.from_config(unet_cfg).to(dtype=torch.float16)
        ckpt = hf_hub_download(SDXL_LIGHTNING_REPO, SDXL_LIGHTNING_UNET)
        unet.load_state_dict(load_file(ckpt, device="cpu"))

        pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            SDXL_BASE_REPO,
            unet=unet,
            torch_dtype=torch.float16,
            variant="fp16",
        )
        pipe.scheduler = EulerDiscreteScheduler.from_config(
            pipe.scheduler.config, timestep_spacing="trailing"
        )
        pipe.vae.enable_slicing()
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe
        print("SDXL-Lightning refiner ready.")

    def to_device(self, device):
        if self.pipe is not None:
            self.pipe.to(device)
            if str(device) == "cpu":
                _clear_cuda()

    def set_lora(self, lora_spec):
        """Load or unload an SDXL LoRA from a local .safetensors file path or Hugging Face repo id."""
        lora_spec = (lora_spec or "").strip()
        if lora_spec == (self._active_lora or ""):
            return
        if self._active_lora:
            self.pipe.unload_lora_weights()
            self._active_lora = None
        if not lora_spec:
            return

        if os.path.isfile(lora_spec):
            folder, weight_name = os.path.split(os.path.abspath(lora_spec))
            self.pipe.load_lora_weights(folder, weight_name=weight_name)
        elif os.path.isdir(lora_spec):
            self.pipe.load_lora_weights(lora_spec)
        else:
            # Treat as Hugging Face repo_id (optionally "repo_id:filename.safetensors")
            if ":" in lora_spec and not lora_spec.startswith(("http://", "https://")):
                repo_id, weight_name = lora_spec.split(":", 1)
                self.pipe.load_lora_weights(repo_id.strip(), weight_name=weight_name.strip())
            else:
                self.pipe.load_lora_weights(lora_spec)
        self._active_lora = lora_spec

    @torch.no_grad()
    def refine_batch(
        self,
        images,
        prompt,
        seeds,
        target_size,
        strength=0.35,
        steps=4,
        guidance_scale=1.0,
        lora_spec="",
        lora_scale=0.8,
        progress_cb=None,
    ):
        """Refine a list of PIL images with SDXL-Lightning + optional LoRA and return PIL images at target_size."""
        self._ensure_loaded()
        self.to_device(self.device)
        self.set_lora(lora_spec)

        target_w, target_h = target_size
        work_w, work_h = _sdxl_work_size(target_w, target_h)
        strength = float(max(0.1, min(0.85, strength)))
        desired_steps = max(2, int(steps))
        # diffusers img2img executes int(num_inference_steps * strength) steps
        num_inference_steps = max(desired_steps, int(math.ceil(desired_steps / strength)))
        cross_attn_kwargs = {"scale": float(lora_scale)} if self._active_lora else None

        refined = []
        total = len(images)
        for i, (img, seed) in enumerate(zip(images, seeds)):
            if progress_cb is not None:
                progress_cb(i, total)
            prepared = ImageOps.fit(img, (work_w, work_h), method=Image.Resampling.LANCZOS)
            gen = torch.Generator(device=self.device).manual_seed(int(seed))
            out = self.pipe(
                prompt=prompt,
                image=prepared,
                strength=strength,
                num_inference_steps=num_inference_steps,
                guidance_scale=float(guidance_scale),
                generator=gen,
                cross_attention_kwargs=cross_attn_kwargs,
            ).images[0]
            if out.size != (target_w, target_h):
                out = out.resize((target_w, target_h), Image.Resampling.LANCZOS)
            refined.append(out)
        return refined


def move_jeveration(pipe, device):
    """Move Jeveration model + codec between CUDA and CPU cleanly to fit within 16 GB VRAM."""
    dev = torch.device(device)
    pipe.model.to(dev)
    if pipe.codec is not None:
        pipe.codec.to(dev)
    pipe.device = dev
    if dev.type == "cpu":
        _clear_cuda()
