"""Generate an image-to-video clip with Wan 2.2 I2V on Kaggle.

The script downloads the official T5 and VAE components and the two ComfyUI
FP8-scaled experts from Hugging Face. Expert files are downloaded and
converted to this repository's custom weight-only INT8 layers one at a time.

This is an experimental route: INT8 Linear weights are dequantized on each
forward pass, so generation can be slow. The full 14B experts may also exceed
one T4's available VRAM. This script is not a performance claim.

Use ``--lightning`` to merge the official four-step I2V-A14B LoRA into each
expert during streamed loading and sample with the matching shifted Euler path.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import logging
import math
import sys
import time
from pathlib import Path
from types import MethodType

import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = Path("/kaggle/working/wan_models")
HF_I2V_REPO = "Wan-AI/Wan2.2-I2V-A14B"
HF_COMFY_REPO = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
HF_LIGHTNING_REPO = "lightx2v/Wan2.2-Lightning"
LIGHTNING_ADAPTER_DIR = "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1"
COMFY_PREFIX = "split_files/diffusion_models/"
EXPERT_FILES = {
    "high_noise_model": "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
    "low_noise_model": "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
}
DAEMON_CUDA_OOM_EXIT_CODE = 75


class WanCudaOOMError(RuntimeError):
    """Fatal worker error carrying diagnostics for the parent pipeline."""

    error_type = "cuda_oom"
    exit_code = DAEMON_CUDA_OOM_EXIT_CODE


def cuda_oom_diagnostics(error: BaseException) -> str:
    """Return actionable per-GPU state for a CUDA allocation failure."""
    details = [f"{type(error).__name__}: {error}"]
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(index)
            details.append(
                "gpu=%d allocated=%.2fGiB reserved=%.2fGiB free=%.2fGiB total=%.2fGiB peak=%.2fGiB"
                % (
                    index,
                    torch.cuda.memory_allocated(index) / 2**30,
                    torch.cuda.memory_reserved(index) / 2**30,
                    free / 2**30,
                    total / 2**30,
                    torch.cuda.max_memory_allocated(index) / 2**30,
                )
            )
    return "CUDA out of memory during Wan2.2 generation; " + "; ".join(details)


def raise_cuda_oom(error: BaseException) -> None:
    if isinstance(error, torch.cuda.OutOfMemoryError):
        raise WanCudaOOMError(cuda_oom_diagnostics(error)) from error
    raise error


def download(repo_id: str, filename: str, destination_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    destination_dir.mkdir(parents=True, exist_ok=True)
    path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(destination_dir),
        )
    )
    if not path.is_file():
        raise FileNotFoundError(f"Hugging Face download did not produce {path}")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image", type=Path, default=REPO_ROOT / "examples" / "i2v_input.JPG"
    )
    parser.add_argument(
        "--prompt",
        default="A gentle camera push-in. The subject moves naturally while the scene remains consistent.",
    )
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument(
        "--output", type=Path, default=Path("/kaggle/working/wan_i2v_preview.mp4")
    )
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument(
        "--lightning",
        action="store_true",
        help="Merge the official 4-step I2V-A14B Lightning LoRAs into each expert before INT8 conversion, then use shifted Euler sampling",
    )
    parser.add_argument("--frames", type=int, default=17)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expert-source-dir", type=Path,
        help="Optional mounted folder containing the original Comfy FP8 expert filenames; read directly without copying, downloading or deleting them.")
    parser.add_argument("--profile-stages", action="store_true",
        help="Synchronize stage boundaries and write per-request timing/CUDA memory metrics next to the output video.")
    parser.add_argument("--cpu-expert-cache-gib", type=float, default=14,
        help="Bounded CPU reuse of the high-noise expert; 0 disables. Evicted when conversion needs RAM.")
    parser.add_argument("--host-reserve-gib", type=float, default=3)
    parser.add_argument("--expert-cache-dir", type=Path,
        help="Optional converted-expert disk cache. Two experts need about 27 GiB plus source download space.")
    parser.add_argument("--expert-disk-cache-policy", choices=["both", "low_only"], default="both",
        help="Use low_only to reserve converted disk space for the low-noise expert while the high expert uses the bounded RAM cache.")
    parser.add_argument("--expert-cache-max-gib", type=float, default=32)
    parser.add_argument("--prompt-cache-dir", type=Path, default=MODELS_DIR / "prompt_cache")
    parser.add_argument("--vae-stream-to-cpu", action="store_true",
        help="Copy completed temporal VAE chunks to CPU instead of accumulating decoded video on GPU.")
    parser.add_argument("--quantization", choices=["per_tensor", "per_channel"], default="per_tensor")
    parser.add_argument("--placement", choices=["balanced", "contiguous"], default="balanced",
        help="Experimental contiguous placement reduces GPU boundaries but changes activation headroom.")
    parser.add_argument('--capture-linear-inputs', type=Path)
    parser.add_argument('--capture-layer', action='append', default=[])
    parser.add_argument('--capture-max-tokens', type=int, default=32)
    parser.add_argument('--stream-expert-to-gpu', action='store_true',
        help='Place converted tensors directly on planned GPUs, avoiding a complete second CPU expert beside a cached expert.')
    parser.add_argument("--keep-fp16", action="append", default=[],
        help="Experimental glob of Linear module names to retain in FP16; repeat to select multiple groups.")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--max-memory-gib",
        type=float,
        default=8.0,
        help="Maximum planned DiT storage per GPU; leave headroom for T4 activations",
    )
    parser.add_argument(
        "--gpu0-memory-gib", type=float,
        help="Override the planned DiT storage budget for CUDA device 0",
    )
    parser.add_argument(
        "--gpu1-memory-gib", type=float,
        help="Override the planned DiT storage budget for CUDA device 1",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        help="Optional local Wan 2.2 I2V model directory with high_noise_model, low_noise_model, T5, and VAE files",
    )
    parser.add_argument(
        "--max-area",
        type=int,
        default=480 * 832,
        help="Maximum image area passed to Wan. Lower this for longer shots when activation VRAM is limiting.",
    )
    parser.add_argument(
        "--memory-telemetry",
        action="store_true",
        help="Log allocated, reserved, free, and total CUDA memory around major stages.",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Keep the model loaded and process JSON task objects from stdin.",
    )
    return parser


def log_cuda_memory(label: str) -> None:
    """Log per-device memory without changing allocation behavior."""
    for index in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(index)
        logging.info(
            "CUDA memory %s gpu=%d allocated=%.2fGiB reserved=%.2fGiB free=%.2fGiB total=%.2fGiB",
            label,
            index,
            torch.cuda.memory_allocated(index) / 2**30,
            torch.cuda.memory_reserved(index) / 2**30,
            free / 2**30,
            total / 2**30,
        )


def normalize_daemon_task(task: dict, *, sample_fps: int = 16) -> dict:
    """Validate and normalize the wrapper-compatible JSON task fields."""
    required = ("input_image", "output_video", "prompt")
    missing = [key for key in required if not str(task.get(key, "")).strip()]
    if missing:
        raise ValueError(f"Missing daemon task field(s): {', '.join(missing)}")
    normalized = {
        "image": task["input_image"],
        "output": task["output_video"],
        "prompt": task["prompt"],
        "negative_prompt": task.get("negative_prompt", ""),
    }
    if "frames" in task:
        try:
            normalized["frames"] = int(task["frames"])
        except (TypeError, ValueError) as error:
            raise ValueError("frames must be an integer") from error
    elif "clip_duration" in task:
        duration = float(task["clip_duration"])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("clip_duration must be a finite number greater than zero")
        normalized["frames"] = max(17, 4 * math.ceil((duration * sample_fps - 1) / 4) + 1)
    if "seed" in task:
        try:
            normalized["seed"] = int(task["seed"])
        except (TypeError, ValueError) as error:
            raise ValueError("seed must be an integer") from error
    elif task.get("clip_name"):
        normalized["seed"] = int.from_bytes(
            hashlib.sha256(str(task["clip_name"]).encode("utf-8")).digest()[:4],
            "big",
        )
    for key in ("steps", "max_area"):
        if key in task:
            try:
                normalized[key] = int(task[key])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{key} must be an integer") from error
    if "frames" in normalized and (
        normalized["frames"] < 1 or (normalized["frames"] - 1) % 4
    ):
        raise ValueError("frames must be 4n+1, for example 17 or 49")
    if "steps" in normalized and normalized["steps"] < 2:
        raise ValueError("steps must be at least 2")
    if "max_area" in normalized and normalized["max_area"] <= 0:
        raise ValueError("max_area must be greater than zero")
    return normalized


class WanVideoWorker:
    """Reusable Wan runtime with staged, one-expert-at-a-time loading."""

    def __init__(self, args: argparse.Namespace, *, daemon: bool = False):
        self.args = args
        self._validate_runtime_args()
        if not torch.cuda.is_available():
            raise RuntimeError("Enable a Kaggle GPU accelerator before running this script.")
        if args.device < 0 or args.device >= torch.cuda.device_count():
            raise ValueError(f"GPU {args.device} is unavailable on this Kaggle session.")
        if torch.cuda.device_count() < 2:
            raise RuntimeError("This staged 14B Kaggle path needs two visible GPUs so the expert can be sharded.")
        torch.cuda.set_device(args.device)
        logging.info("Using %s", torch.cuda.get_device_name(args.device))
        if args.memory_telemetry:
            log_cuda_memory("startup")

        from wan.configs import WAN_CONFIGS
        from wan.image2video import WanI2V
        config = copy.deepcopy(WAN_CONFIGS["i2v-A14B"])
        config.param_dtype = torch.float16
        config.t5_dtype = torch.bfloat16
        if args.lightning:
            config.sample_shift, config.sample_steps = 5.0, 4
            config.sample_guide_scale = (1.0, 1.0)

        checkpoint_dir = args.model_dir or MODELS_DIR
        shared = []
        if args.model_dir:
            if not args.model_dir.is_dir():
                raise FileNotFoundError(f"Model directory not found: {args.model_dir}")
            for component in (config.t5_checkpoint, config.vae_checkpoint):
                if not (args.model_dir / component).is_file():
                    raise FileNotFoundError(f"{args.model_dir / component} is missing from --model-dir")
        else:
            shared = [download(HF_I2V_REPO, config.t5_checkpoint, MODELS_DIR),
                      download(HF_I2V_REPO, config.vae_checkpoint, MODELS_DIR)]
        from runtime_cache import file_identity
        t5_cache_identity = file_identity(checkpoint_dir / config.t5_checkpoint)
        model = None
        try:
            model = WanI2V(config, str(checkpoint_dir), device_id=args.device,
                           t5_cpu=True, init_on_cpu=True, convert_model_dtype=False)
        finally:
            if model is not None:
                for path in shared:
                    path.unlink(missing_ok=True)
            gc.collect()
        self.config, self.model = config, model
        # Keep the daemon's CPU text encoder only long enough to encode a prompt.
        # Restoring it between high/low expert swaps needlessly reloads 11+ GiB.
        model.release_t5_after_encode = True
        model.vae_cpu_offload = not bool(args.model_dir)
        self._t5_checkpoint = checkpoint_dir / config.t5_checkpoint
        self._t5_tokenizer_path = config.t5_tokenizer
        self._t5_released_for_expert_swap = False
        self._prompt_context_cache: dict[str, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        self._prompt_text_cache: dict[str, tuple[str, str]] = {}
        from runtime_cache import ExpertCache, PromptDiskCache, cache_source_identity, file_identity, digest
        self._expert_cache = ExpertCache(cpu_gib=args.cpu_expert_cache_gib,
            reserve_gib=args.host_reserve_gib, directory=args.expert_cache_dir,
            disk_gib=args.expert_cache_max_gib)
        self._expert_keys = {}
        self._expert_weight_ids = {}
        self._expert_active_keys = {}
        self._conversion_identity = cache_source_identity()
        tokenizer = model.text_encoder.tokenizer.tokenizer
        tokenizer_identity = tokenizer.backend_tokenizer.to_str() if hasattr(tokenizer, 'backend_tokenizer') else {
            'vocabulary': tokenizer.get_vocab(), 'special_tokens': tokenizer.special_tokens_map,
            'settings': tokenizer.init_kwargs}
        self._prompt_disk_cache = PromptDiskCache(args.prompt_cache_dir, {
            "checkpoint": t5_cache_identity,
            "dtype": str(config.t5_dtype), "text_len": config.text_len,
            "tokenizer": config.t5_tokenizer,
            "tokenizer_sha256": digest(tokenizer_identity),
            "tokenizer_implementation": file_identity(REPO_ROOT / 'wan/modules/tokenizers.py'),
            "implementation": file_identity(REPO_ROOT / 'wan/modules/t5.py'),
        })
        model.vae.stream_to_cpu = args.vae_stream_to_cpu
        self._current_metrics = None
        self._phase_starts = {}
        model._wan_worker = self
        if args.lightning:
            logging.info("Lightning CFG=1: negative prompts do not affect denoising; encode positive constraints explicitly")
        if not args.model_dir:
            model._staged_expert_loading = True
            model._prepare_model_for_timestep = MethodType(WanVideoWorker._prepare_expert, model)

    def _memory_snapshot(self):
        result = []
        for index in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(index)
            result.append({"device": index, "name": torch.cuda.get_device_name(index),
                "allocated_bytes": torch.cuda.memory_allocated(index),
                "reserved_bytes": torch.cuda.memory_reserved(index),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(index),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(index),
                "free_bytes": free, "total_bytes": total})
        return result

    def profile_event(self, label, event):
        if not self.args.profile_stages or self._current_metrics is None:
            return
        for index in range(torch.cuda.device_count()):
            torch.cuda.synchronize(index)
        if event == "start":
            self._phase_starts[label] = time.perf_counter()
        else:
            start = self._phase_starts.pop(label)
            self._current_metrics["phases"].append({"stage": label,
                "wall_seconds": time.perf_counter() - start,
                "cuda": self._memory_snapshot(),
                "peak_scope": "cumulative_since_request_start"})

    def _finish_metrics(self, args, status, error=None):
        if self._current_metrics is None:
            return
        metrics = self._current_metrics
        metrics.update(status=status, error=error,
            wall_seconds=time.perf_counter() - self._request_started,
            incomplete_stages=list(self._phase_starts))
        if hasattr(self, '_expert_cache'):
            from runtime_cache import available_ram
            metrics['host_ram_available_bytes_at_finish'] = available_ram()
        if self.args.profile_stages:
            try:
                metrics["cuda"] = self._memory_snapshot()
            except Exception as snapshot_error:
                metrics["memory_snapshot_error"] = str(snapshot_error)
        try:
            destination = args.output.with_suffix(".metrics.json")
            if destination.exists():
                destination.rename(destination.with_name(f"{args.output.stem}.metrics.previous-{time.time_ns()}.json"))
            destination.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        except OSError:
            logging.exception("Could not save request metrics")
        self._current_metrics = None

    def _release_t5_for_expert_swap(self) -> None:
        """Free CPU T5 weights before converting the opposite DiT expert."""
        text_encoder = getattr(self.model, "text_encoder", None)
        if text_encoder is None or text_encoder.model is None:
            return
        text_encoder.model = None
        gc.collect()
        self._t5_released_for_expert_swap = True
        logging.info("Released CPU T5 weights before expert conversion")

    def _restore_t5_after_expert_swap(self) -> None:
        """Restore T5 after expert conversion so the daemon can serve the next task."""
        if not self._t5_released_for_expert_swap:
            return
        if not self._t5_checkpoint.is_file():
            self._t5_checkpoint = download(
                HF_I2V_REPO, self.config.t5_checkpoint, MODELS_DIR
            )
        from wan.modules.t5 import T5EncoderModel

        tokenizer_path = self._t5_tokenizer_path
        local_tokenizer_path = self._t5_checkpoint.parent / tokenizer_path
        if local_tokenizer_path.is_dir():
            tokenizer_path = str(local_tokenizer_path)
        self.model.text_encoder = T5EncoderModel(
            text_len=self.config.text_len,
            dtype=self.config.t5_dtype,
            device=torch.device("cpu"),
            checkpoint_path=str(self._t5_checkpoint),
            tokenizer_path=tokenizer_path,
        )
        self._t5_released_for_expert_swap = False
        logging.info("Restored CPU T5 weights after expert conversion")

    def prepare_prompts(self, prompts: list[dict]) -> int:
        """Encode all experiment prompts once, retain only small CPU contexts."""
        if not prompts:
            return 0
        if not hasattr(self, '_prompt_disk_cache'):
            from quantization.runtime_cache import PromptDiskCache
            self._prompt_disk_cache = PromptDiskCache(None, {})
        pending = []
        for item in prompts:
            key = str(item.get("cache_key", "")).strip()
            prompt = str(item.get("prompt", ""))
            negative = str(item.get("negative_prompt", "")) or self.model.sample_neg_prompt
            if not key or not prompt.strip():
                raise ValueError("Each prompt needs a non-empty cache_key and prompt")
            if self._prompt_text_cache.get(key) != (prompt, negative):
                disk_key = self._prompt_disk_cache.key(prompt, negative, self.args.lightning)
                cached = self._prompt_disk_cache.load(disk_key)
                if cached is not None:
                    self._prompt_context_cache[key] = cached
                    self._prompt_text_cache[key] = (prompt, negative)
                    logging.info("Prompt disk cache hit: %s", key)
                else:
                    pending.append((key, prompt, negative))
        if not pending:
            self._release_t5_for_expert_swap()
            return len(prompts)
        encoder = self.model.text_encoder
        if encoder.model is None:
            self._restore_t5_after_expert_swap()
            # Restoration replaces the wrapper; the old local object has no model.
            encoder = self.model.text_encoder
        started = time.perf_counter()
        negative_contexts = {}
        for key, prompt, negative in pending:
            positive_context = encoder([prompt], torch.device("cpu"))
            if self.args.lightning:
                negative_context = []  # CFG=1 never evaluates the unconditional branch.
            else:
                if negative not in negative_contexts:
                    negative_contexts[negative] = encoder([negative], torch.device("cpu"))
                negative_context = negative_contexts[negative]
            self._prompt_context_cache[key] = (
                [tensor.detach().cpu() for tensor in positive_context],
                [tensor.detach().cpu() for tensor in negative_context],
            )
            self._prompt_text_cache[key] = (prompt, negative)
            try:
                self._prompt_disk_cache.save(self._prompt_disk_cache.key(prompt, negative, self.args.lightning),
                    self._prompt_context_cache[key])
            except OSError:
                logging.warning("Prompt cache write failed; retaining RAM contexts", exc_info=True)
        encoder.model = None
        gc.collect()
        self._t5_released_for_expert_swap = True
        context_bytes = sum(
            tensor.numel() * tensor.element_size()
            for positive, negative in self._prompt_context_cache.values()
            for tensor in (*positive, *negative)
        )
        logging.info(
            "Cached %d prompt pairs (%.1f MiB) on CPU in %.1fs; released T5 weights",
            len(self._prompt_context_cache), context_bytes / 2**20,
            time.perf_counter() - started,
        )
        return len(prompts)

    def _validate_runtime_args(self):
        args = self.args
        for name in ('cpu_expert_cache_gib', 'host_reserve_gib', 'expert_cache_max_gib'):
            value = getattr(args, name, 0)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if getattr(args, "expert_source_dir", None):
            for filename in EXPERT_FILES.values():
                if not (args.expert_source_dir / filename).is_file():
                    raise FileNotFoundError(f"Mounted expert is missing: {args.expert_source_dir / filename}")
        if args.lightning and args.model_dir:
            raise ValueError("--lightning currently requires the streamed Comfy FP8 checkpoint path; omit --model-dir.")
        if args.lightning and args.steps not in (4, 20):
            raise ValueError("The Lightning adapter is distilled for exactly 4 steps; pass --steps 4 or omit --steps.")
        if args.lightning:
            args.steps = 4
        if args.steps < 2:
            raise ValueError("Use at least 2 denoising steps so both experts can run.")
        if args.frames < 1 or (args.frames - 1) % 4:
            raise ValueError("Wan frame counts must be 4n+1, for example 17 or 49.")
        if args.max_area <= 0:
            raise ValueError("--max-area must be greater than zero.")

    def _prepare_expert(self, t, boundary, offload_model):
        del offload_model
        worker = self._wan_worker
        args = worker.args
        expert_name = "high_noise_model" if t.item() >= boundary else "low_noise_model"
        other_name = "low_noise_model" if expert_name == "high_noise_model" else "high_noise_model"
        expert = getattr(self, expert_name)
        if expert is None:
            expert_started = time.perf_counter()
            other = getattr(self, other_name)
            if other is not None:
                worker._release_t5_for_expert_swap()
                setattr(self, other_name, None)
                worker._retain_expert(other_name, other)
                del other
                gc.collect()
                torch.cuda.empty_cache()
            cache_status = "miss"
            conversion_seconds = 0.0
            key = worker._expert_keys.get(expert_name)
            details = {}
            gpu_ids = [self.device.index] + [i for i in range(torch.cuda.device_count())
                                             if i != self.device.index]
            placement_options = {
                'max_memory_gib': args.max_memory_gib,
                'max_memory_gib_by_device': {i: budget for i, budget in
                    ((0, args.gpu0_memory_gib), (1, args.gpu1_memory_gib)) if budget is not None},
                'placement': args.placement,
            }
            use_disk = args.expert_cache_dir is not None and (
                args.expert_disk_cache_policy == "both" or expert_name == "low_noise_model")
            disk_read_seconds = disk_write_seconds = source_seconds = 0.0
            disk_checked = False
            if key:
                expert = worker._expert_cache.take_cpu(key)
                if expert is not None:
                    cache_status = "cpu_hit"
                elif use_disk:
                    disk_started = time.perf_counter()
                    cached = worker._expert_cache.load_disk(key, gpu_ids=gpu_ids, **placement_options)
                    if cached is not None:
                        expert, details['streamed_device_map'] = cached
                    disk_read_seconds += time.perf_counter() - disk_started
                    disk_checked = True
                    if expert is not None:
                        cache_status = "disk_hit"
            mounted_checkpoint = args.expert_source_dir / EXPERT_FILES[expert_name] if args.expert_source_dir else None
            if mounted_checkpoint is not None and not mounted_checkpoint.is_file():
                raise FileNotFoundError(f"Mounted expert is missing: {mounted_checkpoint}")
            checkpoint = None
            adapter = None
            try:
                source_started = time.perf_counter()
                if expert is None:
                    checkpoint = mounted_checkpoint or download(HF_COMFY_REPO, COMFY_PREFIX + EXPERT_FILES[expert_name], MODELS_DIR)
                if expert is None and args.lightning:
                    adapter = download(HF_LIGHTNING_REPO,
                                       f"{LIGHTNING_ADAPTER_DIR}/{expert_name}.safetensors",
                                       MODELS_DIR / "lightning")
                source_seconds = time.perf_counter() - source_started if expert is None else 0.0
                from kaggle_single_expert import load_fp8_scaled_wan_checkpoint, dispatch_wan_model_across_gpus
                if expert is None:
                    from runtime_cache import digest, file_identity
                    if key is None:
                        weight_identity = {'source': file_identity(checkpoint),
                            'adapter': file_identity(adapter) if adapter else None}
                        worker._expert_weight_ids[expert_name] = digest(weight_identity)
                        key = digest({'expert': expert_name, **weight_identity,
                            'quantization': args.quantization, 'keep_fp16': args.keep_fp16,
                            'implementation': worker._conversion_identity})
                        worker._expert_keys[expert_name] = key
                    if use_disk and not disk_checked:
                        disk_started = time.perf_counter()
                        cached = worker._expert_cache.load_disk(key, gpu_ids=gpu_ids, **placement_options)
                        if cached is not None:
                            expert, details['streamed_device_map'] = cached
                        disk_read_seconds += time.perf_counter() - disk_started
                    if expert is not None:
                        cache_status = "disk_hit"
                    else:
                        # The next converted expert is approximately source-sized;
                        # release cached RAM when it would crowd conversion.
                        worker._expert_cache.reserve_conversion_memory(2 * 2**30 if args.stream_expert_to_gpu else checkpoint.stat().st_size)
                        logging.info("Converting %s to custom INT8 Linear layers%s", expert_name,
                                     " with merged 4-step Lightning LoRA" if adapter else "")
                        conversion_started = time.perf_counter()
                        expert, details = load_fp8_scaled_wan_checkpoint(checkpoint, lora_file=adapter,
                            quantization=args.quantization, keep_fp16=args.keep_fp16,
                            gpu_ids=gpu_ids if args.stream_expert_to_gpu else None,
                            **placement_options)
                        conversion_seconds = time.perf_counter() - conversion_started
                        logging.info("%s conversion completed in %.1fs", expert_name, conversion_seconds)
                        if mounted_checkpoint is None:
                            checkpoint.unlink(missing_ok=True)
                        if use_disk:
                            disk_started = time.perf_counter()
                            try:
                                worker._expert_cache.save_disk(key, expert, details['model_config'])
                            except (OSError, RuntimeError):
                                logging.warning('Expert disk cache write failed; continuing uncached', exc_info=True)
                            disk_write_seconds = time.perf_counter() - disk_started
                worker._expert_active_keys[expert_name] = key
                logging.info('Expert cache %s: %s', expert_name, cache_status)
                expert, device_map = dispatch_wan_model_across_gpus(
                    expert, gpu_ids, device_map_override=details.get('streamed_device_map'),
                    **placement_options)
                logging.info("%s dispatch completed", expert_name)
                from precision_calibration import install_capture
                install_capture(expert, args.capture_linear_inputs, expert_name,
                    args.capture_layer, args.capture_max_tokens, worker._expert_weight_ids.get(expert_name, ''))
                logging.info("Expert device map: %s", device_map)
                if args.memory_telemetry:
                    log_cuda_memory(f"after-{expert_name}")
                torch.cuda.synchronize(self.device)
                setattr(self, expert_name, expert)
            finally:
                if mounted_checkpoint is None and checkpoint is not None:
                    checkpoint.unlink(missing_ok=True)
                if adapter is not None:
                    adapter.unlink(missing_ok=True)
                gc.collect()
            logging.info("Loaded %s on %s", expert_name, self.device)
            if worker._current_metrics is not None:
                worker._current_metrics["expert_loads"].append({"expert": expert_name,
                    "wall_seconds": time.perf_counter() - expert_started,
                    "cache_status": cache_status,
                    "source_acquisition_seconds": source_seconds,
                    "disk_read_seconds": disk_read_seconds,
                    "disk_write_seconds": disk_write_seconds,
                    "checkpoint_conversion_wall_seconds": conversion_seconds,
                    "int8_pack_seconds": details.get("int8_pack_seconds", 0.0),
                    "lora_merge_seconds": details.get("lora_merge_seconds", 0.0),
                    "includes": "source acquisition, cache lookup/write, LoRA merge, quantization and dispatch"})
        return getattr(self, expert_name)

    def _retain_expert(self, name, expert):
        key = self._expert_active_keys.get(name)
        if key:
            self._expert_cache.retain(key, name, expert)

    def cleanup(self):
        for name in ("high_noise_model", "low_noise_model"):
            expert = getattr(self.model, name, None)
            if expert is not None:
                setattr(self.model, name, None)
                del expert
        self._prompt_context_cache.clear()
        self._prompt_text_cache.clear()
        self._expert_cache.cpu.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def generate(self, task: dict) -> Path:
        args = copy.copy(self.args)
        normalized = normalize_daemon_task(task, sample_fps=self.config.sample_fps)
        for key, value in normalized.items():
            setattr(args, key, value)
        args.image, args.output = Path(args.image), Path(args.output)
        if not args.image.is_file():
            raise FileNotFoundError(f"Input image not found: {args.image}")
        if args.frames < 1 or (args.frames - 1) % 4:
            raise ValueError("Wan frame counts must be 4n+1, for example 17 or 49.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        self._request_started = time.perf_counter()
        self._phase_starts = {}
        self._current_metrics = {"schema_version": 1, "frames": args.frames,
            "max_area": args.max_area, "seed": args.seed, "steps": args.steps,
            "sampling_mode": "lightning" if args.lightning else "base",
            "quantization": args.quantization, "keep_fp16": args.keep_fp16,
            "placement": args.placement,
            "stream_expert_to_gpu": args.stream_expert_to_gpu,
            "cpu_expert_cache_gib": args.cpu_expert_cache_gib,
            "vae_stream_to_cpu": args.vae_stream_to_cpu,
            "profiling_synchronizes_cuda": args.profile_stages, "phases": [], "expert_loads": []}
        if args.profile_stages:
            for index in range(torch.cuda.device_count()):
                torch.cuda.synchronize(index)
                torch.cuda.reset_peak_memory_stats(index)
        try:
            cache_key = str(task.get("prompt_cache_key", ""))
            cached_context = self._prompt_context_cache.get(cache_key)
            effective_negative = args.negative_prompt or self.model.sample_neg_prompt
            if self._prompt_text_cache.get(cache_key) != (args.prompt, effective_negative):
                cached_context = None
            if cached_context is None and getattr(self.model.text_encoder, "model", None) is None:
                self._t5_released_for_expert_swap = True
                restore_started = time.perf_counter()
                self._restore_t5_after_expert_swap()
                logging.info("T5 restore completed in %.1fs", time.perf_counter() - restore_started)
            generation_started = time.perf_counter()
            with Image.open(args.image) as image:
                video = self.model.generate(input_prompt=args.prompt, n_prompt=args.negative_prompt,
                    img=image.convert("RGB"), max_area=args.max_area, frame_num=args.frames,
                    sample_solver="euler" if args.lightning else "unipc", sampling_steps=args.steps,
                    guide_scale=(1.0, 1.0) if args.lightning else (3.5, 3.5),
                    seed=args.seed, shift=5.0, offload_model=bool(args.model_dir),
                    encoded_context=cached_context[0] if cached_context else None,
                    encoded_negative_context=cached_context[1] if cached_context else None)
            logging.info("Wan generation (conditioning, expert loads, denoising and VAE) completed in %.1fs", time.perf_counter() - generation_started)
        except torch.cuda.OutOfMemoryError as error:
            self._finish_metrics(args, "cuda_oom", str(error))
            raise_cuda_oom(error)
        except Exception as error:
            self._finish_metrics(args, "error", str(error))
            raise
        if args.memory_telemetry:
            log_cuda_memory("after-generation")
        from wan.utils.utils import save_video
        save_started = time.perf_counter()
        save_video(tensor=video[None], save_file=str(args.output), fps=self.config.sample_fps,
                   nrow=1, normalize=True, value_range=(-1, 1))
        logging.info("Video encoding completed in %.1fs", time.perf_counter() - save_started)
        del video
        if not args.output.is_file() or args.output.stat().st_size == 0:
            raise RuntimeError(f"Video writer did not produce a non-empty file at {args.output}")
        self._finish_metrics(args, "success")
        return args.output


def run_daemon(args: argparse.Namespace) -> int:
    try:
        worker = WanVideoWorker(args, daemon=True)
    except Exception as error:
        logging.exception("Daemon initialization failed")
        response = {
            "status": "error",
            "error": (
                cuda_oom_diagnostics(error)
                if isinstance(error, torch.cuda.OutOfMemoryError)
                else str(error)
            ),
        }
        if isinstance(error, torch.cuda.OutOfMemoryError):
            response.update(error_type="cuda_oom", fatal=True)
        print(json.dumps(response), flush=True)
        sys.stderr.flush()
        return DAEMON_CUDA_OOM_EXIT_CODE if response.get("error_type") else 1
    print("READY", flush=True)
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            task = None
            try:
                task = json.loads(line)
                if not isinstance(task, dict):
                    raise ValueError("Each daemon input line must be a JSON object.")
                request_id = task.get("request_id", task.get("id"))
                action = task.get("action", task.get("op"))
                if action in ("exit", "shutdown", "stop"):
                    response = {"status": "success", "action": "shutdown"}
                    if request_id is not None:
                        response["request_id"] = request_id
                    print(json.dumps(response), flush=True)
                    return 0
                if action == "prepare_prompts":
                    count = worker.prepare_prompts(task.get("prompts", []))
                    response = {"status": "success", "prepared_prompts": count}
                    if request_id is not None:
                        response["request_id"] = request_id
                    print(json.dumps(response), flush=True)
                    continue
                if action is not None:
                    raise ValueError(f"Unsupported daemon action: {action!r}")
                worker.generate(task)
                response = {"status": "success"}
                if request_id is not None:
                    response["request_id"] = request_id
                print(json.dumps(response), flush=True)
            except Exception as error:
                logging.exception("Daemon task failed")
                is_oom = isinstance(error, (WanCudaOOMError, torch.cuda.OutOfMemoryError))
                response = {
                    "status": "error",
                    "error": (
                        str(error) if isinstance(error, WanCudaOOMError)
                        else cuda_oom_diagnostics(error)
                        if is_oom
                        else str(error)
                    ),
                }
                if is_oom:
                    response.update(error_type="cuda_oom", fatal=True)
                if isinstance(task, dict):
                    request_id = task.get("request_id", task.get("id"))
                    if request_id is not None:
                        response["request_id"] = request_id
                print(json.dumps(response), flush=True)
                if is_oom:
                    sys.stderr.write(f"Wan daemon CUDA OOM: {response['error']}\n")
                    sys.stderr.flush()
                    return DAEMON_CUDA_OOM_EXIT_CODE
        return 0
    finally:
        # Keep the VAE, staged expert, and compact prompt contexts until shutdown.
        worker.cleanup()
        sys.stderr.flush()


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.daemon:
        raise SystemExit(run_daemon(args))
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU accelerator before running this script.")
    if not args.image.is_file():
        raise FileNotFoundError(
            f"Input image not found: {args.image}. Upload an image as a Kaggle input and pass --image /kaggle/input/.../your_image.png"
        )
    worker = WanVideoWorker(args)
    try:
        output = worker.generate({
            "input_image": args.image,
            "output_video": args.output,
            "prompt": args.prompt,
            "negative_prompt": args.negative_prompt,
            "frames": args.frames,
            "seed": args.seed,
        })
    finally:
        worker.cleanup()
    print(f"Video saved: {output}")


if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()

