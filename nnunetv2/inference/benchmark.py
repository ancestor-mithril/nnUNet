"""
nnUNetv2_benchmark: times the sliding window inference of one model with several implementations ("variants") on the
same cases and compares their segmentations.

A pruned version of the sequential path of nnUNetv2_predict (-npp 0 -nps 0 --not_on_device):
- no multiprocessing, no cascade (previous stage), single-channel input files only
- results arrays (logits, n_predictions) live on the CPU, as with --not_on_device
- nothing is written to disk except TensorRT engines that are missing (see below)
- every case is preprocessed once, before the variants run. The preprocessing time is printed but not part of the
  variant timings, which cover: padding, sliding window prediction (all folds, mirroring), inf check and the argmax to a
  segmentation at the network's resolution (no resampling to the original image)

Variants (see VARIANTS):
- compile                 torch.compile(network), mirroring one flip at a time (the standard USE_TENSOR_RT=0 path)
- compile_channels_last   like compile, weights and input in torch.channels_last_3d; the output is made contiguous
                          (NCDHW) on the GPU before the copy to the CPU, so the CPU accumulation is unchanged
- trt                     TensorRT engine for batch size 1 (the USE_TENSOR_RT=1 path, file from nnUNetTrainer.save_trt)
- compile_mirror          torch.compile of the whole patch step: network + all flips + flip back + average
- compile_batched_mirror  torch.compile(network), all flips of a patch in one batch of 1 + n_flips
- trt_batched_mirror      TensorRT engine for batch size 1 + n_flips, all flips of a patch in one batch
- compile_bs2             like compile, two patches per step
- compile_mirror_bs2      like compile_mirror, two patches per step
- trt_bs2                 TensorRT engine for batch size 2, two patches per step
- compile_overlap         like compile, CPU work overlapped with the GPU (see sliding_window_logits_overlap)
- trt_overlap             like trt, CPU work overlapped with the GPU
- compile_mirror_overlap  like compile_mirror, CPU work overlapped with the GPU
- compile_channels_last_overlap  channels_last_3d + overlap: what nnUNetv2_predict_fast does
- eager                   the network without any compilation (not run by default)

The segmentation of every variant is compared with the one of the first variant that succeeded (the reference).

TensorRT engines: fold_X/compiled_model_trt.ep (batch size 1, written by nnUNetTrainer.save_trt) and
fold_X/compiled_model_trt_bs{N}.ep for other batch sizes. Missing engines are compiled once, like save_trt does, and
saved next to the checkpoint so later runs only load them.

Environment variables read: USE_HALF (fp16 network for the torch variants, otherwise autocast; TensorRT is always fp16),
USE_GAUSSIAN, value_scaling_factor, IGNORE_INF (same meaning as in nnUNetv2_predict). USE_TENSOR_RT and nnUNet_compile
are ignored: the variants decide.
"""
import argparse
import contextlib
import gc
import itertools
import os
import platform
import sys
import time
import traceback
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# imported first: it patches torch.jit.interface, which some dependencies need
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor, is_file_writable
from acvl_utils.cropping_and_padding.padding import pad_nd_image
from batchgenerators.utilities.file_and_folder_operations import join, isfile, isdir

from nnunetv2.configuration import default_num_processes
from nnunetv2.inference.sliding_window_prediction import compute_gaussian
from nnunetv2.preprocessing.preprocessors.default_preprocessor import skip_seg_kwargs
from nnunetv2.utilities.file_path_utilities import get_output_folder
from nnunetv2.utilities.helpers import empty_cache, set_default_inductor_cache_dir
from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels

MASK_DIFF_TOLERANCE = 0.001  # fraction of voxels whose class may change before a variant is flagged
CUDAGRAPH_COMPILE_MODES = ('reduce-overhead', 'max-autotune')


def log(*args):
    print(*args, flush=True)


def log_header(text: str):
    log('')
    log('=' * 100)
    log(text)
    log('=' * 100)


@dataclass(frozen=True)
class Variant:
    name: str
    backend: str  # 'eager', 'compile' or 'trt'
    compile_scope: str  # 'network': only the network is compiled, 'step': network + mirroring is compiled
    batched_mirror: bool  # all flips of a patch in one batch instead of one forward pass per flip
    patches_per_step: int
    idea: str
    overlap: bool = False  # pinned buffers, async copies, CPU accumulation of patch i while the GPU runs patch i + 1
    channels_last: bool = False  # weights and input in torch.channels_last_3d (channels_last for 2d)

    def network_batch_size(self, num_flips: int) -> int:
        return self.patches_per_step * ((1 + num_flips) if self.batched_mirror else 1)


VARIANTS: Dict[str, Variant] = {v.name: v for v in [
    Variant('compile', 'compile', 'network', False, 1, 'idea 1: standard version (USE_TENSOR_RT=0)'),
    Variant('compile_channels_last', 'compile', 'network', False, 1,
            'idea 6: standard version + torch.channels_last_3d', channels_last=True),
    Variant('trt', 'trt', 'network', False, 1, 'idea 1: TensorRT (USE_TENSOR_RT=1)'),
    Variant('compile_mirror', 'compile', 'step', False, 1, 'idea 2: compile network + mirroring'),
    Variant('compile_batched_mirror', 'compile', 'network', True, 1, 'idea 3: flips batched, torch.compile'),
    Variant('trt_batched_mirror', 'trt', 'network', True, 1, 'idea 3: flips batched, TensorRT'),
    Variant('compile_bs2', 'compile', 'network', False, 2, 'idea 4: 2 patches per step, torch.compile'),
    Variant('compile_mirror_bs2', 'compile', 'step', False, 2, 'idea 4: 2 patches per step, compiled mirroring'),
    Variant('trt_bs2', 'trt', 'network', False, 2, 'idea 4: 2 patches per step, TensorRT'),
    Variant('compile_overlap', 'compile', 'network', False, 1, 'idea 5: CPU/GPU overlap, torch.compile', True),
    Variant('trt_overlap', 'trt', 'network', False, 1, 'idea 5: CPU/GPU overlap, TensorRT', True),
    Variant('compile_mirror_overlap', 'compile', 'step', False, 1, 'idea 5: CPU/GPU overlap, compiled mirroring',
            True),
    Variant('compile_channels_last_overlap', 'compile', 'network', False, 1,
            'channels_last_3d + CPU/GPU overlap (= nnUNetv2_predict_fast)', True, channels_last=True),
    Variant('eager', 'eager', 'network', False, 1, 'reference: no compilation'),
]}
# the other variants can still be run with --variants
DEFAULT_VARIANTS = ['compile', 'compile_channels_last', 'compile_overlap', 'compile_channels_last_overlap',
                    'trt', 'trt_bs2']


@contextlib.contextmanager
def temporary_env(**values: str):
    old = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def raise_dynamo_cache_limits(limit: int = 64):
    # the same code objects (network forward, mirroring functions) are compiled for several folds and variants
    try:
        import torch._dynamo.config as dynamo_config
        for name in ('cache_size_limit', 'recompile_limit'):
            if hasattr(dynamo_config, name):
                setattr(dynamo_config, name, max(getattr(dynamo_config, name), limit))
    except Exception as e:  # not fatal, only more recompilation warnings
        log(f'WARNING: could not raise the torch._dynamo cache limit: {e!r}')


def reset_compilation_state():
    try:
        torch._dynamo.reset()
    except Exception as e:
        log(f'WARNING: torch._dynamo.reset() failed: {e!r}')


def free_device_memory(device: torch.device):
    gc.collect()
    empty_cache(device)


def mirror_axes_combinations(allowed_mirroring_axes: Optional[Sequence[int]]) -> List[Tuple[int, ...]]:
    """Flip axes of a (batch, channel, *spatial) tensor, in the order nnUNetPredictor uses."""
    if not allowed_mirroring_axes:
        return []
    axes = [a + 2 for a in allowed_mirroring_axes]
    return [c for i in range(len(axes)) for c in itertools.combinations(axes, i + 1)]


def mirror_sequential(network: Callable, x: torch.Tensor, combos: List[Tuple[int, ...]]) -> torch.Tensor:
    """As nnUNetPredictor._internal_maybe_mirror_and_predict: one forward pass per flip. x: (b, c, *patch)."""
    prediction = network(x)
    for axes in combos:
        prediction += torch.flip(network(torch.flip(x, axes)), axes)
    if combos:
        prediction /= (len(combos) + 1)
    return prediction


def mirror_batched(network: Callable, x: torch.Tensor, combos: List[Tuple[int, ...]]) -> torch.Tensor:
    """All flips in one forward pass of batch size b * (1 + len(combos)). x: (b, c, *patch)."""
    b = x.shape[0]
    out = network(torch.cat([x] + [torch.flip(x, axes) for axes in combos], 0))
    prediction = out[:b]
    for i, axes in enumerate(combos, start=1):
        prediction += torch.flip(out[i * b:(i + 1) * b], axes)
    if combos:
        prediction /= (len(combos) + 1)
    return prediction


def trt_engine_path(fold_dir: str, batch_size: int) -> str:
    # batch size 1 is the file nnUNetTrainer.save_trt writes
    return join(fold_dir, 'compiled_model_trt.ep' if batch_size == 1 else f'compiled_model_trt_bs{batch_size}.ep')


def compile_trt_engine(base_network: torch.nn.Module, path: str, input_shape: Tuple[int, ...],
                       device: torch.device):
    """Same settings as nnUNetTrainer.save_trt, for any batch size. Returns the module if it could not be saved."""
    import torch_tensorrt
    dtype = torch.float16
    network = deepcopy(base_network).to(device=device, dtype=dtype).eval()
    example_inputs = [torch.randn(input_shape, dtype=dtype, device=device)]
    if is_file_writable(path):
        log(f'  torch.export of the network for input shape {input_shape} ...')
        exported_program = torch.export.export(network, tuple(example_inputs))
        partial_path = path[:-len('.ep')] + '.partial.ep'  # an interrupted compilation leaves no broken engine behind
        log(f'  TensorRT compilation (optimization_level=5), this takes a while ...')
        torch_tensorrt.compile_and_save(
            exported_program,
            partial_path,
            arg_inputs=example_inputs,
            enabled_precisions={dtype},
            optimization_level=5,
            require_full_compilation=True,
            immutable_weights=True,
        )
        os.replace(partial_path, path)
        log(f'  saved TensorRT engine to {path}')
        del network, exported_program
        return None
    log(f'  WARNING: {path} is not writable. Compiling in memory only, it will be compiled again in the next run')
    module = torch_tensorrt.compile(
        network,
        ir='dynamo',
        inputs=[torch_tensorrt.Input(shape=input_shape, dtype=dtype)],
        enabled_precisions={dtype},
        optimization_level=5,
        require_full_compilation=True,
        immutable_weights=True,
    )
    return module


def get_trt_module(base_network: torch.nn.Module, fold_dir: str, batch_size: int, num_input_channels: int,
                   patch_size: Sequence[int], device: torch.device):
    import torch_tensorrt
    path = trt_engine_path(fold_dir, batch_size)
    input_shape = (batch_size, num_input_channels, *patch_size)
    if not isfile(path):
        log(f'  TensorRT engine for batch size {batch_size} not found: {path}')
        t0 = time.perf_counter()
        module = compile_trt_engine(base_network, path, input_shape, device)
        log(f'  TensorRT compilation took {time.perf_counter() - t0:.1f} s')
        free_device_memory(device)
        if module is not None:
            return module
    log(f'  loading TensorRT engine {path} (expected input shape {input_shape}, fp16)')
    t0 = time.perf_counter()
    module = torch_tensorrt.load(path).module()
    module = module.to(device=device, dtype=torch.float16)  # as nnUNetPredictor does after load_trt
    log(f'  loaded in {time.perf_counter() - t0:.1f} s ({type(module).__name__})')
    return module


@dataclass
class BuiltVariant:
    step_fns: List[Callable[[torch.Tensor], torch.Tensor]]  # one per fold, (b, c, *patch) -> (b, k, *patch)
    input_half: bool
    use_autocast: bool
    network_batch_size: int


def build_variant(variant: Variant, base_networks: List[torch.nn.Module], fold_dirs: List[str],
                  combos: List[Tuple[int, ...]], use_half: bool, num_input_channels: int,
                  patch_size: Sequence[int], device: torch.device, compile_mode: str) -> BuiltVariant:
    bs = variant.network_batch_size(len(combos))
    mirror_fn = mirror_batched if variant.batched_mirror else mirror_sequential
    input_half = use_half or variant.backend == 'trt'
    use_autocast = not input_half
    if variant.backend in ('compile',):
        set_default_inductor_cache_dir()
    memory_format = None
    if variant.channels_last:
        if variant.backend == 'trt':
            raise ValueError('channels_last is not supported for TensorRT variants (TensorRT picks its own layout)')
        memory_format = torch.channels_last_3d if len(patch_size) == 3 else torch.channels_last
        log(f'  memory format: {memory_format}')

    step_fns = []
    for fold_index, (base_network, fold_dir) in enumerate(zip(base_networks, fold_dirs)):
        log(f'  fold {fold_index + 1}/{len(base_networks)}: {fold_dir}')
        if variant.backend == 'trt':
            network = get_trt_module(base_network, fold_dir, bs, num_input_channels, patch_size, device)
        else:
            network = deepcopy(base_network).to(device=device, dtype=torch.float16 if use_half else torch.float32)
            network.eval()
            if memory_format is not None:
                network = network.to(memory_format=memory_format)  # before compiling: the graph sees this layout
            if variant.backend == 'compile' and variant.compile_scope == 'network':
                network = torch.compile(network, dynamic=False)

        if memory_format is None:
            def step(x, _network=network):
                return mirror_fn(_network, x, combos)
        else:
            def step(x, _network=network):
                out = mirror_fn(_network, x.contiguous(memory_format=memory_format), combos)
                # back to NCDHW on the GPU: the strided copy to the CPU and the CPU accumulation would be slower
                return out.contiguous()

        if variant.backend == 'compile' and variant.compile_scope == 'step':
            compiled = torch.compile(step, dynamic=False, mode=None if compile_mode == 'default' else compile_mode)
            if compile_mode in CUDAGRAPH_COMPILE_MODES and hasattr(torch.compiler, 'cudagraph_mark_step_begin'):
                def step(x, _compiled=compiled):
                    torch.compiler.cudagraph_mark_step_begin()
                    return _compiled(x)
            else:
                step = compiled
        step_fns.append(step)
    return BuiltVariant(step_fns, input_half, use_autocast, bs)


def autocast_context(enabled: bool):
    return torch.autocast('cuda', dtype=torch.float16) if enabled else contextlib.nullcontext()


def warmup(built: BuiltVariant, variant: Variant, num_input_channels: int, patch_size: Sequence[int],
           device: torch.device, n_calls: int = 3) -> Tuple[float, float]:
    """Runs every step function on random patches so that compilation is not timed. Returns (first call, total) s."""
    dtype = torch.float16 if built.input_half else torch.float32
    x = torch.randn((variant.patches_per_step, num_input_channels, *patch_size), dtype=dtype, device=device)
    first_call = 0.
    t_total = time.perf_counter()
    for fold_index, step in enumerate(built.step_fns):
        for i in range(n_calls):
            t0 = time.perf_counter()
            with autocast_context(built.use_autocast):
                out = step(x)
            torch.cuda.synchronize(device)
            if i == 0:
                first_call += time.perf_counter() - t0
                log(f'  warm-up fold {fold_index + 1}: first call (includes compilation) '
                    f'{time.perf_counter() - t0:.2f} s, output {tuple(out.shape)} {out.dtype}')
            del out
    del x
    return first_call, time.perf_counter() - t_total


def get_value_scaling_factor(tile_step_size: float) -> float:
    # same as nnUNetPredictor._internal_predict_sliding_window_return_logits
    value_scaling_factor = int(os.getenv("value_scaling_factor", "10"))
    if tile_step_size <= 0.3:
        if value_scaling_factor == 10:
            value_scaling_factor = 2
        else:
            value_scaling_factor /= 5
    return value_scaling_factor


class Breakdown:
    KEYS = ('h2d', 'gpu', 'd2h', 'aggregate', 'other')
    LABELS = {'h2d': 'slice + copy to GPU', 'gpu': 'GPU step (network + mirroring)', 'd2h': 'copy to CPU',
              'aggregate': 'CPU gaussian + accumulation', 'other': 'pad / fp16 cast / fold averaging / inf check / argmax'}

    LABELS_OVERLAP = {'h2d': 'slice into pinned buffer + enqueue copy to GPU',
                      'gpu': 'CPU time launching the GPU step + waiting for its result',
                      'd2h': 'enqueue copy to CPU', 'aggregate': 'CPU gaussian + accumulation (overlaps the GPU)',
                      'gpu_busy': 'GPU time of the steps measured with CUDA events (runs in parallel with the CPU)'}

    def __init__(self):
        self.t = {k: 0. for k in self.KEYS}
        self.gpu_busy = 0.  # overlap variants only: GPU time of the steps (CUDA events), not part of the wall time

    def add(self, other: 'Breakdown'):
        for k in self.KEYS:
            self.t[k] += other.t[k]
        self.gpu_busy += other.gpu_busy

    def format(self, total: float) -> str:
        total = max(total, 1e-9)
        text = ', '.join(f'{k} {self.t[k]:.2f} s ({100 * self.t[k] / total:.0f}%)' for k in self.KEYS)
        if self.gpu_busy > 0:
            text += f' | gpu_busy {self.gpu_busy:.2f} s ({100 * self.gpu_busy / total:.0f}% of the wall time)'
        return text


def sliding_window_logits(data: torch.Tensor, slicers: list, step_fn: Callable, built: BuiltVariant,
                          patches_per_step: int, num_heads: int, gaussian: torch.Tensor, device: torch.device,
                          breakdown: Breakdown) -> torch.Tensor:
    """Results arrays on the CPU in fp16, as nnUNetPredictor with perform_everything_on_device=False."""
    predicted_logits = torch.zeros((num_heads, *data.shape[1:]), dtype=torch.half)
    n_predictions = torch.zeros(data.shape[1:], dtype=torch.half)
    for start in range(0, len(slicers), patches_per_step):
        group = slicers[start:start + patches_per_step]
        t0 = time.perf_counter()
        patches = [data[sl] for sl in group]
        if patches_per_step == 1:
            x = patches[0].unsqueeze(0)
        else:
            # static shapes (TensorRT, torch.compile): the last step repeats its last patch if the count is odd
            patches += [patches[-1]] * (patches_per_step - len(patches))
            x = torch.stack(patches)
        x = x.to(device, non_blocking=True)
        t1 = time.perf_counter()
        with autocast_context(built.use_autocast):
            out = step_fn(x)
        torch.cuda.synchronize(device)
        t2 = time.perf_counter()
        out = out.to('cpu')
        t3 = time.perf_counter()
        for j, sl in enumerate(group):
            prediction = out[j]
            prediction *= gaussian
            predicted_logits[sl] += prediction
            n_predictions[sl[1:]] += gaussian
        del out, x
        t4 = time.perf_counter()
        breakdown.t['h2d'] += t1 - t0
        breakdown.t['gpu'] += t2 - t1
        breakdown.t['d2h'] += t3 - t2
        breakdown.t['aggregate'] += t4 - t3
    t0 = time.perf_counter()
    predicted_logits /= n_predictions
    breakdown.t['aggregate'] += time.perf_counter() - t0
    return predicted_logits


def sliding_window_logits_overlap(data: torch.Tensor, slicers: list, step_fn: Callable, built: BuiltVariant,
                                  patches_per_step: int, num_heads: int, gaussian: torch.Tensor, device: torch.device,
                                  breakdown: Breakdown) -> torch.Tensor:
    """
    Same result as sliding_window_logits, but the CPU does not wait for the GPU after every step:
    - the patch is sliced into a pinned buffer and copied with non_blocking=True
    - the step is enqueued, then its output is copied (non_blocking) into a pinned buffer, on the same stream
    - while the GPU runs step i, the CPU accumulates the output of step i - 1 and slices patch i + 1
    Two pinned buffers per direction (double buffering); events tell when a buffer may be reused / read.
    Everything runs on one CUDA stream: the copies are a few MB and take well under a millisecond with pinned memory,
    so overlapping them with the compute as well (more streams) would gain little, and one stream keeps the order of
    step outputs and copies (including CUDA graph output buffers, which the next replay overwrites) trivially safe.
    """
    predicted_logits = torch.zeros((num_heads, *data.shape[1:]), dtype=torch.half)
    n_predictions = torch.zeros(data.shape[1:], dtype=torch.half)
    patch_shape = tuple(data[slicers[0]].shape)  # (c, *patch) for 3d, also right for 2d slicers
    pinned_in = [torch.empty((patches_per_step, *patch_shape), dtype=data.dtype, pin_memory=True) for _ in range(2)]
    pinned_out = [torch.empty((patches_per_step, num_heads, *patch_shape[1:]), dtype=torch.half, pin_memory=True)
                  for _ in range(2)]
    in_copied: List[Optional[torch.cuda.Event]] = [None, None]  # H2D from pinned_in[slot] done
    out_ready: List[Optional[torch.cuda.Event]] = [None, None]  # D2H into pinned_out[slot] done
    step_events: List[Optional[Tuple[torch.cuda.Event, torch.cuda.Event]]] = [None, None]

    def accumulate(slot: int, group: list):
        t0 = time.perf_counter()
        out_ready[slot].synchronize()
        t1 = time.perf_counter()
        start_ev, end_ev = step_events[slot]
        breakdown.gpu_busy += start_ev.elapsed_time(end_ev) / 1000
        for j, sl in enumerate(group):
            prediction = pinned_out[slot][j]
            prediction *= gaussian
            predicted_logits[sl] += prediction
            n_predictions[sl[1:]] += gaussian
        breakdown.t['gpu'] += t1 - t0
        breakdown.t['aggregate'] += time.perf_counter() - t1

    pending = None
    for k, start in enumerate(range(0, len(slicers), patches_per_step)):
        slot = k % 2
        group = slicers[start:start + patches_per_step]
        t0 = time.perf_counter()
        if in_copied[slot] is not None:
            in_copied[slot].synchronize()  # the copy of step k - 2 has read this buffer
        for j in range(patches_per_step):
            # static shapes: an incomplete last step repeats its last patch
            pinned_in[slot][j].copy_(data[group[min(j, len(group) - 1)]])
        x = pinned_in[slot].to(device, non_blocking=True)
        in_copied[slot] = torch.cuda.Event()
        in_copied[slot].record()
        t1 = time.perf_counter()
        start_ev, end_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start_ev.record()
        with autocast_context(built.use_autocast):
            out = step_fn(x)
        end_ev.record()
        step_events[slot] = (start_ev, end_ev)
        t2 = time.perf_counter()
        # pinned_out[slot] was read by accumulate() of step k - 2, which finished in the previous iteration
        if out.dtype != torch.half:  # autocast may return fp32: convert on the GPU, the pinned buffer is fp16
            out = out.half()
        pinned_out[slot].copy_(out, non_blocking=True)
        out_ready[slot] = torch.cuda.Event()
        out_ready[slot].record()
        del out, x
        t3 = time.perf_counter()
        breakdown.t['h2d'] += t1 - t0
        breakdown.t['gpu'] += t2 - t1
        breakdown.t['d2h'] += t3 - t2
        if pending is not None:
            accumulate(*pending)  # the GPU works on step k meanwhile
        pending = (slot, group)
    if pending is not None:
        accumulate(*pending)
    t0 = time.perf_counter()
    predicted_logits /= n_predictions
    breakdown.t['aggregate'] += time.perf_counter() - t0
    return predicted_logits


@dataclass
class Case:
    file: str
    data: torch.Tensor  # preprocessed, (c, *shape)


def predict_case(case: Case, built: BuiltVariant, variant: Variant, predictor: nnUNetPredictor,
                 gaussian: torch.Tensor, device: torch.device, breakdown: Breakdown) -> Tuple[torch.Tensor, int]:
    """Returns the segmentation at the network's resolution and the number of patches."""
    patch_size = predictor.configuration_manager.patch_size
    num_heads = predictor.label_manager.num_segmentation_heads
    t0 = time.perf_counter()
    data = case.data.half() if built.input_half else case.data
    data, slicer_revert_padding = pad_nd_image(data, patch_size, 'constant', {'value': 0}, True, None)
    slicers = predictor._internal_get_sliding_window_slicers(data.shape[1:])
    breakdown.t['other'] += time.perf_counter() - t0

    logits = None
    sliding_window = sliding_window_logits_overlap if variant.overlap else sliding_window_logits
    for step_fn in built.step_fns:
        fold_logits = sliding_window(data, slicers, step_fn, built, variant.patches_per_step, num_heads,
                                            gaussian, device, breakdown)
        if logits is None:
            logits = fold_logits
        else:
            logits += fold_logits
    del data

    t0 = time.perf_counter()
    if len(built.step_fns) > 1:
        logits /= len(built.step_fns)
    if os.getenv("IGNORE_INF", "0") == "0" and not torch.all(torch.isfinite(logits)):
        raise RuntimeError(f'inf/nan in the predicted logits of {case.file}. Reduce value_scaling_factor or check the '
                           f'variant (fp16 overflow?)')
    logits = logits[(slice(None), *slicer_revert_padding[1:])]
    segmentation = predictor.label_manager.convert_logits_to_segmentation(logits)
    if isinstance(segmentation, np.ndarray):
        segmentation = torch.from_numpy(segmentation)
    segmentation = segmentation.to(torch.int16)
    del logits
    breakdown.t['other'] += time.perf_counter() - t0
    return segmentation, len(slicers)


@dataclass
class VariantResult:
    name: str
    status: str = 'not run'
    error: str = ''
    build_s: float = 0.
    first_call_s: float = 0.
    warmup_s: float = 0.
    total_s: float = 0.
    per_case_s: Optional[List[float]] = None
    breakdown: Optional[Breakdown] = None
    n_patches: int = 0
    n_network_steps: int = 0
    max_diff_fraction: Optional[float] = None
    total_diff_fraction: Optional[float] = None
    peak_mem_gb: float = 0.
    network_batch_size: int = 0

    def gpu_step_s(self) -> float:
        """GPU time of the steps: from CUDA events for overlap variants, synchronized wall time otherwise."""
        return self.breakdown.gpu_busy if self.breakdown.gpu_busy > 0 else self.breakdown.t['gpu']


def run_variant(variant: Variant, cases: List[Case], predictor: nnUNetPredictor, base_networks, fold_dirs,
                combos, use_half: bool, num_input_channels: int, device: torch.device, compile_mode: str,
                gaussian: torch.Tensor, reference: Optional[Dict[str, torch.Tensor]]) -> Tuple[VariantResult,
                                                                                         Dict[str, torch.Tensor]]:
    result = VariantResult(variant.name)
    patch_size = predictor.configuration_manager.patch_size
    segmentations: Dict[str, torch.Tensor] = {}
    built = None
    try:
        torch.cuda.reset_peak_memory_stats(device)
        log(f'Building {variant.name} ({variant.idea})')
        log(f'  backend={variant.backend}, compiled={variant.compile_scope if variant.backend == "compile" else "-"}, '
            f'batched_mirror={variant.batched_mirror}, patches_per_step={variant.patches_per_step}, '
            f'overlap={variant.overlap}, channels_last={variant.channels_last}, '
            f'network batch size={variant.network_batch_size(len(combos))}'
            + (f', compile_mode={compile_mode}' if variant.backend == 'compile' and variant.compile_scope == 'step'
               else ''))
        t0 = time.perf_counter()
        built = build_variant(variant, base_networks, fold_dirs, combos, use_half, num_input_channels, patch_size,
                              device, compile_mode)
        result.build_s = time.perf_counter() - t0
        result.network_batch_size = built.network_batch_size
        log(f'  input dtype {"fp16" if built.input_half else "fp32"}, autocast {built.use_autocast}, '
            f'build/load took {result.build_s:.1f} s')

        with torch.inference_mode():
            result.first_call_s, result.warmup_s = warmup(built, variant, num_input_channels, patch_size, device)
            log(f'  warm-up took {result.warmup_s:.1f} s')

            result.breakdown = Breakdown()
            result.per_case_s = []
            diff_voxels, all_voxels, max_fraction = 0, 0, 0.
            torch.cuda.synchronize(device)
            t_all = time.perf_counter()
            for i, case in enumerate(cases):
                case_breakdown = Breakdown()
                t0 = time.perf_counter()
                segmentation, n_patches = predict_case(case, built, variant, predictor, gaussian, device,
                                                       case_breakdown)
                elapsed = time.perf_counter() - t0
                result.per_case_s.append(elapsed)
                result.breakdown.add(case_breakdown)
                result.n_patches += n_patches * len(built.step_fns)
                result.n_network_steps += int(np.ceil(n_patches / variant.patches_per_step)) * len(built.step_fns)
                segmentations[case.file] = segmentation
                diff_text = ''
                if reference is not None and case.file in reference:
                    ref = reference[case.file]
                    if ref.shape != segmentation.shape:
                        raise RuntimeError(f'segmentation shape {tuple(segmentation.shape)} differs from the '
                                           f'reference {tuple(ref.shape)}')
                    n_diff = int((ref != segmentation).sum())
                    fraction = n_diff / segmentation.numel()
                    diff_voxels += n_diff
                    all_voxels += segmentation.numel()
                    max_fraction = max(max_fraction, fraction)
                    flag = 'OK' if fraction < MASK_DIFF_TOLERANCE else 'ABOVE 0.1%'
                    diff_text = f', mask diff vs reference {n_diff} voxels ({100 * fraction:.4f}%, {flag})'
                log(f'  [{i + 1}/{len(cases)}] {os.path.basename(case.file)}: {elapsed:.2f} s, {n_patches} patches'
                    f'{diff_text}')
                log(f'      {case_breakdown.format(elapsed)}')
            # the cases' own times: without the mask comparison and printing between them
            result.total_s = sum(result.per_case_s)
            log(f'  wall time of the case loop (incl. mask comparison): {time.perf_counter() - t_all:.2f} s')
            if reference is not None and all_voxels > 0:
                result.max_diff_fraction = max_fraction
                result.total_diff_fraction = diff_voxels / all_voxels
        result.peak_mem_gb = torch.cuda.max_memory_allocated(device) / 1024 ** 3
        result.status = 'ok'
        log(f'{variant.name}: total {result.total_s:.2f} s for {len(cases)} cases '
            f'({result.total_s / len(cases):.2f} s per case), {result.n_network_steps} steps '
            f'({1000 * result.gpu_step_s() / max(result.n_network_steps, 1):.1f} ms GPU per step), '
            f'peak torch GPU memory {result.peak_mem_gb:.2f} GB')
        log(f'  breakdown: {result.breakdown.format(result.total_s)}')
    except Exception as e:
        result.status = 'FAILED'
        result.error = f'{type(e).__name__}: {e}'.splitlines()[0][:200]
        log(f'{variant.name} FAILED:')
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        segmentations = {}
    finally:
        del built
        reset_compilation_state()
        free_device_memory(device)
    return result, segmentations


def print_summary(results: List[VariantResult], reference_name: Optional[str], n_cases: int):
    log_header('SUMMARY')
    log(f'{n_cases} cases. Times exclude preprocessing, model loading and warm-up. '
        f'Mask differences are relative to {reference_name or "-"} (at network resolution).')
    ok = [r for r in results if r.status == 'ok']
    fastest = min((r.total_s for r in ok), default=None)
    ref_time = next((r.total_s for r in ok if r.name == reference_name), None)
    header = (f'{"variant":<24}{"status":<8}{"bs":>4}{"total s":>10}{"s/case":>9}{"vs ref":>8}{"GPU s":>9}'
              f'{"ms/step":>9}{"d2h s":>8}{"aggr s":>8}{"other s":>9}{"max diff%":>11}{"mem GB":>8}'
              f'{"build s":>9}{"warmup s":>10}')
    log(header)
    log('-' * len(header))
    for r in results:
        if r.status != 'ok':
            log(f'{r.name:<24}{r.status:<8}  {r.error}')
            continue
        b = r.breakdown.t
        vs_ref = f'{ref_time / r.total_s:.2f}x' if ref_time else '-'
        diff = f'{100 * r.max_diff_fraction:.4f}' if r.max_diff_fraction is not None else '-'
        log(f'{r.name:<24}{r.status:<8}{r.network_batch_size:>4}{r.total_s:>10.2f}{r.total_s / n_cases:>9.2f}'
            f'{vs_ref:>8}{r.gpu_step_s():>9.2f}{1000 * r.gpu_step_s() / max(r.n_network_steps, 1):>9.1f}'
            f'{b["d2h"]:>8.2f}'
            f'{b["aggregate"]:>8.2f}{b["other"] + b["h2d"]:>9.2f}{diff:>11}{r.peak_mem_gb:>8.2f}'
            f'{r.build_s:>9.1f}{r.warmup_s:>10.1f}')
    log('-' * len(header))
    log('bs: network batch size. vs ref: speedup of the total time relative to the reference. GPU s: time in the '
        'GPU step (network + mirroring); synchronized wall time, for *_overlap variants the GPU time from CUDA '
        'events, which runs in parallel with the CPU columns. ms/step: GPU time per network step (a step holds '
        'patches_per_step patches). d2h s / aggr s / other s: CPU wall time; for *_overlap variants d2h is only the '
        'enqueueing and aggr overlaps the GPU. other s: slicing + copy to GPU + padding + dtype + inf check + argmax. '
        'max diff%: largest per-case fraction of voxels whose class differs from the reference. mem GB: peak of '
        'the torch allocator (TensorRT workspace is not included).')
    if fastest is not None:
        best = next(r for r in ok if r.total_s == fastest)
        log(f'Fastest: {best.name} with {best.total_s:.2f} s')
    flagged = [r.name for r in ok if r.max_diff_fraction is not None and r.max_diff_fraction >= MASK_DIFF_TOLERANCE]
    if flagged:
        log(f'WARNING: mask differences of at least {100 * MASK_DIFF_TOLERANCE}% in a case: {", ".join(flagged)}')


def print_environment(device: torch.device, use_half: bool):
    log_header('ENVIRONMENT')
    log(f'python {platform.python_version()}, torch {torch.__version__}, CUDA {torch.version.cuda}, '
        f'cuDNN {torch.backends.cudnn.version()}')
    try:
        import torch_tensorrt
        log(f'torch_tensorrt {torch_tensorrt.__version__}')
    except Exception as e:
        log(f'torch_tensorrt not importable ({e!r}): the trt variants will fail')
    props = torch.cuda.get_device_properties(device)
    log(f'GPU: {props.name}, {props.total_memory / 1024 ** 3:.1f} GB, compute capability {props.major}.{props.minor}')
    log(f'CPU threads for torch: {torch.get_num_threads()} (default_num_processes={default_num_processes})')
    log(f'USE_HALF={os.getenv("USE_HALF", "0")} -> torch variants run {"fp16" if use_half else "fp32 + autocast"}. '
        f'TensorRT variants always run fp16.')
    for name in ('USE_TENSOR_RT', 'nnUNet_compile'):
        if name in os.environ:
            log(f'{name}={os.environ[name]} is ignored, the variants decide')
    for name in ('USE_GAUSSIAN', 'value_scaling_factor', 'IGNORE_INF', 'CUDA_VISIBLE_DEVICES', 'nnUNet_results'):
        log(f'{name}={os.environ.get(name, "<unset>")}')
    log(f'cudnn.benchmark={torch.backends.cudnn.benchmark}')


def preprocess_cases(files: List[str], predictor: nnUNetPredictor) -> List[Case]:
    log_header('PREPROCESSING (once, not part of the variant timings)')
    preprocessor = predictor.configuration_manager.preprocessor_class(verbose=False)
    cases = []
    t_all = time.perf_counter()
    for i, f in enumerate(files):
        t0 = time.perf_counter()
        data, _, properties = preprocessor.run_case([f], None, predictor.plans_manager,
                                                    predictor.configuration_manager, predictor.dataset_json,
                                                    **skip_seg_kwargs(preprocessor.run_case))
        data = torch.from_numpy(data)
        cases.append(Case(f, data))
        log(f'[{i + 1}/{len(files)}] {os.path.basename(f)}: {time.perf_counter() - t0:.2f} s, original shape '
            f'{tuple(properties["shape_before_cropping"])}, preprocessed {tuple(data.shape)} {data.dtype}')
    log(f'Preprocessing took {time.perf_counter() - t_all:.2f} s in total')
    return cases


def load_model(model_folder: str, folds, checkpoint_name: str, device: torch.device, step_size: float,
               use_mirroring: bool) -> Tuple[nnUNetPredictor, List[torch.nn.Module]]:
    predictor = nnUNetPredictor(tile_step_size=step_size, use_gaussian=True, use_mirroring=use_mirroring,
                                perform_everything_on_device=False, device=device, verbose=False,
                                verbose_preprocessing=False, allow_tqdm=False)
    # plain fp32 networks: every variant converts / compiles its own copy
    with temporary_env(USE_TENSOR_RT='0', USE_HALF='0', nnUNet_compile='0'):
        predictor.initialize_from_trained_model_folder(model_folder, folds, checkpoint_name)
    base_networks = [n.cpu().eval() for n in predictor.networks]
    predictor.networks = []
    predictor.network = None
    free_device_memory(device)
    return predictor, base_networks


def benchmark_entry_point():
    parser = argparse.ArgumentParser(
        description='Benchmark implementations of the sliding window inference of a trained nnU-Net model on a list '
                    'of single-channel images. Nothing is saved except missing TensorRT engines.')
    parser.add_argument('-i', nargs='+', action='extend', required=True, metavar='FILE',
                        help='Input image files (one file per case, single channel). Either -i a b c or -i a -i b.')
    parser.add_argument('-d', type=str, required=True, help='Dataset name or id')
    parser.add_argument('-p', type=str, default='nnUNetPlans', help='Plans identifier. Default: nnUNetPlans')
    parser.add_argument('-tr', type=str, default='nnUNetTrainer', help='Trainer class. Default: nnUNetTrainer')
    parser.add_argument('-c', type=str, required=True, help='Configuration, e.g. 3d_fullres')
    parser.add_argument('-f', nargs='+', type=str, default=(0, 1, 2, 3, 4),
                        help='Folds. Several folds are ensembled as in nnUNetv2_predict. Default: 0 1 2 3 4')
    parser.add_argument('-step_size', type=float, default=0.5, help='Sliding window step size. Default: 0.5')
    parser.add_argument('-chk', type=str, default='checkpoint_final.safetensors',
                        help='Checkpoint name. Default: checkpoint_final.safetensors (.pth is used if missing)')
    parser.add_argument('--variants', nargs='+', default=DEFAULT_VARIANTS, choices=list(VARIANTS.keys()),
                        help=f'Variants to run, in this order. The first one that succeeds is the reference for the '
                             f'mask comparison. Default: {" ".join(DEFAULT_VARIANTS)}')
    parser.add_argument('--compile_mode', type=str, default='default',
                        choices=['default', 'reduce-overhead', 'max-autotune', 'max-autotune-no-cudagraphs'],
                        help='torch.compile mode of the variants that compile the whole step (compile_mirror*). '
                             'reduce-overhead / max-autotune use CUDA graphs. Default: default')
    parser.add_argument('--disable_tta', action='store_true', help='No mirroring')
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('nnUNetv2_benchmark needs a CUDA GPU')
    if not 0 < args.step_size <= 1:
        raise ValueError(f'-step_size must be in (0, 1], got {args.step_size}')
    device = torch.device('cuda')
    raise_dynamo_cache_limits()

    files = [os.path.abspath(f) for f in args.i]
    log(f'Running with {len(files)} files:')
    for f in files:
        log(f'  {f}')
    missing = [f for f in files if not isfile(f)]
    if missing:
        raise FileNotFoundError(f'Input files not found: {missing}')
    if len(set(files)) != len(files):
        raise ValueError('The same input file was given more than once')

    folds = [f if f == 'all' else int(f) for f in args.f]
    model_folder = get_output_folder(args.d, args.tr, args.p, args.c)
    if not isdir(model_folder):
        raise FileNotFoundError(f'Model folder not found: {model_folder}')
    fold_dirs = [join(model_folder, f'fold_{f}') for f in folds]
    use_half = os.getenv('USE_HALF', '0') == '1'

    print_environment(device, use_half)

    log_header('MODEL')
    log(f'model folder: {model_folder}')
    log(f'folds: {folds}, checkpoint: {args.chk}')
    t0 = time.perf_counter()
    predictor, base_networks = load_model(model_folder, folds, args.chk, device, args.step_size,
                                          not args.disable_tta)
    log(f'loaded {len(base_networks)} network(s) in {time.perf_counter() - t0:.1f} s: '
        f'{type(base_networks[0]).__name__}, '
        f'{sum(p.numel() for p in base_networks[0].parameters()) / 1e6:.1f} M parameters')
    if predictor.configuration_manager.previous_stage_name is not None:
        raise RuntimeError(f'{args.c} is a cascade stage (previous stage '
                           f'{predictor.configuration_manager.previous_stage_name}). Not supported by the benchmark.')
    num_input_channels = determine_num_input_channels(predictor.plans_manager, predictor.configuration_manager,
                                                      predictor.dataset_json)
    if num_input_channels != 1:
        raise RuntimeError(f'The dataset has {num_input_channels} input channels. The benchmark supports single-'
                           f'channel inputs only (one file per case).')
    file_ending = predictor.dataset_json['file_ending']
    for f in files:
        if not f.endswith(file_ending):
            log(f'WARNING: {f} does not end with the dataset file ending {file_ending}')
    patch_size = tuple(predictor.configuration_manager.patch_size)
    combos = mirror_axes_combinations(predictor.allowed_mirroring_axes if not args.disable_tta else None)
    log(f'patch size {patch_size}, step size {args.step_size}, '
        f'{predictor.label_manager.num_segmentation_heads} output channels, '
        f'regions: {predictor.label_manager.has_regions}')
    log(f'mirroring axes {predictor.allowed_mirroring_axes if not args.disable_tta else None} -> {len(combos)} flips '
        f'per patch ({len(combos) + 1} forward passes per patch): {combos}')

    cases = preprocess_cases(files, predictor)

    value_scaling_factor = get_value_scaling_factor(args.step_size)
    gaussian = compute_gaussian(patch_size, sigma_scale=1. / 8, value_scaling_factor=value_scaling_factor,
                                device=torch.device('cpu'))
    log(f'importance map: value_scaling_factor {value_scaling_factor}, {gaussian.dtype} on CPU')

    # as nnUNetPredictor.predict_logits_from_preprocessed_data
    n_threads = torch.get_num_threads()
    torch.set_num_threads(min(default_num_processes, n_threads))
    log(f'torch CPU threads during inference: {torch.get_num_threads()}')
    log('Timing breakdown keys: ' + '; '.join(f'{k} = {v}' for k, v in Breakdown.LABELS.items()))
    log('Timing breakdown keys of the *_overlap variants: '
        + '; '.join(f'{k} = {v}' for k, v in {**Breakdown.LABELS, **Breakdown.LABELS_OVERLAP}.items()))

    results: List[VariantResult] = []
    reference: Optional[Dict[str, torch.Tensor]] = None
    reference_name: Optional[str] = None
    for k, name in enumerate(args.variants):
        log_header(f'VARIANT {k + 1}/{len(args.variants)}: {name}')
        result, segmentations = run_variant(VARIANTS[name], cases, predictor, base_networks, fold_dirs, combos,
                                            use_half, num_input_channels, device, args.compile_mode, gaussian,
                                            reference)
        results.append(result)
        if result.status == 'ok' and reference is None:
            reference, reference_name = segmentations, name
            log(f'{name} is the reference for the mask comparison')
        del segmentations

    torch.set_num_threads(n_threads)
    print_summary(results, reference_name, len(cases))


if __name__ == '__main__':
    benchmark_entry_point()
