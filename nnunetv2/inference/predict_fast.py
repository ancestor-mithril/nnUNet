"""
nnUNetv2_predict_fast: the sequential nnUNetv2_predict (-npp 0 -nps 0 --not_on_device), pruned and with the
configuration that was fastest in nnUNetv2_benchmark:
- torch.compile of the network
- weights and input patches in torch.channels_last_3d (channels_last for 2d configurations)
- CPU/GPU overlap: patches go through pinned buffers with asynchronous copies, and the CPU adds the output of patch i
  to the logits while the GPU computes patch i + 1

Pruned compared to nnUNetv2_predict: no worker processes, no cascade (previous stage), no probabilities (.npz), no
TensorRT. The logits are summed on the CPU in fp16, as with --not_on_device. Several folds are ensembled with one
compiled network whose weights are swapped per fold (no recompilation).

Same arguments as nnUNetv2_predict, -npp and -nps default to 0 (other values are ignored). Environment variables:
USE_HALF=1 runs the network in fp16 (otherwise fp32 with autocast), USE_GAUSSIAN / value_scaling_factor / IGNORE_INF as
in nnUNetv2_predict. USE_TENSOR_RT and nnUNet_compile are ignored.
On the CPU (-device cpu) it runs the network in fp32 without compile, channels_last and overlap.
"""
import argparse
import contextlib
import itertools
import multiprocessing
import os
import time
from typing import List, Optional, Sequence, Tuple

import torch

# imported first: it patches torch.jit.interface, which some dependencies need
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from acvl_utils.cropping_and_padding.padding import pad_nd_image
from batchgenerators.utilities.file_and_folder_operations import join, maybe_mkdir_p, save_json
from tqdm import tqdm

from nnunetv2.configuration import default_num_processes
from nnunetv2.inference.export_prediction import export_prediction_from_logits
from nnunetv2.inference.sliding_window_prediction import compute_gaussian
from nnunetv2.preprocessing.preprocessors.default_preprocessor import skip_seg_kwargs
from nnunetv2.utilities.channels_last import compile_options
from nnunetv2.utilities.file_path_utilities import get_output_folder
from nnunetv2.utilities.helpers import compile_available, empty_cache, set_default_inductor_cache_dir
from nnunetv2.utilities.logging import perf_logger


def log(*args):
    print(*args, flush=True)


def mirror_axes_combinations(allowed_mirroring_axes: Optional[Sequence[int]]) -> List[Tuple[int, ...]]:
    """Flip axes of a (batch, channel, *spatial) tensor, in the order nnUNetPredictor uses."""
    if not allowed_mirroring_axes:
        return []
    axes = [a + 2 for a in allowed_mirroring_axes]
    return [c for i in range(len(axes)) for c in itertools.combinations(axes, i + 1)]


def value_scaling_factor_for(tile_step_size: float) -> float:
    # same as nnUNetPredictor._internal_predict_sliding_window_return_logits
    value_scaling_factor = int(os.getenv("value_scaling_factor", "10"))
    if tile_step_size <= 0.3:
        value_scaling_factor = 2 if value_scaling_factor == 10 else value_scaling_factor / 5
    return value_scaling_factor


class FastPredictor:
    def __init__(self, model_folder: str, folds, checkpoint_name: str, device: torch.device, tile_step_size: float,
                 use_mirroring: bool, use_half: bool, allow_tqdm: bool):
        self.device = device
        self.tile_step_size = tile_step_size
        self.allow_tqdm = allow_tqdm
        self.on_cuda = device.type == 'cuda'
        self.dtype = torch.float16 if (use_half and self.on_cuda) else torch.float32
        self.use_autocast = self.on_cuda and self.dtype == torch.float32

        # nnUNetPredictor loads plans, dataset.json, checkpoints and builds the network. Plain fp32 networks here:
        # dtype, memory format and compilation are decided below
        self.predictor = nnUNetPredictor(tile_step_size=tile_step_size, use_gaussian=True,
                                         use_mirroring=use_mirroring, perform_everything_on_device=False,
                                         device=device, verbose=False, verbose_preprocessing=False, allow_tqdm=False)
        saved_env = {k: os.environ.get(k) for k in ('USE_TENSOR_RT', 'USE_HALF', 'nnUNet_compile')}
        os.environ.update(USE_TENSOR_RT='0', USE_HALF='0', nnUNet_compile='0')
        try:
            self.predictor.initialize_from_trained_model_folder(model_folder, folds, checkpoint_name)
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        p = self.predictor
        if p.configuration_manager.previous_stage_name is not None:
            raise RuntimeError(f'This configuration is a cascade stage (previous stage '
                               f'{p.configuration_manager.previous_stage_name}). Use nnUNetv2_predict for cascades.')
        self.plans_manager, self.configuration_manager = p.plans_manager, p.configuration_manager
        self.dataset_json, self.label_manager = p.dataset_json, p.label_manager
        self.patch_size = tuple(self.configuration_manager.patch_size)
        self.num_heads = self.label_manager.num_segmentation_heads
        self.combos = mirror_axes_combinations(p.allowed_mirroring_axes if use_mirroring else None)

        networks = p.networks
        p.networks, p.network = [], None
        # one network on the device; with several folds the weights of each fold wait on the CPU (pinned, in the
        # network's dtype) and are copied into it when the fold is needed
        self.fold_weights = None
        if len(networks) > 1:
            self.fold_weights = []
            for n in networks:
                sd = {}
                for k, v in n.state_dict().items():
                    v = v.detach().to('cpu', dtype=self.dtype if v.is_floating_point() else v.dtype, copy=True)
                    sd[k] = v.pin_memory() if self.on_cuda else v
                self.fold_weights.append(sd)
        module = networks[0].to(device=device, dtype=self.dtype).eval()
        del networks
        self.loaded_fold = 0

        self.memory_format = None
        if self.on_cuda:
            self.memory_format = torch.channels_last_3d if len(self.patch_size) == 3 else torch.channels_last
            module = module.to(memory_format=self.memory_format)  # before compiling: the graph sees this layout
        self.module = module
        self.network = module
        if self.on_cuda:
            available, why = compile_available(device)
            if available:
                set_default_inductor_cache_dir()
                # the predictor may have converted the U-Net with convert_to_channels_last already
                self.network = torch.compile(module, dynamic=False, options=compile_options(module))
            else:
                log(f'WARNING: torch.compile is not available ({why}). Running without it, which is slower')
        compiled = self.network is not self.module

        self.gaussian = compute_gaussian(self.patch_size, sigma_scale=1. / 8,
                                         value_scaling_factor=value_scaling_factor_for(tile_step_size),
                                         device=torch.device('cpu'))
        self._pinned = None  # (key, pinned_in, pinned_out), allocated for the first patch
        n_folds = len(self.fold_weights) if self.fold_weights is not None else 1
        log(f'predict_fast: device {device}, {"fp16" if self.dtype == torch.float16 else "fp32"}'
            f'{" + autocast" if self.use_autocast else ""}, torch.compile {compiled}, '
            f'memory format {self.memory_format}, CPU/GPU overlap {self.on_cuda}, {n_folds} fold(s), '
            f'patch size {self.patch_size}, step size {tile_step_size}, '
            f'{len(self.combos) + 1} forward passes per patch (mirroring axes '
            f'{p.allowed_mirroring_axes if use_mirroring else None})')

    def _load_fold(self, fold_index: int):
        if self.fold_weights is None or fold_index == self.loaded_fold:
            return
        # in-place copies into the parameters: layout (channels_last) and compiled graph stay valid
        self.module.load_state_dict(self.fold_weights[fold_index])
        self.loaded_fold = fold_index

    def _step(self, x: torch.Tensor) -> torch.Tensor:
        """One patch with mirroring. x: (1, c, *patch) on the device, returns (1, heads, *patch) contiguous."""
        if self.memory_format is not None:
            x = x.contiguous(memory_format=self.memory_format)
        with torch.autocast('cuda', dtype=torch.float16) if self.use_autocast else contextlib.nullcontext():
            prediction = self.network(x)
            for axes in self.combos:
                prediction += torch.flip(self.network(torch.flip(x, axes)), axes)
        if self.combos:
            prediction /= (len(self.combos) + 1)
        # back to NCDHW on the GPU: the copy to the CPU and the CPU accumulation need the plain layout
        return prediction.contiguous()

    def _log_step(self, step: int, n: int, t_start: float):
        """Every 10 patches when the progress bar is off (PERF_LOGGER=1), as nnUNetPredictor does."""
        if not self.allow_tqdm and (step % 10 == 0 or step == n):
            elapsed = time.perf_counter() - t_start
            perf_logger.info(f"Step {step}/{n}, {elapsed:.1f} s, {1000 * elapsed / step:.0f} ms per patch")

    def _pinned_buffers(self, patch_shape: Tuple[int, ...], dtype: torch.dtype):
        key = (patch_shape, dtype)
        if self._pinned is None or self._pinned[0] != key:
            pinned_in = [torch.empty((1, *patch_shape), dtype=dtype, pin_memory=True) for _ in range(2)]
            pinned_out = [torch.empty((self.num_heads, *patch_shape[1:]), dtype=torch.half, pin_memory=True)
                          for _ in range(2)]
            self._pinned = (key, pinned_in, pinned_out)
        return self._pinned[1], self._pinned[2]

    def _sliding_window_overlap(self, data: torch.Tensor, slicers: list) -> torch.Tensor:
        """
        Double buffering on one CUDA stream: while the GPU runs patch k, the CPU adds the output of patch k - 1 and
        fills the input buffer of patch k + 1. Events tell when a pinned buffer was read (input) or written (output).
        """
        logits = torch.zeros((self.num_heads, *data.shape[1:]), dtype=torch.half)
        n_predictions = torch.zeros(data.shape[1:], dtype=torch.half)
        pinned_in, pinned_out = self._pinned_buffers(tuple(data[slicers[0]].shape), data.dtype)
        in_copied: List[Optional[torch.cuda.Event]] = [None, None]
        out_ready: List[Optional[torch.cuda.Event]] = [None, None]

        def accumulate(slot: int, sl):
            out_ready[slot].synchronize()
            prediction = pinned_out[slot]
            prediction *= self.gaussian
            logits[sl] += prediction
            n_predictions[sl[1:]] += self.gaussian

        pending = None
        t_start = time.perf_counter()
        for k, sl in enumerate(tqdm(slicers, disable=not self.allow_tqdm)):
            slot = k % 2
            if in_copied[slot] is not None:
                in_copied[slot].synchronize()  # the copy of patch k - 2 has read this buffer
            pinned_in[slot][0].copy_(data[sl])
            x = pinned_in[slot].to(self.device, non_blocking=True)
            in_copied[slot] = torch.cuda.Event()
            in_copied[slot].record()
            out = self._step(x)[0]
            if out.dtype != torch.half:
                out = out.half()
            # pinned_out[slot] was read by accumulate() of patch k - 2 in the previous iteration
            pinned_out[slot].copy_(out, non_blocking=True)
            out_ready[slot] = torch.cuda.Event()
            out_ready[slot].record()
            del out, x
            if pending is not None:
                accumulate(*pending)  # waits for patch k - 1, so the time below counts finished patches
                self._log_step(k, len(slicers), t_start)
            pending = (slot, sl)
        if pending is not None:
            accumulate(*pending)
            self._log_step(len(slicers), len(slicers), t_start)
        logits /= n_predictions
        return logits

    def _sliding_window_cpu(self, data: torch.Tensor, slicers: list) -> torch.Tensor:
        logits = torch.zeros((self.num_heads, *data.shape[1:]), dtype=torch.half)
        n_predictions = torch.zeros(data.shape[1:], dtype=torch.half)
        t_start = time.perf_counter()
        for k, sl in enumerate(tqdm(slicers, disable=not self.allow_tqdm)):
            prediction = self._step(data[sl][None])[0].half()
            prediction *= self.gaussian
            logits[sl] += prediction
            n_predictions[sl[1:]] += self.gaussian
            self._log_step(k + 1, len(slicers), t_start)
        logits /= n_predictions
        return logits

    @torch.no_grad()
    def predict_logits(self, data: torch.Tensor) -> torch.Tensor:
        """data: preprocessed (c, *shape) on the CPU. Returns the logits (heads, *shape), fp16 on the CPU."""
        data = data.to(self.dtype)
        data, slicer_revert_padding = pad_nd_image(data, self.patch_size, 'constant', {'value': 0}, True, None)
        slicers = self.predictor._internal_get_sliding_window_slicers(data.shape[1:])
        sliding_window = self._sliding_window_overlap if self.on_cuda else self._sliding_window_cpu
        n_folds = len(self.fold_weights) if self.fold_weights is not None else 1
        log(f'  {len(slicers)} patches, {n_folds} fold(s)')
        logits = None
        for fold_index in range(n_folds):
            self._load_fold(fold_index)
            fold_logits = sliding_window(data, slicers)
            logits = fold_logits if logits is None else logits.add_(fold_logits)
        del data
        if n_folds > 1:
            logits /= n_folds
        if os.getenv("IGNORE_INF", "0") == "0" and not torch.all(torch.isfinite(logits)):
            raise RuntimeError('Encountered inf/nan in the predicted logits. Reduce value_scaling_factor or set '
                               'IGNORE_INF=1')
        return logits[(slice(None), *slicer_revert_padding[1:])]

    def predict_from_files(self, input_folder: str, output_folder: str, overwrite: bool = True,
                           part_id: int = 0, num_parts: int = 1):
        list_of_lists, output_files, _ = self.predictor._manage_input_and_output_lists(
            input_folder, output_folder, None, overwrite, part_id, num_parts, False)
        if len(list_of_lists) == 0:
            log('Nothing to predict')
            return
        maybe_mkdir_p(output_folder)
        # needed for postprocessing etc., as nnUNetv2_predict writes them
        save_json(self.dataset_json, join(output_folder, 'dataset.json'), sort_keys=False)
        save_json(self.plans_manager.plans, join(output_folder, 'plans.json'), sort_keys=False)

        preprocessor = self.configuration_manager.preprocessor_class(verbose=False)
        t_all = time.perf_counter()
        for i, (files, output_file) in enumerate(zip(list_of_lists, output_files)):
            log(f'\n[{i + 1}/{len(list_of_lists)}] {os.path.basename(files[0])}')
            t0 = time.perf_counter()
            data, _, properties = preprocessor.run_case(files, None, self.plans_manager, self.configuration_manager,
                                                        self.dataset_json, **skip_seg_kwargs(preprocessor.run_case))
            data = torch.from_numpy(data)
            t1 = time.perf_counter()
            log(f'  preprocessed to {tuple(data.shape)} in {t1 - t0:.1f} s')
            logits = self.predict_logits(data)
            del data
            t2 = time.perf_counter()
            log(f'  predicted in {t2 - t1:.1f} s')
            export_prediction_from_logits(logits, properties, self.configuration_manager, self.plans_manager,
                                          self.dataset_json, output_file, False)
            del logits
            t3 = time.perf_counter()
            log(f'  exported {output_file + self.dataset_json["file_ending"]} in {t3 - t2:.1f} s '
                f'(case total {t3 - t0:.1f} s)')
        log(f'\nDone: {len(list_of_lists)} case(s) in {time.perf_counter() - t_all:.1f} s')
        compute_gaussian.cache_clear()
        empty_cache(self.device)


def predict_fast_entry_point():
    parser = argparse.ArgumentParser(
        description='Fast sequential nnU-Net inference: torch.compile + channels_last_3d + CPU/GPU overlap. Same '
                    'arguments as nnUNetv2_predict, but no cascade, no probabilities and no worker processes.')
    parser.add_argument('-i', type=str, required=True,
                        help='Input folder. Use the channel numberings of the training dataset (_0000 etc)')
    parser.add_argument('-o', type=str, required=True, help='Output folder. Created if it does not exist')
    parser.add_argument('-d', type=str, required=True, help='Dataset name or id')
    parser.add_argument('-p', type=str, default='nnUNetPlans', help='Plans identifier. Default: nnUNetPlans')
    parser.add_argument('-tr', type=str, default='nnUNetTrainer', help='Trainer class. Default: nnUNetTrainer')
    parser.add_argument('-c', type=str, required=True, help='Configuration, e.g. 3d_fullres')
    parser.add_argument('-f', nargs='+', type=str, default=(0, 1, 2, 3, 4),
                        help='Folds to ensemble. Default: 0 1 2 3 4')
    parser.add_argument('-step_size', type=float, default=0.5, help='Sliding window step size. Default: 0.5')
    parser.add_argument('--disable_tta', action='store_true', help='No mirroring (faster, less accurate)')
    parser.add_argument('--verbose', action='store_true', help='Accepted for compatibility, no effect')
    parser.add_argument('--continue_prediction', action='store_true',
                        help='Skip cases whose segmentation exists in the output folder')
    parser.add_argument('-chk', type=str, default='checkpoint_final.safetensors',
                        help='Checkpoint name. Default: checkpoint_final.safetensors (.pth is used if missing)')
    parser.add_argument('-npp', type=int, default=0, help='Accepted for compatibility: preprocessing is sequential')
    parser.add_argument('-nps', type=int, default=0, help='Accepted for compatibility: export is sequential')
    parser.add_argument('-num_parts', type=int, default=1, help='Number of nnUNetv2_predict_fast calls sharing the '
                                                                'cases. Default: 1')
    parser.add_argument('-part_id', type=int, default=0, help='Which of the -num_parts calls this is (from 0)')
    parser.add_argument('-device', type=str, default='cuda', choices=['cuda', 'cpu'],
                        help='cuda or cpu. Use CUDA_VISIBLE_DEVICES to select the GPU')
    parser.add_argument('--disable_progress_bar', action='store_true', help='No progress bar')
    parser.add_argument('--not_on_device', action='store_true',
                        help='Accepted for compatibility: the logits are always summed on the CPU')
    parser.add_argument('--save_probabilities', action='store_true', help='Not supported, use nnUNetv2_predict')
    parser.add_argument('-prev_stage_predictions', type=str, default=None, help='Not supported (no cascade)')
    args = parser.parse_args()

    if args.save_probabilities:
        raise ValueError('nnUNetv2_predict_fast does not save probabilities. Use nnUNetv2_predict')
    if args.prev_stage_predictions is not None:
        raise ValueError('nnUNetv2_predict_fast does not support cascades. Use nnUNetv2_predict')
    if args.npp != 0 or args.nps != 0:
        log(f'WARNING: -npp {args.npp} / -nps {args.nps} ignored, nnUNetv2_predict_fast runs sequentially')
    if os.getenv('USE_TENSOR_RT', '0') == '1':
        log('WARNING: USE_TENSOR_RT=1 is ignored: nnUNetv2_predict_fast uses torch.compile (TensorRT was slower)')
    if not 0 < args.step_size <= 1:
        raise ValueError(f'-step_size must be in (0, 1], got {args.step_size}')
    if not 0 <= args.part_id < args.num_parts:
        raise ValueError(f'-part_id must be in [0, {args.num_parts - 1}], got {args.part_id}')

    if args.device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('-device cuda was requested but CUDA is not available')
        device = torch.device('cuda')
        torch.set_num_threads(min(default_num_processes, torch.get_num_threads()))
    else:
        device = torch.device('cpu')
        torch.set_num_threads(multiprocessing.cpu_count())

    folds = [f if f == 'all' else int(f) for f in args.f]
    model_folder = get_output_folder(args.d, args.tr, args.p, args.c)
    t0 = time.perf_counter()
    predictor = FastPredictor(model_folder, folds, args.chk, device, args.step_size,
                              use_mirroring=not args.disable_tta, use_half=os.getenv('USE_HALF', '0') == '1',
                              allow_tqdm=not args.disable_progress_bar)
    log(f'Model loaded from {model_folder} in {time.perf_counter() - t0:.1f} s '
        f'(torch.compile happens during the first patch)')
    predictor.predict_from_files(args.i, args.o, overwrite=not args.continue_prediction,
                                 part_id=args.part_id, num_parts=args.num_parts)


if __name__ == '__main__':
    predict_fast_entry_point()
