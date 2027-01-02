import argparse
import glob
import json
import logging
import os
import random
import shlex
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from functools import partial
from pathlib import Path

import SimpleITK as sitk
import numpy as np
import torch.accelerator
from label_metrics import evaluate_folders, KFoldResult, evaluate_files
from tqdm import tqdm
from tqdm.contrib.concurrent import process_map
from prettytable import PrettyTable

logger = logging.getLogger("entry_point")

num_epochs_range = [
    "1",
    "100",
    "250",
    "500",
    "500_wl1",
    "750",
    "1000",
    "1000_wl1",
    "1000_over",
    "1000_deep",
    "1000_deep-over",
    "1000_3e4",
    "2000",
    "4000"
]

custom_sizes = [
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
    32,
]
std_sizes = [
    8,
]
model_sizes_range = list(sorted(custom_sizes + std_sizes))


def run_command(command, envs):
    command = command.strip()
    logger.info(f"Running command: {command}")
    try:
        subprocess.run(command, env=envs, check=True, shell=True)
        return True
    except subprocess.CalledProcessError:
        print("Error for command:", command)
        return False


def run_validation_in_parts(command, envs, num_parts, start_delay_s=2.0):
    """
    Runs the `nnUNetv2_train --val` command num_parts times in parallel. Process i predicts every num_parts-th
    validation case starting at i (VAL_PART_ID / VAL_NUM_PARTS, see nnUNetTrainer.perform_actual_validation).
    The starts are staggered: the trainers' log files are named by the second they start in, and the model loading
    does not happen at the same time. Returns True if all parts succeeded.
    """
    if num_parts <= 1:
        return run_command(command, envs)
    command = command.strip()
    processes = []
    try:
        for part_id in range(num_parts):
            part_envs = {
                **envs,
                "VAL_NUM_PARTS": str(num_parts),
                "VAL_PART_ID": str(part_id),
                # every part is rank 0 of its own process: W&B would start one run per part, and a starting run can
                # delete <fold>/wandb while another part writes into it
                "nnUNet_wandb_enabled": "0",
            }
            print(f"Running validation part {part_id + 1}/{num_parts}:", command)
            processes.append(subprocess.Popen(command, env=part_envs, shell=True))
            if part_id < num_parts - 1:
                time.sleep(start_delay_s)
        return_codes = [p.wait() for p in processes]
    except BaseException:
        for p in processes:
            if p.poll() is None:
                p.terminate()
        raise
    failed = [i for i, code in enumerate(return_codes) if code != 0]
    for i in failed:
        print(f"Validation part {i + 1}/{num_parts} failed with exit code {return_codes[i]}. Command:", command)
    if not failed:
        print(f"All {num_parts} validation parts finished")
    return not failed


def select_benchmark_cases(images_tr, num_cases=10, seed=12345):
    """num_cases random images of images_tr. Seeded: every model and every rerun is benchmarked on the same cases."""
    files = sorted(glob.glob(os.path.join(images_tr, "*_0000.nii.gz")))
    if len(files) == 0:
        raise FileNotFoundError(f"Found no _0000.nii.gz files in {images_tr}")
    return sorted(random.Random(seed).sample(files, min(num_cases, len(files))))


def run_benchmark(files, fold, step_size, device, output_file):
    """
    Runs nnUNetv2_benchmark on files. Its output goes to the console and to output_file. output_file is only created
    when the benchmark succeeds (written as .partial and renamed), so it doubles as the "done" marker.
    """
    envs = {
        "USE_HALF": "1",
        "CUDA_VISIBLE_DEVICES": str(device),
        **os.environ,
    }
    command = (
        f"nnUNetv2_benchmark "
        f"-i {' '.join(shlex.quote(f) for f in files)} "
        f"-d {envs['nnUNet_dataset']} "
        f"-p {envs['nnUNet_plans']} "
        f"-tr {envs['nnUNet_trainer']} "
        f"-c {envs['nnUNet_conf']} "
        f"-f {fold} "
        f"-step_size {step_size} "
    ).strip()
    partial_file = output_file + ".partial"
    with open(partial_file, "w") as log_file:
        return_code = run_command_logged(command, envs, log_file)
    if return_code != 0:
        print(f"Benchmark failed with exit code {return_code}. Its output is in {partial_file}")
        return False
    os.replace(partial_file, output_file)
    print(f"Benchmark written to {output_file}")
    return True


def run_command_logged(command, envs, log_file):
    """Runs command, its output goes to the console and to the open log_file. Returns the exit code."""
    command = command.strip()
    logger.info(f"Running command: {command}")
    log_file.write(f"Command: {command}\n")
    log_file.flush()
    process = subprocess.Popen(command, env={**envs, "PYTHONUNBUFFERED": "1"}, shell=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in process.stdout:
        print(line, end="", flush=True)
        log_file.write(line)
    return process.wait()


def run_test_predict(files, fold, step_size, device, output_file, work_dir):
    """
    Copies files into a temporary folder (in work_dir) and runs the inference command of `inference` on it, with the
    outputs written into the same folder. Checks that every case got a segmentation with the geometry of its image.
    The log goes to the console and to output_file, which is only created when everything succeeded.
    """
    partial_file = output_file + ".partial"
    with open(partial_file, "w") as log_file, tempfile.TemporaryDirectory(dir=work_dir, prefix="test_predict_") as tmp:
        def report(text):
            print(text, flush=True)
            log_file.write(text + "\n")

        for f in files:
            shutil.copy2(f, tmp)
        report(f"test_predict with {len(files)} files in {tmp}:")
        for f in files:
            report(f"  {f}")
        command, envs = build_inference_command(tmp, tmp, [str(fold)], use_cuda=True, device_index=device,
                                                step_size=step_size)
        t0 = time.time()
        return_code = run_command_logged(command, envs, log_file)
        report(f"Inference took {time.time() - t0:.1f} s, exit code {return_code}")
        ok = return_code == 0
        for f in files:
            name = os.path.basename(f)
            prediction = os.path.join(tmp, name.replace("_0000.nii.gz", ".nii.gz"))
            if not os.path.isfile(prediction):
                report(f"MISSING prediction for {name}: {prediction}")
                ok = False
                continue
            image, seg = sitk.ReadImage(f), sitk.ReadImage(prediction)
            same_geometry = (image.GetSize() == seg.GetSize()
                             and np.allclose(image.GetSpacing(), seg.GetSpacing())
                             and np.allclose(image.GetOrigin(), seg.GetOrigin())
                             and np.allclose(image.GetDirection(), seg.GetDirection()))
            labels, counts = np.unique(sitk.GetArrayViewFromImage(seg), return_counts=True)
            report(f"{name}: size {seg.GetSize()}, same geometry as the image: {same_geometry}, voxels per label: "
                   f"{dict(zip(labels.tolist(), counts.tolist()))}")
            ok = ok and same_geometry
    if not ok:
        print(f"test_predict FAILED. Its output is in {partial_file}")
        return False
    os.replace(partial_file, output_file)
    print(f"test_predict passed, log written to {output_file}")
    return True


def build_inference_command(input_path: str, output_path: str, folds: list[str], use_cuda: bool = False,
                            device_index: int = 0, step_size=0.5):
    fold = " ".join(folds)
    if use_cuda:
        print(f"Using cuda device {device_index} for inference!")
    else:
        print(f"Using cpu for inference")

    envs = {
        "USE_HALF": "1" if use_cuda else "0",
        **os.environ
    }

    print("Using step_size:", step_size)

    if use_cuda:
        envs["CUDA_VISIBLE_DEVICES"] = str(device_index)

    # torch.compile + channels_last_3d + CPU/GPU overlap, sequential (nnUNetv2_benchmark: faster than TensorRT)
    command = (
        f"nnUNetv2_predict_fast "
        f"-i {input_path} "
        f"-o {output_path} "
        f"-d {envs['nnUNet_dataset']} "
        f"-p {envs['nnUNet_plans']} "
        f"-tr {envs['nnUNet_trainer']} "
        f"-c {envs['nnUNet_conf']} "
        f"-f {fold} "
        f"-step_size {step_size} "
        f"--continue_prediction --disable_progress_bar "
    )
    if use_cuda:
        command += "-device cuda "
    else:
        command += "-device cpu "
    if envs.get("nnUNet_disable_tta", "0") == "1":
        command += "--disable_tta "
    return command, envs


def try_inference(input_path: str, output_path: str, folds: list[str], use_cuda: bool = False, device_index: int = 0,
                  step_size=0.5, inference_mode: str = "slow"):
    # inference_mode is kept for the CLI, but has no effect anymore: "fast" used to select TensorRT, which is slower
    command, envs = build_inference_command(input_path, output_path, folds, use_cuda, device_index, step_size)
    return run_command(command, envs)


def validate_model_checkpoint(path: str):
    model_1 = os.path.join(path, "checkpoint_final.pth")
    model_2 = os.path.join(path, "checkpoint_final.safetensors")
    if not os.path.isfile(model_1) and not os.path.isfile(model_2):
        raise FileNotFoundError(f"Model checkpoint {model_2} not available, please train the model first")


def inference(args):
    if args.step_size != 0.0 and (args.step_size < 0.1 or args.step_size > 1.0):
        raise RuntimeError(f"step_size can't be lower than 0.1 or bigger than 1.0, is {args.step_size}")
    model_path = os.getenv("cont_model_path")
    # args.step_size = 1.0
    if args.fold == "ensemble":
        folds = ["0", "1", "2", "3", "4"]
    else:
        folds = [args.fold]
    for fold in folds:
        fold_path = os.path.join(model_path, f"fold_{fold}")
        if not os.path.isdir(args.input):
            raise FileNotFoundError(f"Folder {args.input} is not available")
        if not os.path.isdir(model_path):
            raise FileNotFoundError(f"Folder {model_path} is not available")
        if not os.path.isdir(fold_path):
            raise FileNotFoundError(f"Fold {fold_path} not available, please train the model first")
        validate_model_checkpoint(fold_path)

    # if args.fold == "ensemble":
    #     folds = ["0"]

    files = glob.glob(os.path.join(args.input, "*_0000.nii.gz"))
    if len(files) == 0:
        raise FileNotFoundError(f"Found no _0000.nii.gz files in {args.input}")
    if not os.path.isdir(args.output):
        raise FileNotFoundError(f"Folder {args.output} is not available")

    print(f"Cuda Available: {torch.cuda.is_available()}")
    succeeded = try_inference(args.input, args.output, folds, use_cuda=True if args.device != "cpu" else False,
                              device_index=args.device,
                              step_size=args.step_size, inference_mode=args.inference_mode)
    if not succeeded:
        print("Inference failed. Check the logs for the error")
        succeeded = try_inference(args.input, args.output, folds, use_cuda=False, step_size=args.step_size,
                                  inference_mode=args.inference_mode)
        if not succeeded:
            print("Inference failed. Check the logs for the error")
            raise RuntimeError("Inference failed")
        print("Inference succeeded")
    logger.info(f"Inference finished for {len(files)} files, predictions written to {args.output}")


def remap_segmentation_labels(
        input_path,
        label_mapping,
        output_path,
):
    img = sitk.ReadImage(input_path)
    arr = sitk.GetArrayFromImage(img)
    remapped_arr = np.zeros_like(arr)

    for old_label, new_label in label_mapping.items():
        remapped_arr[arr == old_label] = new_label

    remapped_img = sitk.GetImageFromArray(remapped_arr)
    remapped_img.CopyInformation(img)
    sitk.WriteImage(remapped_img, output_path)


def _pre_preprocess_file(f, labels, original_labels, labels_tr):
    mask = os.path.join(original_labels, f)
    mask_labels = mask.replace(".nii.gz", ".json")
    if not os.path.exists(mask_labels):
        raise FileNotFoundError(f"mask_labels {mask_labels} not available!")
    new_mask = os.path.join(labels_tr, f)

    with open(mask_labels, "r") as fp:
        mask_labels = json.load(fp)

    mapping = {}
    for k, v in labels.items():
        if k in mask_labels:
            mapping[mask_labels[k]] = v

    remap_segmentation_labels(mask, mapping, new_mask)


def pre_preprocess(labels, original_labels, labels_tr, num_workers=None):
    os.makedirs(labels_tr, exist_ok=True)
    labels = labels.copy()
    del labels["background"]

    files = [x for x in os.listdir(original_labels) if x.endswith(".nii.gz")]

    process_map(partial(_pre_preprocess_file, labels=labels, original_labels=original_labels, labels_tr=labels_tr),
                files, max_workers=num_workers, chunksize=1, desc="Preprocessing masks")


def load_labels(labels_json):
    error_msg = (
        f"File {labels_json} is not available or is corrupted.\n"
        """
        Example:
        [
            "bone", 
            "artery", 
            "calcification", 
            "thrombosis"
        ]
        """
    )
    if not os.path.isfile(labels_json):
        raise FileNotFoundError(error_msg)
    try:
        with open(labels_json, "r") as f:
            return json.load(f)
    except Exception as e:
        raise RuntimeError(error_msg) from e


def update_network_config(path, enc=None, dec=None, features=None, config="3d_fullres", patch_size=None, spacing=None,
                          nonlin=None):
    with open(path) as f:
        plans = json.load(f)

    if patch_size:
        transpose_forward = plans["transpose_forward"]
        patch_size = np.array(patch_size)[transpose_forward].tolist()
        print("old patch size", plans["configurations"][config]["patch_size"])
        plans["configurations"][config]["patch_size"] = patch_size
        print("new size", patch_size)

    arch = plans["configurations"][config]["architecture"]["arch_kwargs"]

    print("n_stages", arch["n_stages"])
    print("features_per_stage", arch["features_per_stage"])
    print("n_blocks_per_stage", arch["n_blocks_per_stage"])
    print("n_conv_per_stage_decoder", arch["n_conv_per_stage_decoder"])

    if spacing:
        transpose_forward = plans["transpose_forward"]
        spacing = np.array(spacing)[transpose_forward].tolist()
        print("old spacing", plans["configurations"][config]["spacing"])
        plans["configurations"][config]["spacing"] = spacing
        print("new spacing", spacing)

    # if enc and len(enc) != len(arch["n_blocks_per_stage"]):
    #     raise ValueError(f"enc must contain {len(arch['n_blocks_per_stage'])} values")
    # if dec and len(dec) != len(arch["n_conv_per_stage_decoder"]):
    #     raise ValueError(f"dec_must contain {len(arch['n_conv_per_stage_decoder'])} values")
    # if features and len(features) != len(arch["features_per_stage"]):
    #     raise ValueError(f"features_must contain {len(arch['features_per_stage'])} values")

    if enc:
        arch["n_blocks_per_stage"] = enc
    if dec:
        arch["n_conv_per_stage_decoder"] = dec
    if features:
        arch["features_per_stage"] = features
    if nonlin:
        # nonlin_kwargs ({'inplace': True}) stay, SiLU accepts inplace as well
        print("Updating nonlin from", arch["nonlin"], "to", nonlin)
        arch["nonlin"] = nonlin
    new_n = len(arch["features_per_stage"])
    if arch["n_stages"] != new_n:
        print("Updating n_stages from", arch["n_stages"], "to", new_n)
        while len(arch["kernel_sizes"]) != new_n:
            arch["kernel_sizes"].append(arch["kernel_sizes"][-1])
        while len(arch["strides"]) != new_n:
            arch["strides"].append(arch["strides"][-1])
        print("kernel_sizes", arch["kernel_sizes"])
        print("strides", arch["strides"])
        arch["n_stages"] = new_n

    print("Updated")
    print("n_stages", arch["n_stages"])
    print("features_per_stage", arch["features_per_stage"])
    print("n_blocks_per_stage", arch["n_blocks_per_stage"])
    print("n_conv_per_stage_decoder", arch["n_conv_per_stage_decoder"])
    print("nonlin", arch["nonlin"])

    with open(path, "w") as f:
        json.dump(plans, f, indent=4)
    logger.info(f"Network config updated in {path}")


def preprocess(args):
    model_size = args.model_size
    raw_path = os.getenv("cont_data_path")
    images_tr = os.path.join(raw_path, "imagesTr")
    original_labels = os.path.join(raw_path, "labels")
    preprocess_path = os.getenv("cont_preproc_path")
    labels_json = os.path.join(raw_path, "labels.json")
    dataset_json = os.path.join(raw_path, "dataset.json")

    if not os.path.isdir(raw_path):
        raise FileNotFoundError(f"Folder {raw_path} is not available")
    if not os.path.isdir(images_tr):
        raise FileNotFoundError(f"Folder {images_tr} is not available")
    if not os.path.isdir(original_labels):
        raise FileNotFoundError(f"Folder {original_labels} is not available")
    if not os.path.isdir(preprocess_path):
        raise FileNotFoundError(f"Folder {preprocess_path} is not available")

    def get_case_names(paths):
        ret = []
        for p in paths:
            p = os.path.basename(p)
            p = p.replace(".nii.gz", "")
            p = p.replace("_0000", "")
            ret.append(p)
        return ret

    train_files = get_case_names(glob.glob(os.path.join(images_tr, "*_0000.nii.gz")))
    label_files = get_case_names(glob.glob(os.path.join(original_labels, "*.nii.gz")))

    if len(train_files) < 5:
        raise FileNotFoundError(f"Found less than 5 _0000.nii.gz files in {images_tr}")

    if set(train_files) != set(label_files):
        raise RuntimeError(
            "We must have the same number of training images and training labels\n"
            f"Available training images: {train_files}\n"
            f"Available training labels: {label_files}"
        )

    labels = load_labels(labels_json)
    labels = {
        "background": 0,
        **{label: i + 1 for i, label in enumerate(labels)},
    }
    dataset = {
        "channel_names": {
            "0": "NIFTI"
        },
        "labels": labels,
        "numTraining": len(train_files),
        "file_ending": ".nii.gz",
        "overwrite_image_reader_writer": "SimpleITKIO"
    }
    with open(dataset_json, "w") as f:
        json.dump(dataset, f)
    labels_tr = os.path.join(raw_path, "labelsTr")
    logger.info(f"dataset.json written to {dataset_json}")
    pre_preprocess(labels, original_labels, labels_tr, args.num_workers)
    logger.info(f"Masks remapped into {labels_tr}")

    envs = {**os.environ}
    command = (
        "nnUNetv2_extract_fingerprint "
        f"-d {envs['nnUNet_dataset']} "
        # f"--verify_dataset_integrity"
    )
    succeeded = run_command(command, envs)
    if not succeeded:
        print("Fingerprint extraction failed failed when checking for integrity. Check the logs for the error")
        command = (
            "nnUNetv2_extract_fingerprint "
            f"-d {envs['nnUNet_dataset']} "
        )
        succeeded = run_command(command, envs)
        if not succeeded:
            print("Fingerprint extraction failed failed. Check the logs for the error")
            raise RuntimeError("Fingerprint extraction failed twice")
    logger.info("Fingerprint extraction finished")
    command = (
        "nnUNetv2_plan_experiment "
        f"-d {envs['nnUNet_dataset']} "
        f"-pl {envs['nnUNet_plans']} "
        f"-gpu_memory_target {model_size} "
    )
    succeeded = run_command(command, envs)
    if not succeeded:
        print("Planning failed. Check the logs for the error")
        raise RuntimeError("Planning failed")
    logger.info(f"Experiment planning finished for model_size {model_size}")
    if model_size == 19:  # 4 resolution levels, 0.6
        print("update_network_config, 4 resolution levels, 0.6")
        update_network_config(
            os.path.join(preprocess_path, "nnUNetResEncUNetLPlans_torchres.json"),
            enc=[1, 3, 5, 6, 7],
            dec=[1, 1, 1, 1],
            features=[32, 64, 160, 256, 320],
            patch_size=[256, 128, 128],
            spacing=[0.6, 0.6, 0.6]
        )
    elif model_size == 20:  # 4 resolution levels, 1.0
        print("update_network_config, 4 resolution levels, 1.0")
        update_network_config(
            os.path.join(preprocess_path, "nnUNetResEncUNetLPlans_torchres.json"),
            enc=[1, 3, 5, 6, 7],
            dec=[1, 1, 1, 1],
            features=[32, 64, 160, 256, 320],
            patch_size=[256, 128, 128],
            spacing=[1.0, 1.0, 1.0]
        )
    elif model_size == 21:  # 5 resolution levels, 0.6
        print("update_network_config, 5 resolution levels, 0.6")
        update_network_config(
            os.path.join(preprocess_path, "nnUNetResEncUNetLPlans_torchres.json"),
            enc=[1, 3, 5, 6, 7, 8],
            dec=[1, 1, 1, 1, 1],
            features=[32, 64, 160, 256, 320, 400],
            patch_size=[256, 128, 128],
            spacing=[0.6, 0.6, 0.6]
        )
    elif model_size == 22:  # 5 resolution levels, 1.0
        print("update_network_config, 5 resolution levels, 1.0")
        update_network_config(
            os.path.join(preprocess_path, "nnUNetResEncUNetLPlans_torchres.json"),
            enc=[1, 3, 5, 6, 7, 8],
            dec=[1, 1, 1, 1, 1],
            features=[32, 64, 160, 256, 320, 400],
            patch_size=[256, 128, 128],
            spacing=[1.0, 1.0, 1.0],
        )
    elif model_size == 23:  # 5 resolution levels, 0.6, SiLU
        print("update_network_config, 5 resolution levels, 0.6, SiLU")
        update_network_config(
            os.path.join(preprocess_path, "nnUNetResEncUNetLPlans_torchres.json"),
            enc=[1, 3, 5, 6, 7, 8],
            dec=[1, 1, 1, 1, 1],
            features=[32, 64, 160, 256, 320, 400],
            patch_size=[256, 128, 128],
            spacing=[0.6, 0.6, 0.6],
            nonlin="torch.nn.SiLU",
        )
    elif model_size == 24:  # 5 resolution levels, 1.0, SiLU
        print("update_network_config, 5 resolution levels, 1.0, SiLU")
        update_network_config(
            os.path.join(preprocess_path, "nnUNetResEncUNetLPlans_torchres.json"),
            enc=[1, 3, 5, 6, 7, 8],
            dec=[1, 1, 1, 1, 1],
            features=[32, 64, 160, 256, 320, 400],
            patch_size=[256, 128, 128],
            spacing=[1.0, 1.0, 1.0],
            nonlin="torch.nn.SiLU",
        )
    elif model_size == 25:  # 5 resolution levels, big decoder, 0.6
        print("update_network_config, 5 resolution levels, big decoder, 0.6")
        update_network_config(
            os.path.join(preprocess_path, "nnUNetResEncUNetLPlans_torchres.json"),
            enc=[1, 3, 5, 6, 7, 8],
            dec=[2, 2, 2, 2, 2],
            features=[32, 64, 160, 256, 320, 400],
            patch_size=[256, 128, 128],
            spacing=[0.6, 0.6, 0.6],
        )
    elif model_size == 26:  # 5 resolution levels, big decoder, 1.0
        print("update_network_config, 5 resolution levels, big decoder, 1.0")
        update_network_config(
            os.path.join(preprocess_path, "nnUNetResEncUNetLPlans_torchres.json"),
            enc=[1, 3, 5, 6, 7, 8],
            dec=[2, 2, 2, 2, 2],
            features=[32, 64, 160, 256, 320, 400],
            patch_size=[256, 128, 128],
            spacing=[1.0, 1.0, 1.0],
        )
    elif model_size == 27:  # 5 resolution levels, big encoder, 0.6
        print("update_network_config, 5 resolution levels, big encoder, 0.6")
        update_network_config(
            os.path.join(preprocess_path, "nnUNetResEncUNetLPlans_torchres.json"),
            enc=[2, 4, 5, 6, 7, 8],
            dec=[1, 1, 1, 1, 1],
            features=[32, 64, 160, 256, 320, 400],
            patch_size=[256, 128, 128],
            spacing=[0.6, 0.6, 0.6],
        )
    elif model_size == 28:  # 5 resolution levels, big encoder, 1.0
        print("update_network_config, 5 resolution levels, big encoder, 1.0")
        update_network_config(
            os.path.join(preprocess_path, "nnUNetResEncUNetLPlans_torchres.json"),
            enc=[2, 4, 5, 6, 7, 8],
            dec=[1, 1, 1, 1, 1],
            features=[32, 64, 160, 256, 320, 400],
            patch_size=[256, 128, 128],
            spacing=[1.0, 1.0, 1.0],
        )
    elif model_size == 29:  # 5 resolution levels, big encoder, big decoder, 0.6
        print("update_network_config, 5 resolution levels, big encoder, big decoder, 0.6")
        update_network_config(
            os.path.join(preprocess_path, "nnUNetResEncUNetLPlans_torchres.json"),
            enc=[2, 4, 5, 6, 7, 8],
            dec=[2, 2, 2, 2, 2],
            features=[32, 64, 160, 256, 320, 400],
            patch_size=[256, 128, 128],
            spacing=[0.6, 0.6, 0.6],
        )
    elif model_size == 30:  # 5 resolution levels, big encoder, big decoder, 1.0
        print("update_network_config, 5 resolution levels, big encoder, big decoder, 1.0")
        update_network_config(
            os.path.join(preprocess_path, "nnUNetResEncUNetLPlans_torchres.json"),
            enc=[2, 4, 5, 6, 7, 8],
            dec=[2, 2, 2, 2, 2],
            features=[32, 64, 160, 256, 320, 400],
            patch_size=[256, 128, 128],
            spacing=[1.0, 1.0, 1.0],
        )
    elif model_size == 31:  # 5 resolution levels, big and wide encoder, big decoder, 0.6
        print("update_network_config, 5 resolution levels, big and wide encoder, big decoder, 0.6")
        update_network_config(
            os.path.join(preprocess_path, "nnUNetResEncUNetLPlans_torchres.json"),
            enc=[2, 4, 5, 6, 7, 8],
            dec=[2, 2, 2, 2, 2],
            features=[48, 96, 160, 256, 320, 400],
            patch_size=[256, 128, 128],
            spacing=[0.6, 0.6, 0.6],
        )
    elif model_size == 32:  # 5 resolution levels, big and wide encoder, big decoder, 1.0
        print("update_network_config, 5 resolution levels, big and wide encoder, big decoder, 1.0")
        update_network_config(
            os.path.join(preprocess_path, "nnUNetResEncUNetLPlans_torchres.json"),
            enc=[2, 4, 5, 6, 7, 8],
            dec=[2, 2, 2, 2, 2],
            features=[48, 96, 160, 256, 320, 400],
            patch_size=[256, 128, 128],
            spacing=[1.0, 1.0, 1.0],
        )
    command = (
        "nnUNetv2_preprocess "
        f"-d {envs['nnUNet_dataset']} "
        f"-plans_name {envs['nnUNet_plans']} "
        f"-np {args.num_workers} "
        f"-c {envs['nnUNet_conf']} "
    )
    succeeded = run_command(command, envs)
    if not succeeded:
        print("Preprocess failed. Check the logs for the error")
        raise RuntimeError("Preprocess failed")
    logger.info("nnUNetv2_preprocess finished")

    command = (
        "nnUNetv2_train "
        f"-p {envs['nnUNet_plans']} "
        f"-tr {envs['nnUNet_trainer']} "
        f"--c "
        f"{envs['nnUNet_dataset']} "
        f"{envs['nnUNet_conf']} "
        f"{0} "
        "-device cpu"
    )
    envs["EXIT_AFTER_SPLIT"] = "1"
    envs["nnUNet_compile"] = "0"
    succeeded = run_command(command, envs)
    if not succeeded:
        print("Split creation failed. Check the logs for the error")
        raise RuntimeError("Split creation failed")
    logger.info("Split creation finished, preprocessing done")


def get_num_epochs(num_epochs):
    print(f"Using {num_epochs} epochs")
    parts = None
    if "_" in num_epochs:
        parts = num_epochs.split("_")
        num_epochs = int(parts[0])
    else:
        num_epochs = int(num_epochs)
    return num_epochs, parts


def validate_num_epochs(num_epochs, num_epochs_path, save=False):
    if save and not os.path.isfile(num_epochs_path):
        with open(num_epochs_path, "w") as f:
            json.dump({"num_epochs": num_epochs}, f)
        return
    with open(num_epochs_path, "r") as f:
        loaded_num_epochs = json.load(f)["num_epochs"]
    if loaded_num_epochs != num_epochs:
        raise RuntimeError(f"Training already started with {loaded_num_epochs} epochs in this folder! "
                           f"Resuming a training with {num_epochs} epochs is not possible. "
                           f"Use a different folder when training with {num_epochs} epochs.")


def get_class_index(labels, label_name):
    for i, label in enumerate(labels):
        if label == label_name:
            return i
    return -1


def get_labels_from_dataset(dataset_json):
    with open(dataset_json, "r") as f:
        return json.load(f)["labels"]


def handle_wl1(dataset_json, envs):
    labels = get_labels_from_dataset(dataset_json)
    n = len(labels)
    envs["NN_CLASS_WEIGHTS_LEN"] = str(n)
    tromboza_index = get_class_index(labels, "tromboza")
    if tromboza_index == -1:
        print(f"WARNING! Target not found in {labels}. Using last one ({labels[-1]} as the target for wl1.")
        tromboza_index = n - 1
    for i in range(n):
        envs[f"NN_CLASS_WEIGHTS_{i}"] = "1" if i != tromboza_index else str(n)


def train(args):
    # weights and batches in torch.channels_last_3d during training (USE_CHANNELS_LAST, see nnUNetTrainer.initialize)
    use_channels_last = True
    print(f"Training with channels_last_3d: {use_channels_last}")
    preprocess_path = os.getenv("cont_preproc_path")
    model_path = os.getenv("cont_model_path")
    dataset_json = os.path.join(preprocess_path, "dataset.json")
    json_num_epochs = os.path.join(model_path, "num_epochs.json")
    num_epochs, parts = get_num_epochs(args.num_epochs)

    if not os.path.isdir(preprocess_path):
        raise FileNotFoundError(f"Folder {preprocess_path} is not available. Run preprocessing first!")
    if not os.path.isdir(model_path):
        raise FileNotFoundError(f"Folder {model_path} is not available. Training can't be performed!")
    if not os.path.isfile(dataset_json):
        raise FileNotFoundError(f"File {dataset_json} is not available. Run preprocessing first")

    validate_num_epochs(num_epochs, json_num_epochs, save=True)

    envs = {
        "NUM_EPOCHS": str(num_epochs),
        "CUDA_VISIBLE_DEVICES": str(args.device),
        "nnUNet_plans_updated": "0",
        "USE_CHANNELS_LAST": "1" if use_channels_last else "0",
        **os.environ,
    }
    if parts is not None:
        if parts[1] == "wl1":
            print("Hacking wl1 and replacing it with 3e4")
            parts[1] = "3e4"
        print(f"Using parts {parts}")
        if parts[1] == "wl1":
            print("Using wl1")
            raise RuntimeError("Disabled")
            handle_wl1(dataset_json, envs)
        elif parts[1] == "deep":
            print("using deep supervision for 2 layers")
            envs["deep_supervision"] = "2"
        elif parts[1] == "deep-over":
            print("using deep supervision for 2 layers and oversample_thrombosis")
            envs["deep_supervision"] = "2"
            envs["oversample_thrombosis"] = "1"
        elif parts[1] == "over":
            print("using oversample_thrombosis")
            envs["oversample_thrombosis"] = "1"
        elif parts[1] == "3e4":
            print("using learning rate 3e-4 for Muon")
            envs["MUON_LR"] = "3e-4"
        else:
            print("Unknown parts[1]")
    command = (
        "nnUNetv2_train "
        f"-p {envs['nnUNet_plans']} "
        f"-tr {envs['nnUNet_trainer']} "
        f"--c "
        f"{envs['nnUNet_dataset']} "
        f"{envs['nnUNet_conf']} "
        f"{args.fold} "
    )

    succeeded = run_command(command, envs)
    if not succeeded:
        print("Training failed. Check the logs for the error")
        raise RuntimeError("Training failed")
    logger.info(f"Training finished for fold {args.fold}")
    validate(args)


def validate(args):
    num_parts = 2
    print(f"Validation with {num_parts} parallel part(s)")
    num_epochs, _ = get_num_epochs(args.num_epochs)
    preprocess_path = os.getenv("cont_preproc_path")
    model_path = os.getenv("cont_model_path")
    dataset_json = os.path.join(preprocess_path, "dataset.json")
    json_num_epochs = os.path.join(model_path, "num_epochs.json")
    raw_path = os.getenv("cont_data_path")
    labels = get_labels_from_dataset(dataset_json)

    if not os.path.isdir(preprocess_path):
        raise FileNotFoundError(f"Folder {preprocess_path} is not available. Run preprocessing first!")
    if not os.path.isdir(model_path):
        raise FileNotFoundError(f"Folder {model_path} is not available. Validation can't be performed!")
    if not os.path.isfile(dataset_json):
        raise FileNotFoundError(f"File {dataset_json} is not available. Run training first")
    if not os.path.isfile(json_num_epochs):
        raise FileNotFoundError(f"File {json_num_epochs} is not available. Run training first")
    else:
        validate_num_epochs(num_epochs, json_num_epochs, False)

    model_path = os.getenv("cont_model_path")
    fold_path = os.path.join(model_path, f"fold_{args.fold}")
    if not os.path.isdir(model_path):
        raise FileNotFoundError(f"Folder {model_path} is not available")
    if not os.path.isdir(fold_path):
        raise FileNotFoundError(f"Fold {fold_path} not available, please train the model first")
    validate_model_checkpoint(fold_path)

    # no TensorRT export anymore: TensorRT was slower than torch.compile (nnUNetv2_benchmark)
    # compiled_path = os.path.join(fold_path, f"compiled_model_trt.ep")
    # if not os.path.isfile(compiled_path):
    #     envs = {
    #         "NUM_EPOCHS": str(num_epochs),
    #         "CUDA_VISIBLE_DEVICES": str(args.device),
    #         "USE_HALF": "1",
    #         "USE_TENSOR_RT": "1",
    #         "nnUNet_compile": "0",
    #         **os.environ,
    #     }
    #     command = (
    #         "nnUNetv2_train "
    #         f"-p {envs['nnUNet_plans']} "
    #         f"-tr {envs['nnUNet_trainer']} "
    #         f"--save_trt "
    #         f"{envs['nnUNet_dataset']} "
    #         f"{envs['nnUNet_conf']} "
    #         f"{args.fold} "
    #     )
    #     succeeded = run_command(command, envs)
    #     if not succeeded:
    #         print("Saving compiled model failed. Check the logs above for error")
    #         raise RuntimeError("Saving compiled model failed")

    summary_holder = {}
    for step_size, other in [
        (0.5, None),  # Must be first
        # (0.5, "train"),
        # (0.5, "test_predict"),
        # (0.5, "benchmark_1"),
        # (0.5, "benchmark_2"),
        # (0.5, "dilate_tromb"),
        # (0.35, None),
        # (0.45, None),
    ]:
        print(f"Doing validation for {step_size}, {other}")

        def format_name(name, step_size, other):
            if step_size != 0.5 and other is not None:
                return f"{name}_{step_size}_{other}"
            if step_size != 0.5:
                return f"{name}_{step_size}"
            if other is not None:
                return f"{name}_{other}"
            return name

        if other == "benchmark_1" or other == "benchmark_2":
            save_folder = os.path.join(fold_path, "validation")
            os.makedirs(save_folder, exist_ok=True)
            benchmark_path = os.path.join(save_folder, f"{format_name(other, step_size, None)}.txt")
            if os.path.isfile(benchmark_path):
                print(f"Benchmark already done for {step_size}: {benchmark_path}")
                continue
            seed = int(other.split("_")[1])
            benchmark_files = select_benchmark_cases(os.path.join(raw_path, "imagesTr"), num_cases=2, seed=seed)
            # a failed benchmark does not stop the validation: no benchmarking.txt is written, so it reruns next time
            if not run_benchmark(benchmark_files, args.fold, step_size, args.device, benchmark_path):
                print("Benchmark failed. Check the logs above for the error")
            continue

        if other == "test_predict":
            save_folder = os.path.join(fold_path, "validation")
            os.makedirs(save_folder, exist_ok=True)
            test_path = os.path.join(save_folder, f"{format_name(other, step_size, None)}.txt")
            if os.path.isfile(test_path):
                print(f"test_predict already done for {step_size}: {test_path}")
                continue
            test_files = select_benchmark_cases(os.path.join(raw_path, "imagesTr"), num_cases=2, seed=1)
            # a failure does not stop the validation: no test_predict.txt is written, so it reruns next time
            if not run_test_predict(test_files, args.fold, step_size, args.device, test_path, save_folder):
                print("test_predict failed. Check the logs above for the error")
            continue

        validation_path_name = format_name("validation", step_size, other)
        validation_path = os.path.join(fold_path, validation_path_name)
        validation_done_path = os.path.join(validation_path, "done")
        validation_done = os.path.isfile(validation_done_path)
        print("validation_path_name", validation_path_name)

        envs = {
            "NUM_EPOCHS": str(num_epochs),
            "CUDA_VISIBLE_DEVICES": str(args.device),
            "DO_VALIDATION": "1",
            "USE_HALF": "1",
            **os.environ,
        }
        # torch.compile (the trainer's default) instead of TensorRT, which was slower (nnUNetv2_benchmark)
        envs["USE_TENSOR_RT"] = "0"
        if other is not None:
            print(f"Using other {other}")
            if other == "dilate_tromb":
                print("Using dilate_tromb")
                envs["DILATE_TROMB"] = "1"
                tromb_index = get_class_index(labels, "tromboza")
                if tromb_index == -1:
                    print(f"WARNING! Target not found in {labels}. Skipping {validation_path_name}!")
                    continue
                envs["DILATE_TROMB_LABEL"] = str(tromb_index)
            elif other == "train":
                print("Using train")
                envs["TEST_TRAINING"] = "1"
                envs["DO_VALIDATION"] = "0"
            else:
                print(f"NOT IMPLEMENTED! Skipping {validation_path_name}!")
                continue

        command = (
            "nnUNetv2_train "
            f"-p {envs['nnUNet_plans']} "
            f"-tr {envs['nnUNet_trainer']} "
            f"--val -step_size_for_val {step_size} -val_path {validation_path_name} "
            f"{envs['nnUNet_dataset']} "
            f"{envs['nnUNet_conf']} "
            f"{args.fold} "
        )

        if not validation_done:
            succeeded = run_validation_in_parts(command, envs, num_parts)
            if not succeeded:
                print("Validation failed during inference. Check the logs for the error")
                raise RuntimeError("Validation failed during inference")
            with open(validation_done_path, "w") as f:
                f.write(str(succeeded))
            logger.info(f"Validation inference finished for fold {args.fold}, step_size {step_size}, {other}")
        else:
            print(f"Validation already done for {step_size}, {other}")

        labels_tr = os.path.join(raw_path, "labelsTr")
        save_folder = os.path.join(fold_path, f"validation")
        evaluation_name = format_name("evaluation", step_size, other)
        metrics_name = format_name("metrics", step_size, other)

        serialized_path = os.path.join(save_folder, f"{evaluation_name}.json")
        metrics_path = os.path.join(save_folder, f"{metrics_name}.json")
        report_path = os.path.join(save_folder, f"{metrics_name}.txt")
        summary_holder[format_name(args.fold, step_size, other)] = metrics_path

        result = evaluate_folders(
            prediction_folder=validation_path,
            ground_truth_folder=labels_tr,
            labels=labels,
            prediction_prefix="",
            prediction_suffix=".nii.gz",
            ground_truth_prefix="",
            ground_truth_suffix=".nii.gz",
            reorient=False,
            workers=8,
        )

        result.serialize(serialized_path)
        result.save_metrics_json(metrics_path)
        result.save_text_report(report_path)

        print(f"Serialized evaluation written to {serialized_path}")
        print(f"Validation metrics written to {metrics_path}")
        print(f"Validation report written to {report_path}")
        logger.info(f"Evaluation finished for fold {args.fold}, step_size {step_size}, {other}")

        stratification_file = os.path.join(preprocess_path, "stratification.json")
        if os.path.isfile(stratification_file):
            with open(stratification_file, "r") as f:
                data = json.load(f)

            reversed_stratification = defaultdict(list)
            for k, v in data.items():
                reversed_stratification[v].append(k)

            for k, v in reversed_stratification.items():
                print(f"checking results for {k}")

                serialized_path = os.path.join(save_folder, f"{evaluation_name}_{k}.json")
                metrics_path = os.path.join(save_folder, f"{metrics_name}_{k}.json")
                report_path = os.path.join(save_folder, f"{metrics_name}_{k}.txt")
                summary_holder[f"{format_name(args.fold, step_size, other)}_{k}"] = metrics_path

                prediction_paths = [os.path.join(validation_path, name + ".nii.gz") for name in v]
                prediction_paths = [x for x in prediction_paths if os.path.isfile(x)]
                print("Prediction paths:", len(prediction_paths))

                result = evaluate_files(
                    prediction_paths=sorted(prediction_paths),
                    ground_truth_paths=sorted(Path(labels_tr).glob("*.nii.gz")),
                    labels=labels,
                    prediction_suffix=".nii.gz",
                    reorient=False,
                    workers=8,
                )

                result.serialize(serialized_path)
                result.save_metrics_json(metrics_path)
                result.save_text_report(report_path)

                print(f"Serialized evaluation written to {serialized_path}")
                print(f"Validation metrics written to {metrics_path}")
                print(f"Validation report written to {report_path}")
    dice_table = make_global_dice_table(summary_holder)
    with open(os.path.join(save_folder, f"dice_summary.json"), "w") as f:
        f.write(str(dice_table))
    logger.info(f"Validation finished for fold {args.fold}")


def make_fold_dice_table(
        reports: dict[str, str | Path],
        decimals: int = 5,
) -> str:
    rows = []
    label_names = None
    for report_name, path in reports.items():
        with Path(path).open("r", encoding="utf-8") as file:
            data = json.load(file)

        if label_names is None:
            label_names = [
                name
                for name, index in sorted(
                    data["labels"].items(),
                    key=lambda item: item[1],
                )
                if index != 0
            ]

        for fold_name, fold_data in data["folds"].items():
            fold_number = fold_name.removeprefix("fold_")

            rows.append(
                [
                    report_name, fold_number,
                    *[
                        f"{fold_data['metrics'][label]['dice']:.{decimals}f}"
                        for label in label_names
                    ],
                ]
            )

        rows.append(
            [
                report_name, "all",
                *[
                    f"{data['global_metrics'][label]['dice']:.{decimals}f}"
                    for label in label_names
                ],
            ]
        )

    table = PrettyTable()
    table.field_names = ["Report", "Fold", *label_names]
    table.align["Report"] = "l"

    for row in rows:
        table.add_row(row)
    return table.get_string()


def make_global_dice_table(
        reports: dict[str, str | Path],
        decimals: int = 5,
) -> str:
    rows = []
    label_names = None

    for report_name, path in reports.items():
        with Path(path).open("r", encoding="utf-8") as file:
            data = json.load(file)

        if label_names is None:
            label_names = [
                name
                for name, index in sorted(
                    data["labels"].items(),
                    key=lambda item: item[1],
                )
                if index != 0
            ]

        rows.append(
            [
                report_name,
                *[
                    f"{data['global_metrics'][label]['dice']:.{decimals}f}"
                    for label in label_names
                ],
            ]
        )

    table = PrettyTable()
    table.field_names = ["Report", *label_names]
    table.align["Report"] = "l"

    for row in rows:
        table.add_row(row)

    return table.get_string()


def cross_validate(args):
    print("Sleeping for 20 seconds...")
    time.sleep(20)

    model_path = os.getenv("cont_model_path")
    output = os.getenv("cont_output_path")

    if not model_path or not os.path.isdir(model_path):
        raise FileNotFoundError(
            f"Folder {model_path} is not available."
        )

    if not output or not os.path.isdir(output):
        raise FileNotFoundError(
            f"Folder {output} is not available."
        )

    validation_paths = {}
    evaluation_files = []

    for fold in range(5):
        fold_name = f"fold_{fold}"
        fold_path = os.path.join(
            model_path,
            fold_name,
        )
        validation_path = os.path.join(
            fold_path,
            "validation",
        )
        evaluation_path = os.path.join(
            validation_path,
            "evaluation.json",
        )

        if not os.path.isdir(fold_path):
            raise FileNotFoundError(
                f"Fold {fold_path} is not available. "
                "Please train the model first."
            )

        if not os.path.isdir(validation_path):
            raise FileNotFoundError(
                f"Validation folder {validation_path} "
                "is not available. "
                "Please validate the model first."
            )

        if not os.path.isfile(evaluation_path):
            raise FileNotFoundError(
                f"Evaluation {evaluation_path} "
                "is not available. "
                "Please validate the model first."
            )

        validation_paths[fold_name] = validation_path

        fold_evaluation_files = {
            os.path.basename(path)
            for path in glob.glob(
                os.path.join(validation_path, "evaluation_*.json")
            )
            if os.path.isfile(path)
        }
        evaluation_files.append(fold_evaluation_files)

    # evaluation.json is mandatory and always processed.
    common_evaluation_files = {"evaluation.json"}

    # Additional files are processed only if present in every fold.
    common_evaluation_files.update(
        set.intersection(*evaluation_files)
    )
    summary_holder = {}
    for evaluation_file in sorted(common_evaluation_files):
        print("Report for", evaluation_file)
        fold_paths = {
            fold_name: os.path.join(
                validation_path,
                evaluation_file,
            )
            for fold_name, validation_path in validation_paths.items()
        }

        result = KFoldResult.load(fold_paths)

        if evaluation_file == "evaluation.json":
            suffix = ""
        else:
            suffix = evaluation_file[
                     len("evaluation"):-len(".json")
                     ]

        metrics_path = os.path.join(
            output,
            f"kfold_metrics{suffix}.json",
        )
        report_path = os.path.join(
            output,
            f"kfold_metrics{suffix}.txt",
        )

        result.save_metrics_json(metrics_path)
        result.save_text_report(report_path)

        print(f"K-fold metrics written to {metrics_path}")
        print(f"K-fold report written to {report_path}")
        summary_holder[suffix] = metrics_path
    dice_table = make_fold_dice_table(summary_holder)
    with open(os.path.join(output, f"dice_summary.json"), "w") as f:
        f.write(str(dice_table))
    logger.info(f"Cross validation finished, results written to {output}")


def props(_):
    with open("/app/COMMIT_HASH", "r") as f:
        commit_hash = f.read().strip()

    try:
        nvidia_driver_version = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip().splitlines()[0]
    except (FileNotFoundError, subprocess.CalledProcessError):
        nvidia_driver_version = None

    properties = {
        "DATASET_PATH": os.getenv("cont_data_path"),
        "PREPROCESSED_PATH": os.getenv("cont_preproc_path"),
        "MODEL_PATH": os.getenv("cont_model_path"),
        "INPUT": os.getenv("cont_input_path"),
        "OUTPUT": os.getenv("cont_output_path"),
        "NUM_EPOCHS_RANGE": num_epochs_range,
        "MODEL_SIZES_RANGE": model_sizes_range,
        "COMMIT_HASH": commit_hash,
        "TORCH_VERSION": torch.__version__,
        "CUDA_VERSION": torch.version.cuda,
        "NVIDIA_DRIVER_VERSION": nvidia_driver_version,
        "CUDA_AVAILABLE": torch.cuda.is_available(),
        "FALLBACK_MODEL": "/archive/data/nnUNet_results/Dataset313_Carotide_more_AiPAD/nnUNetTrainerMuonNesterov3en4_500__nnUNetResEncUNetLPlans_torchres__3d_fullres"
    }

    print(json.dumps(properties, indent=4))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", force=True)
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands", required=True)

    parser_props = subparsers.add_parser("props", help="Properties")
    parser_props.set_defaults(func=props)

    parser_inference = subparsers.add_parser("inference", help="Do inference")
    parser_inference.add_argument("-fold", type=str, help="Fold", default="0")
    parser_inference.add_argument("-device", type=str, help="CUDA device index", default=0)
    parser_inference.add_argument("-step_size", type=float, default=float(os.getenv("nnUNet_step_size", "0.5")))
    parser_inference.add_argument("-inference_mode", type=str, default="slow", choices=["slow", "fast"])
    parser_inference.set_defaults(func=inference, input=os.getenv("cont_input_path"),
                                  output=os.getenv("cont_output_path"))

    parser_preprocess = subparsers.add_parser("preprocess", help="Do preprocessing")
    parser_preprocess.add_argument("-num_workers", type=int, default=4,
                                   help="Number of parallel processes for preprocessing")
    parser_preprocess.add_argument("-model_size", type=int, help="Model size in VRAM", default=24,
                                   choices=model_sizes_range)
    parser_preprocess.set_defaults(func=preprocess)

    parser_train = subparsers.add_parser("train", help="Do training")
    parser_train.add_argument("-fold", type=str, help="Fold", default="0")
    parser_train.add_argument("-device", type=str, help="CUDA device index", default=0)
    parser_train.add_argument("-num_epochs", type=str, help="Number of epochs", default=1000, choices=num_epochs_range)
    parser_train.set_defaults(func=train)

    parser_train = subparsers.add_parser("validate", help="Do validation for existing training")
    parser_train.add_argument("-fold", type=str, help="Fold", default="0")
    parser_train.add_argument("-device", type=str, help="CUDA device index", default=0)
    parser_train.add_argument("-num_epochs", type=str, help="Number of epochs", default=1000, choices=num_epochs_range)
    parser_train.set_defaults(func=validate)

    parser_train = subparsers.add_parser("cross_validate", help="Do validation for existing training")
    parser_train.add_argument("-device", type=str, help="CUDA device index", default="0")
    parser_train.add_argument("-num_epochs", type=str, help="Number of epochs", default=1000, choices=num_epochs_range)
    parser_train.set_defaults(func=cross_validate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
