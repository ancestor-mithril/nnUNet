import argparse
import os
import shutil


def entry_point():
    parser = argparse.ArgumentParser()
    parser.add_argument("-docker_app", type=str, required=True,
                        help="Folder in which to create the docker app")
    parser.add_argument("-base_docker_image", type=str, required=False, default="nnunet-base:py313-cu132",
                        help="Base docker image. Old was cuda12.9:py3.13_torch2.8.0")
    args = parser.parse_args()

    if os.path.isdir(args.docker_app) and len(os.listdir(args.docker_app)) != 0:
        raise RuntimeError(f"Folder {args.docker_app} is not empty")

    os.makedirs(args.docker_app, exist_ok=True)
    shutil.copy(os.path.join(os.path.dirname(__file__), "entry_point.py"), os.path.join(args.docker_app, "entry_point.py"))

    dockerfile = f"""
FROM {args.base_docker_image}

ENV nnUNet_dataset=100
ENV nnUNet_plans=nnUNetResEncUNetLPlans_torchres
ENV nnUNet_trainer=nnUNetTrainerMuon
ENV nnUNet_conf=3d_fullres
ENV nnUNet_step_size=0.45
ENV nnUNet_disable_tta=0

ENV copy_elision=1
# We should not ignore inf
ENV IGNORE_INF=0
ENV PERF_LOGGER=1
ENV num_val_iterations_per_epoch=1
ENV nn_resampling_nn=0
ENV nnUNet_n_proc_DA=10

ENV nnUNet_raw=/app/nnUNet_raw
ENV nnUNet_results=/app/nnUNet_results
ENV nnUNet_preprocessed=/app/nnUNet_preprocessed
ENV cont_data_path=${{nnUNet_raw}}/Dataset100_A
ENV cont_preproc_path=${{nnUNet_preprocessed}}/Dataset100_A
ENV cont_model_path=${{nnUNet_results}}/Dataset100_A/${{nnUNet_trainer}}__${{nnUNet_plans}}__${{nnUNet_conf}}
ENV cont_input_path=/app/input
ENV cont_output_path=/app/output
ENV nnUNet_stop_first_epoch=0

WORKDIR /app

RUN mkdir -p /app/input /app/output ${{cont_data_path}} ${{cont_model_path}} ${{cont_preproc_path}} /home/jovyan && \
    chmod 777 /app/output && \
    chmod 777 /home/jovyan && \
    chmod 777 ${{cont_preproc_path}} && \
    chmod 777 ${{cont_model_path}} && \
    pip install numpy==2.6.0 timed-decorator dice-score-3d prettytable 'git+https://github.com/fii-optim-lab/label-metrics.git' && \
    pip uninstall nnunetv2 --yes && \
    pip install 'git+https://github.com/ancestor-mithril/nnUNet.git@master' --no-cache-dir && \
    COMMIT_HASH=$(git ls-remote "https://github.com/ancestor-mithril/nnUNet.git" "refs/heads/new" | awk '{{print $1}}') && \
    echo "$COMMIT_HASH" > /app/COMMIT_HASH

COPY entry_point.py /app

ENTRYPOINT ["python", "entry_point.py"]
    """
    with open(os.path.join(args.docker_app, "Dockerfile"), "w") as f:
        f.write(dockerfile.strip() + "\n")


if __name__ == "__main__":
    entry_point()

# git pull && pip install . && rm ../uaic_docker/* && nnUNetv2_create_docker -docker_app ../uaic_docker/
# docker build -t uaic_docker:v3 . --no-cache
