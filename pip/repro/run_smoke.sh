#!/bin/bash
# Smoke test: 12 VQA samples, 1 GPU, InstructBLIP vicuna-7b, PGD attack on LLM output
set -e
cd /data/jqg/pip
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
source .venv/bin/activate
export LD_LIBRARY_PATH=$PWD/.venv/lib/python3.10/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
RUN="python -m torch.distributed.run --nproc_per_node=1 --master_port=${MASTER_PORT:-29515}"
$RUN attack_vqa.py \
  --lvlm_root /data/jqg/huggingface_model \
  --lvlm iblip_vicuna-7b \
  --annotation_file smoke_12.json \
  --image_root /data/jqg/image_dir/coco_val2014 \
  --attack_method pgd --attack_position llm \
  --pgd_steps ${PGD_STEPS:-3} --pgd_eps 8 --pgd_lr 2
$RUN dump_attention.py \
  --lvlm_root /data/jqg/huggingface_model \
  --lvlm iblip_vicuna-7b \
  --image_dir output_dir/iblip_vicuna-7b/pgd_2_8_${PGD_STEPS:-3}_llm_smoke_12 \
  --question_list ./question_list.json
python train_svm.py --work_dir output_dir/iblip_vicuna-7b/pgd_2_8_${PGD_STEPS:-3}_llm_smoke_12 --question_index -1
python test_svm.py --work_dir output_dir/iblip_vicuna-7b/pgd_2_8_${PGD_STEPS:-3}_llm_smoke_12 --svm_dir output_dir/iblip_vicuna-7b/pgd_2_8_${PGD_STEPS:-3}_llm_smoke_12/svm
