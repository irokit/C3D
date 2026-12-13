#!/bin/bash
# Main reproduction: iblip_vicuna-7b, PGD eps=8/20 steps on LLM output
#   train SVM on vqav2_ref_5000 (7 probe questions), test on vqav2_1000
set -e
cd /data/jqg/pip
source .venv/bin/activate
export PIP_DTYPE=fp16
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export LD_LIBRARY_PATH=$PWD/.venv/lib/python3.10/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
NGPU=${NGPU:-2}
PORT=${MASTER_PORT:-29611}
RUN="python -m torch.distributed.run --nproc_per_node=$NGPU --master_port=$PORT"
MODEL=/data/jqg/huggingface_model
IMG=/data/jqg/image_dir/coco_val2014

echo "=== STEP 1: attack vqav2_ref_5000 ==="
$RUN attack_vqa.py --lvlm_root $MODEL --lvlm iblip_vicuna-7b \
  --annotation_file vqav2_ref_5000.json --image_root $IMG \
  --attack_method pgd --attack_position llm --pgd_steps 20 --pgd_eps 8 --pgd_lr 2

echo "=== STEP 2: attack vqav2_1000 ==="
$RUN attack_vqa.py --lvlm_root $MODEL --lvlm iblip_vicuna-7b \
  --annotation_file vqav2_1000.json --image_root $IMG \
  --attack_method pgd --attack_position llm --pgd_steps 20 --pgd_eps 8 --pgd_lr 2

echo "=== STEP 3: dump attention (ref_5000) ==="
$RUN dump_attention.py --lvlm_root $MODEL --lvlm iblip_vicuna-7b \
  --image_dir output_dir/iblip_vicuna-7b/pgd_2_8_20_llm_vqav2_ref_5000 \
  --question_list ./question_list.json

echo "=== STEP 4: dump attention (vqav2_1000) ==="
$RUN dump_attention.py --lvlm_root $MODEL --lvlm iblip_vicuna-7b \
  --image_dir output_dir/iblip_vicuna-7b/pgd_2_8_20_llm_vqav2_1000 \
  --question_list ./question_list.json

echo "=== STEP 5: train SVM ==="
mv output_dir/iblip_vicuna-7b/pgd_2_8_20_llm_vqav2_ref_5000/attention_map_index0 \
   output_dir/iblip_vicuna-7b/pgd_2_8_20_llm_vqav2_ref_5000/attention_map
python train_svm.py --work_dir output_dir/iblip_vicuna-7b/pgd_2_8_20_llm_vqav2_ref_5000 --question_index -1

echo "=== STEP 6: test SVM on vqav2_1000 ==="
mv output_dir/iblip_vicuna-7b/pgd_2_8_20_llm_vqav2_1000/attention_map_index0 \
   output_dir/iblip_vicuna-7b/pgd_2_8_20_llm_vqav2_1000/attention_map
python test_svm.py --work_dir output_dir/iblip_vicuna-7b/pgd_2_8_20_llm_vqav2_1000 \
  --svm_dir output_dir/iblip_vicuna-7b/pgd_2_8_20_llm_vqav2_ref_5000/svm
echo "=== ALL DONE ==="
