# Configurations
per_device_batch_size=2
nproc_per_node=8
gradient_accumulation_step=1
max_length_token=4096
total_train_batch_size=$(( $per_device_batch_size * $nproc_per_node * $gradient_accumulation_step ))

# Model and Data Paths (Please modify according to your setup)
model_path=
dataset_path=
output_path=
# Training Script
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=$nproc_per_node \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift sft \
    --model $model_path \
    --model_type 'qwen2_5'\
    --train_type full \
    --num_train_epochs 5 \
    --dataset $dataset_path \
    --freeze_parameters "lm_head" "model" \
    --trainable_parameters "model.mtp_layers" "model.enorm" "model.hnorm" "model.eh_proj" "model.shared_head" "model.shared_head.norm" \
    --torch_dtype bfloat16 \
    --per_device_train_batch_size $per_device_batch_size \
    --per_device_eval_batch_size $per_device_batch_size \
    --learning_rate 5e-5 \
    --gradient_accumulation_steps $gradient_accumulation_step \
    --eval_steps 10000 \
    --save_steps 10000 \
    --save_total_limit 3 \
    --logging_steps 5 \
    --max_length $max_length_token \
    --truncation_strategy 'delete' \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 8 \
    --dataset_num_proc 8 \
    --output_dir $output_path   \
    --temperature 0.8 \
    --report_to wandb