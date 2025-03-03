

for lr in "0.0005" "0.0001" "8e-5"
do
    CUDA_VISIBLE_DEVICES=$1 python run_imagenet100.py --model_path $2 \
        --per_device_train_batch_size 128 \
        --per_device_eval_batch_size 128 \
        --optimizer adamw \
        --learning_rate ${lr} \
        --weight_decay 1e-2 \
        --num_train_epochs 20 \
        --output_dir ./results/$6_800_epochs/in100_pruned_$3_lr_${lr}_adamw_mixup_$4 \
        --initial_threshold 1.0 \
        --final_threshold $3 \
        --warmup_steps 1000 \
        --initial_warmup 1 \
        --final_warmup 12 \
        --beta1 0.85 \
        --beta2 0.95 \
        --mixup \
        --pruner $4 \
        --data-path $5 \
        --arch $6
done
