n_gpu=$(( $(echo $1 | tr -cd , | wc -c) + 1))

if [ $((256 % $n_gpu)) -ne 0 ]; then
    echo "Batch size of 256 is not divisible by number of GPUs: ${n_gpu}. Exiting"
    exit 1
fi

CUDA_VISIBLE_DEVICES=$1 python -m torch.distributed.launch --nproc_per_node=${n_gpu} train_mcnc_distrib.py \
    --gen-config configs/r18_lora/$2x_reduction.yaml \
    --model resnet18 --sched-type plateau \
    --n-trials 3 \
    --dataset in100 \
    --data-path $3 \
    --lr 0.01 \
    --output-path $4 \
    --batch-size 256 \
    --lora \
    --lora-rank 64