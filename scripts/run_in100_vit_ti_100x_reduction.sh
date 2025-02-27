n_gpu=$(( $(echo $1 | tr -cd , | wc -c) + 1))

if [ $((256 % $n_gpu)) -ne 0 ]; then
    echo "Batch size of 256 is not divisible by number of GPUs: ${n_gpu}. Exiting"
    exit 1
fi

CUDA_VISIBLE_DEVICES=$1 python -m torch.distributed.launch --nproc_per_node=${n_gpu} train_mcnc_distrib.py \
    --gen-config configs/100x_reduction.yaml \
    --model vit_ti \
    --sched-type cosine \
    --n-trials 1 \
    --dataset in100 \
    --data-path $2 \
    --epochs 800 \
    --lr 0.01 \
    --batch-size 256 \
    --output-path $3 \
    --normalize