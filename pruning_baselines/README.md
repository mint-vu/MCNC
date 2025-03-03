Implementation of pruning methods are taken from **[LoSparse](https://github.com/yxli2123/LoSparse/tree/main)**.

To generate results with pruning methods, you will need to first train a ViT which will be pruned:

```
CUDA_VISIBLE_DEVICES=<your gpu IDs> python -m torch.distributed.launch --nproc_per_node=<number of GPUs> train_baseline.py --model <vit_s|vit_ti> --sched-type cosine --epochs 800 --n-trials 1 --lr 0.001 --output-path <directory to save model in> --data-path <path to ImageNet-100 dataset> --batch-size 1024 --mixup
```

This will save the model in the folder specified by `output-path`.

We provide separate scripts for pruning with and without MixUp/CutMix augmentations. The arguments are the same for both. We show how to run the script without MixUp/CutMix augmentations below:

```
./scripts/train_in100.sh <gpu id> <path to baseline model> <desired sparsity rate> <PLATON|Magnitude> <path to ImageNet-100 dataset> <vit_ti|vit_s>
```

