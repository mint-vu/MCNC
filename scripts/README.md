## Compression of Vision Transformer Architectures

Due to hyperparameter differences between compression rates, we provide a separate script for each. To recreate results for a specific architecture and compression rate, simply run the appropriate script with the following arguments: 
1. Comma delimited CUDA GPU IDs 
2. Path to ImageNet-100 dataset
3. Directory to store results. 

Below, we show an example of reproducing results on ViT-Ti with 5% of the total parameters across 4 GPUs:

``
./scripts/run_in100_vit_ti_20x_reduction.sh 0,1,2,3 ./imagenet-100 ./results/vit-ti/20x_reduction
``

## Compression of ResNet Architectures

We provide separate scripts for each dataset, architecture, and whether or not our method is combined with LoRA. To reproduce results, simply run the appropriate script with the following arguments:
1. Comma delimited CUDA GPU IDs 
2. Compression rate as an integer (E.g. 20 for a model with 5% of the original parameters)
3. Directory to store results.

Below, we show an example of reproducing results on reparameterizing LoRA on ResNet-18 with 1% of the total parameters across 4 GPUs:

``
./scripts/run_in100_r18_lora.sh 0,1,2,3 100 ./results/vit-ti/100x_reduction
``