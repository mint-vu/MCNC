Ensure `torch`, `tqdm`, and `timm` are installed. Then, you can compress using MCNC by executing the below command:

```
python train_mcnc.py --gen-config <path to yaml file containing generator options> --model <vit_s|vit_ti|resnet18|resnet20|resnet56|mlp> --sched-type <step|plateau|cosine> --epochs <> --n-trials <> --lr <> --cuda <> --output-path <> --dataset <in100|cifar10|cifar100|mnist> --data-path <only applicable for imagenet-100> --batch-size <> [--mixup] [--mlp-hidden-dim <>] [--lora] [--lora-rank <>]
```

Note that MNIST only works with mlp selected as the architecture.  An example yaml file is provided that defines a generator that can perform 100x compression. 
