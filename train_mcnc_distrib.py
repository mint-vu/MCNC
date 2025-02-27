import torch.distributed
from torchvision.transforms.functional import pil_to_tensor
from torchvision.datasets import MNIST, FashionMNIST
from torch.utils.data import DataLoader, DistributedSampler
import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.distributed as dist
from utils import eval_model_classification, create_generator_from_config
from MLP import MLP
import numpy as np
import tqdm
import os
import argparse
from cifar10 import load_cifar10
from imagenet_100 import load_imagenet_100
from imagenet import load_imagenet
from cifar100 import load_cifar100
from models import resnet18, resnet56, resnet20
from timm.models.vision_transformer import VisionTransformer
from functools import reduce, partial
from timm.data import Mixup
from mcnc_wrapper import MCNC_Wrapper
from timm.scheduler import CosineLRScheduler


@torch.no_grad()
def eval_model(test_dl, model):
    model.eval()
    test_correct = torch.as_tensor(0.0).cuda()
    test_total = torch.as_tensor(0.0).cuda()
    for x, y in test_dl:
        x = x.cuda()
        y = y.cuda()
        pred = model(x)
        preds = torch.argmax(pred, dim=-1)
        test_correct += (preds == y).sum()
        test_total += torch.as_tensor(x.size(0)).cuda()

    model.train()

    torch.distributed.barrier()

    torch.distributed.reduce(test_correct, op=torch.distributed.ReduceOp.SUM, dst=0)
    torch.distributed.reduce(test_total, op=torch.distributed.ReduceOp.SUM, dst=0)

    if torch.distributed.get_rank() == 0:
        test_acc = (test_correct / test_total).cpu().item()
        # print(f"test accuracy: {test_acc}")
        return test_acc
    else:
        return 0.0


def transform_sample(x):
    return x.squeeze().flatten().float()


def load_mnist():
    transforms = [pil_to_tensor]
    transforms.append(transform_sample)
    transforms = torchvision.transforms.Compose(transforms)

    mnist_train = MNIST(root="./data", train=True, download=True, transform=transforms)
    mnist_test = MNIST(root="./data", train=False, download=False, transform=transforms)

    return mnist_train, mnist_test


def load_dataset(dataset, model_type, **kwargs):
    if dataset == 'in100':
        return load_imagenet_100(data_path=kwargs['data_path'], simple_augmentation=('vit' not in model_type)), 100
    elif dataset == 'in':
        return load_imagenet(data_path=kwargs['data_path'], simple_augmentation=('vit' not in model_type)), 1000
    elif dataset == 'cifar10':
        return load_cifar10(simple_augmentation=True), 10
    elif dataset == 'cifar100':
        return load_cifar100(simple_augmentation=True), 100
    elif dataset == 'mnist':
        return load_mnist(), 10
    else:
        raise "Invalid dataset"


def run_trial(model_type, gen_config, dataset, sched_type, data_path, use_lora, lora_rank, epochs, 
              normalize, lr, batch_size, use_mixup, mlp_hidden_dim, local_rank, output_path):
    global n_sections

    (train_ds, test_ds), n_classes = load_dataset(dataset=dataset, model_type=model_type, data_path=data_path)

    if model_type == 'resnet20':
        model = resnet20(num_classes=n_classes).cuda()
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        exclude_modules = [m for n, m in model.named_modules() if
                           'LayerNorm' in type(m).__name__ or 'BatchNorm' in type(m).__name__]
    elif model_type == 'resnet18':
        model = resnet18(num_classes=n_classes).cuda()
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        exclude_modules = [m for n, m in model.named_modules() if
                           'LayerNorm' in type(m).__name__ or 'BatchNorm' in type(m).__name__]
    elif model_type == 'resnet56':
        model = resnet56(num_classes=n_classes).cuda()
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        exclude_modules = [m for n, m in model.named_modules() if
                           'LayerNorm' in type(m).__name__ or 'BatchNorm' in type(m).__name__]
    elif model_type == 'vit_ti':
        model = VisionTransformer(
            num_classes=n_classes, patch_size=16, embed_dim=192, depth=12, num_heads=3, mlp_ratio=4, qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6)).cuda()
        exclude_modules = [m for n, m in model.named_modules() if
                           'LayerNorm' in type(m).__name__ or 'BatchNorm' in type(m).__name__ or 'LayerScale' in type(m).__name__]
    elif model_type == 'vit_s':
        model = VisionTransformer(
            num_classes=n_classes, patch_size=16, embed_dim=384, depth=12, num_heads=6, mlp_ratio=4, qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6)).cuda()
        exclude_modules = [m for n, m in model.named_modules() if
                           'LayerNorm' in type(m).__name__ or 'BatchNorm' in type(m).__name__ or 'LayerScale' in type(m).__name__]
    elif model_type == 'vit_b':
        model = VisionTransformer(
            num_classes=n_classes, patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6), drop_path_rate=0.1).cuda()
        exclude_modules = [m for n, m in model.named_modules() if
                           'LayerNorm' in type(m).__name__ or 'BatchNorm' in type(m).__name__ or 'LayerScale' in type(m).__name__]
    elif model_type == 'mlp':
        assert dataset == 'mnist'
        model = MLP(architecture=[784, mlp_hidden_dim, mlp_hidden_dim, 10], final_activation=nn.Identity())
        model = model.cuda()
    else:
        raise 'Invalid model type'
    generator = create_generator_from_config(gen_config)
    generator = generator.cuda()

    
    mcnc_model =  MCNC_Wrapper(model, generator, exclude_modules=exclude_modules, normalize=normalize, 
                               use_lora=use_lora, lora_rank=lora_rank).cuda()
    mcnc_model = nn.parallel.DistributedDataParallel(mcnc_model, device_ids=[local_rank])
    
    skip_last = True if use_mixup else False

    train_sampler = DistributedSampler(train_ds, shuffle=True)
    train_dl = DataLoader(train_ds, batch_size=batch_size, pin_memory=True, num_workers=4, drop_last=skip_last,
                          sampler=train_sampler)
    test_sampler = DistributedSampler(test_ds, shuffle=False)
    test_dl = DataLoader(test_ds, batch_size=batch_size, pin_memory=True, num_workers=4, sampler=test_sampler)
    

    mixup_fn = Mixup(
        mixup_alpha=0.8, cutmix_alpha=1.0, cutmix_minmax=None,
        prob=1.0, switch_prob=0.5, mode='batch',
        label_smoothing=0.1, num_classes=n_classes)

    optimizer = optim.Adam(params=mcnc_model.parameters(), lr=lr)

    if sched_type == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer=optimizer, factor=0.5, patience=4, threshold=1e-6)
    elif sched_type == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer=optimizer, step_size=50, gamma=0.5)
    elif sched_type == 'cosine':
        # scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=epochs, eta_min=1e-6)
        scheduler = CosineLRScheduler(optimizer, t_initial=epochs, warmup_t=5, warmup_lr_init=1e-6)
    else:
        raise 'Invalide scheduler type'
    n_params = torch.numel(mcnc_model.module.k) + torch.numel(mcnc_model.module.a)
    n_total_trainable = sum([torch.numel(p) for p in mcnc_model.parameters() if p.requires_grad])
    print(f"Trainable params: {n_total_trainable}, MCNC params: {n_params}")
    losses_per_epoch = []
    for i in range(epochs):
        total_loss = 0.0
        train_sampler.set_epoch(i)
        for x, y in tqdm.tqdm(train_dl, disable=dist.get_rank() != 0):
            x = x.cuda()
            y = y.cuda()

            if use_mixup:
                x, y = mixup_fn(x, y)

            logits = mcnc_model(x)
            loss = F.cross_entropy(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.detach().cpu().item() * y.size(0) # if mixup is enabled, will be slightly off due to dropping the last batch
        total_loss = torch.as_tensor(total_loss, device=torch.device("cuda"))
        torch.distributed.all_reduce(total_loss, op=torch.distributed.ReduceOp.SUM)
        total_loss = total_loss.cpu().item()
        total_loss = total_loss / len(train_ds)
        print(f"loss epoch {i}: {total_loss}")
        losses_per_epoch.append(total_loss / len(train_dl))
        if (i + 1) % 5 == 0:
            test_acc = eval_model(test_dl, mcnc_model)
            # print(f"epoch: {i}, train acc: {train_acc}, test acc: {test_acc}")
            print(f"epoch: {i}, test acc: {test_acc}")
        if sched_type == 'plateau':
            scheduler.step(total_loss)
        elif sched_type == 'cosine':
            scheduler.step(i)
        else:
            scheduler.step()
    train_acc = eval_model(train_dl, mcnc_model)
    test_acc = eval_model(test_dl, mcnc_model)
    print(f"Final train acc: {train_acc}, test acc: {test_acc}")

    if dist.get_rank() == 0:
        torch.save(mcnc_model.module.state_dict(), os.path.join(output_path, 'compressed_model.pth'))

    return train_acc, test_acc, losses_per_epoch, n_params


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gen-config', type=str)
    parser.add_argument('--model', type=str, choices=['resnet18', 'vit_ti', 'vit_s', 'vit_b', 'resnet20', 'resnet56', 'mlp'])
    parser.add_argument('--sched-type', type=str, choices=['plateau', 'step', 'cosine'], default='plateau')
    parser.add_argument('--n-trials', type=int, default=3)
    parser.add_argument('--dataset', type=str, choices=['in100', 'cifar10', 'cifar100', 'mnist', 'in'])
    parser.add_argument('--data-path', type=str, default='./imagenet-100')
    parser.add_argument('--lora', action='store_true')
    parser.add_argument('--lora-rank', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--normalize', action='store_true')
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--local_rank', '--local-rank', type=int, required=True)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--mixup', action='store_true')
    parser.add_argument('--output-path', type=str)
    parser.add_argument('--mlp-hidden-dim', type=int, default=256)

    args = parser.parse_args()
    torch.cuda.set_device(args.local_rank)

    torch.distributed.init_process_group(backend='nccl', init_method='env://')

    n_procs = torch.distributed.get_world_size()
    batch_size_per_proc = args.batch_size // n_procs
    print(f"Batch size per process: {batch_size_per_proc}")

    output_path = os.path.join(args.output_path)
    if dist.get_rank() == 0 and not os.path.exists(output_path):
        os.makedirs(output_path, exist_ok=True)

    train_accs = []
    test_accs = []
    for i in range(args.n_trials):
        train_acc, test_acc, losses_per_epoch, n_params = run_trial(args.model, args.gen_config, args.dataset, args.sched_type, 
                                                                    args.data_path, args.lora, args.lora_rank, 
                                                                    args.epochs, args.normalize, args.lr, batch_size_per_proc, 
                                                                    args.mixup, args.mlp_hidden_dim, args.local_rank, args.output_path)
        train_accs.append(train_acc)
        test_accs.append(test_acc)

        if dist.get_rank() == 0:
            with open(os.path.join(output_path, f"trial-{i}-acc.txt"), "w+") as f:
                f.write(str(train_acc) + "\n")
                f.write(str(test_acc) + "\n")
            with open(os.path.join(output_path, f"trial-{i}-loss.txt"), "w+") as f:
                for loss in losses_per_epoch:
                    f.write(f"{loss}\n")
            if i == 0:
                with open(os.path.join(output_path, "num_params.txt"), "w+") as f:
                    f.write(f"{n_params}\n")
    if dist.get_rank() == 0:
        with open(os.path.join(output_path, f"Acc.txt"), "w+") as f:
            f.write(str(np.array(train_accs).mean()) + '\n')
            f.write(str(np.array(train_accs).std()) + '\n')
            f.write(str(np.array(test_accs).mean()) + '\n')
            f.write(str(np.array(test_accs).std()) + '\n')
    print(f"average train acc: {np.array(train_accs).mean()}, std: {np.array(train_accs).std()}")
    print(f"average test acc: {np.array(test_accs).mean()}, std: {np.array(test_accs).std()}")
