from torchvision.transforms.functional import pil_to_tensor
from torchvision.datasets import MNIST, FashionMNIST
from torch.utils.data import DataLoader, DistributedSampler
import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.distributed as dist
import numpy as np
import tqdm
import os
import argparse
from timm.models.vision_transformer import VisionTransformer
from functools import reduce, partial
from timm.data import Mixup
from timm.scheduler import CosineLRScheduler
from utils import load_imagenet_100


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
        print(f"test accuracy: {test_acc}")
        return test_acc
    else:
        return 0.0


def transform_sample(x):
    return x.squeeze().flatten().float()


def load_dataset(model_type, **kwargs):
    return load_imagenet_100(data_path=kwargs['data_path']), 100


def run_trial(model_type, sched_type, data_path, epochs, 
              lr, batch_size, use_mixup, local_rank, output_path):
    global n_sections

    (train_ds, test_ds), n_classes = load_dataset(model_type=model_type, data_path=data_path)

    if model_type == 'vit_ti':
        model = VisionTransformer(
            num_classes=n_classes, patch_size=16, embed_dim=192, depth=12, num_heads=3, mlp_ratio=4, qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6), drop_path_rate=0.1).cuda()
    elif model_type == 'vit_s':
        model = VisionTransformer(
            num_classes=n_classes, patch_size=16, embed_dim=384, depth=12, num_heads=6, mlp_ratio=4, qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6), drop_path_rate=0.1).cuda()
    else:
        raise 'Invalid model type'

    
    model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    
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

    optimizer = optim.AdamW(params=model.parameters(), lr=lr)

    if sched_type == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer=optimizer, factor=0.5, patience=4, threshold=1e-6)
    elif sched_type == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer=optimizer, step_size=50, gamma=0.5)
    elif sched_type == 'cosine':
        # scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=epochs, eta_min=1e-6)
        scheduler = CosineLRScheduler(optimizer, t_initial=epochs, warmup_t=5, warmup_lr_init=1e-6)
    else:
        raise 'Invalide scheduler type'
    losses_per_epoch = []
    for i in range(epochs):
        total_loss = 0.0
        train_sampler.set_epoch(i)
        for x, y in tqdm.tqdm(train_dl, disable=dist.get_rank() != 0):
            x = x.cuda()
            y = y.cuda()

            if use_mixup:
                x, y = mixup_fn(x, y)

            logits = model(x)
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
            test_acc = eval_model(test_dl, model)
            # print(f"epoch: {i}, train acc: {train_acc}, test acc: {test_acc}")
            print(f"epoch: {i}, test acc: {test_acc}")
        if sched_type == 'plateau':
            scheduler.step(total_loss)
        elif sched_type == 'cosine':
            scheduler.step(i)
        else:
            scheduler.step()
    train_acc = eval_model(train_dl, model)
    test_acc = eval_model(test_dl, model)
    print(f"Final train acc: {train_acc}, test acc: {test_acc}")

    if dist.get_rank() == 0:
        torch.save(model.module.state_dict(), os.path.join(output_path, 'baseline.pth'))

    return train_acc, test_acc, losses_per_epoch


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, choices=['vit_ti', 'vit_s'])
    parser.add_argument('--sched-type', type=str, choices=['plateau', 'step', 'cosine'], default='plateau')
    parser.add_argument('--n-trials', type=int, default=3)
    parser.add_argument('--data-path', type=str, default='./imagenet-100')
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--local_rank', '--local-rank', type=int, required=True)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--mixup', action='store_true')
    parser.add_argument('--output-path', type=str)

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
        train_acc, test_acc, losses_per_epoch = run_trial(args.model, args.sched_type, 
                                                                    args.data_path,
                                                                    args.epochs, args.lr, batch_size_per_proc, 
                                                                    args.mixup, args.local_rank, args.output_path)
        train_accs.append(train_acc)
        test_accs.append(test_acc)

        if dist.get_rank() == 0:
            with open(os.path.join(output_path, f"trial-{i}-acc.txt"), "w+") as f:
                f.write(str(train_acc) + "\n")
                f.write(str(test_acc) + "\n")
            with open(os.path.join(output_path, f"trial-{i}-loss.txt"), "w+") as f:
                for loss in losses_per_epoch:
                    f.write(f"{loss}\n")
    if dist.get_rank() == 0:
        with open(os.path.join(output_path, f"Acc.txt"), "w+") as f:
            f.write(str(np.array(train_accs).mean()) + '\n')
            f.write(str(np.array(train_accs).std()) + '\n')
            f.write(str(np.array(test_accs).mean()) + '\n')
            f.write(str(np.array(test_accs).std()) + '\n')
    print(f"average train acc: {np.array(train_accs).mean()}, std: {np.array(train_accs).std()}")
    print(f"average test acc: {np.array(test_accs).mean()}, std: {np.array(test_accs).std()}")
