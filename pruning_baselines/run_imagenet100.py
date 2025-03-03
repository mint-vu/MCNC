# coding=utf-8
# Copyright 2021 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
""" Finetuning a 🤗 Transformers model for sequence classification on GLUE."""
import argparse
import json
import logging
import math
import os
import random
from pathlib import Path
from functools import partial

import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from timm.data import create_transform, Mixup
from timm.scheduler import CosineLRScheduler
from tqdm import tqdm

from timm.models.vision_transformer import VisionTransformer
import utils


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

    test_acc = (test_correct / test_total).cpu().item()
    print(f"test accuracy: {test_acc}")
    return test_acc


class GeneratorSettings:
    def __init__(self, n_hidden_layers, hidden_size):
        self.n_hidden_layers = n_hidden_layers
        self.hidden_size = hidden_size



def parse_args():
    parser = argparse.ArgumentParser(description="Finetune a transformers model on a text classification task")
    parser.add_argument(
        "--model_path",
        type=str,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
        required=True,
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the evaluation dataloader.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay to use.")
    parser.add_argument("--num_train_epochs", type=int, default=3, help="Total number of training epochs to perform.")
    parser.add_argument("--output_dir", type=str, default=None, help="Where to store the final model.")
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")

    #############################
    #    Experiment Argument    #
    #############################
    parser.add_argument("--initial_threshold",    type=float,  default=1.0)
    parser.add_argument("--final_threshold",      type=float,  default=0.1)
    parser.add_argument("--initial_warmup",       type=int,    default=1)
    parser.add_argument("--final_warmup",         type=int,    default=3)
    parser.add_argument("--warmup_steps",         type=int,    default=6400)
    parser.add_argument("--beta1",                type=float,  default=0.85)
    parser.add_argument("--beta2",                type=float,  default=1., help="disable uncertainty when 1.")
    parser.add_argument("--deltaT",               type=int,    default=10)
    parser.add_argument("--eval_checkpoint",      type=str,    default="No checkpoint", help="use this during the evaluation")
    parser.add_argument("--optimizer", type=str, choices=['adam', 'adamw', 'adamax', 'sgd'])
    parser.add_argument("--structured", action='store_true')
    parser.add_argument("--mixup", action='store_true')
    parser.add_argument("--pruner", type=str, default='PLATON', choices=['PLATON', 'Magnitude'])
    parser.add_argument("--arch", type=str, default='vit_ti', choices=['vit_ti', 'vit_s'])
    parser.add_argument("--data-path", type=str, required=True)
    parser.set_defaults(do_svd=True)

    args = parser.parse_args()

    return args


def main():
    args = parse_args()

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir, exist_ok=True)

    # See more about loading any type of standard or custom dataset at
    # https://huggingface.co/docs/datasets/loading_datasets.html.

    
    if args.arch == "vit_ti":
        model = VisionTransformer(patch_size=16, embed_dim=192, depth=12, num_heads=3, mlp_ratio=4, qkv_bias=True, 
                                  norm_layer=partial(nn.LayerNorm, eps=1e-6), num_classes=100)
    elif args.arch == 'vit_s':
        model = VisionTransformer(
                num_classes=100, patch_size=16, embed_dim=384, depth=12, num_heads=6, mlp_ratio=4, qkv_bias=True,
                norm_layer=partial(nn.LayerNorm, eps=1e-6))
    else:
        raise f"Invalid architecture {args.arch} given."
    model.load_state_dict(torch.load(args.model_path, map_location=torch.device("cuda")))
    model = model.cuda()
    
    ##################################
    #                                #
    #    STEP 1: Replace Matrices    #
    #                                #
    ##################################

    # Substitute weights with low rank matrix and sparse matrix
    allow_name = ["fc1", "fc2", "qkv", "proj", "head"]
    block_name = []

    utils.substitute_layer_weights(module=model,
                                allow_name=allow_name,
                                block_name=block_name,
                                parameter_ratio=0.0,
                                do_svd=True)
    model = model.cuda()

    train_dataset, eval_dataset = utils.load_imagenet_100(args.data_path)

    train_dataloader = DataLoader(
        train_dataset, shuffle=True, batch_size=args.per_device_train_batch_size, drop_last=True,
        pin_memory=True, num_workers=4
    )
    eval_dataloader = DataLoader(eval_dataset, batch_size=args.per_device_eval_batch_size, pin_memory=True, num_workers=4)

    test_acc = eval_model(eval_dataloader, model)
    train_acc = eval_model(train_dataloader, model)

    # Optimizer
    # Split weights in two groups, one with weight decay and the other not.
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    if args.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.learning_rate)
    elif args.optimizer == 'adamax':
        optimizer = torch.optim.Adamax(optimizer_grouped_parameters, lr=args.learning_rate)
    elif args.optimizer == 'adam':
        optimizer = torch.optim.Adam(optimizer_grouped_parameters, lr=args.learning_rate)
    elif args.optimizer == 'sgd':
        optimizer = torch.optim.SGD(optimizer_grouped_parameters, lr=args.learning_rate, momentum=0.9)
    else:
        raise 'Invalid optimizer'
    scheduler = CosineLRScheduler(optimizer=optimizer, t_initial=args.num_train_epochs, lr_min=1e-6, warmup_t=0, warmup_lr_init=0, warmup_prefix=False, t_in_epochs=True, noise_range_t=None)
    
    mixup_fn = Mixup(
        mixup_alpha=0.8, cutmix_alpha=1.0, cutmix_minmax=None,
        prob=1.0, switch_prob=0.5, mode='batch',
        label_smoothing=0.1, num_classes=100)

    max_steps = args.num_train_epochs * len(train_dataloader)
    ##################################
    #                                #
    #      STEP 2: Setup Pruner      #
    #                                #
    ##################################
    structured_method = "mean" if args.structured else None
    pruner = utils.Pruner(model=model,
                          args=args,
                          total_step=max_steps,
                          mask_param_name=['sparse'],
                          pruner_name=args.pruner,
                          structured_method=structured_method)

    completed_steps = 0
    for epoch in range(args.num_train_epochs):
        model.train()
        active_dataloader = train_dataloader
        total_loss = 0.0
        for batch, y in tqdm(active_dataloader):
            batch = batch.cuda()
            y = y.cuda()
            if args.mixup:
                batch, y = mixup_fn(batch, y)

            outputs = model(batch)
            loss = nn.functional.cross_entropy(outputs, y)
            loss.backward()
            # We keep track of the loss at each epoch
            total_loss += loss.detach().float()
            optimizer.step()
            ##################################
            #                                #
            # STEP 3: Prune During Training  #
            #                                #
            ##################################

            threshold, mask_threshold = pruner.update_and_pruning(model, completed_steps)

            optimizer.zero_grad()
            completed_steps += 1
        scheduler.step(epoch)
            

        test_acc = eval_model(eval_dataloader, model)
        # scheduler.step(epoch)
        print(f"epoch {epoch}: {test_acc}, Sparse threshold: {threshold}, loss: {total_loss}")


    if args.output_dir is not None:
        final_test_acc  = eval_model(eval_dataloader, model)
        with open(os.path.join(args.output_dir, "all_results.json"), "w") as f:
            json.dump({"in100_test_acc": final_test_acc}, f)


if __name__ == "__main__":
    main()
