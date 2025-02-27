import torch
import torch.nn as nn
import numpy as np
import math


class MCNC_Layer_LoRA_Conv2d(nn.Module):
    def __init__(self, to_wrap, lora_rank):
        super().__init__()
        self.to_wrap = to_wrap
        self.lora_rank = lora_rank

        if type(to_wrap) is nn.Conv2d:
            self.out_channels, self.in_channels, self.kernel_size_1, self.kernel_size_2 = to_wrap.weight.size()
            self.lora_A_size = lora_rank * self.kernel_size_1 * self.in_channels
            self.lora_B_size = lora_rank * self.kernel_size_2 * self.out_channels
        self.total_params_weight = self.lora_A_size + self.lora_B_size
        self.lora_A = nn.Parameter(torch.zeros(self.kernel_size_1 * self.in_channels, lora_rank), requires_grad=False)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.to_wrap.original_weight = self.to_wrap.weight
        del self.to_wrap.weight
        # not setting lora_B as it's initialized to zero and frozen

        self.total_params_bias = 0
        if hasattr(self.to_wrap, 'bias') and self.to_wrap.bias is not None:
            self.to_wrap.original_bias = self.to_wrap.bias
            del self.to_wrap.bias
            self.total_params_bias = torch.numel(self.to_wrap.original_bias)
        for p in self.to_wrap.parameters():
            p.requires_grad = False
        
    def set_weights_biases(self, generated_params):
        flattened_params = generated_params.flatten()
        start_index = 0

        lora_A = self.lora_A + flattened_params[:self.lora_A_size].view(self.lora_A.shape)
        start_index += self.lora_A_size
        lora_B = flattened_params[start_index:start_index + self.lora_B_size].view(self.lora_rank, self.out_channels * self.kernel_size_2)
        start_index += self.lora_B_size

        self.to_wrap.weight = self.to_wrap.original_weight + (lora_A @ lora_B).view(self.to_wrap.original_weight.shape)

        if self.total_params_bias > 0:
            self.to_wrap.bias = flattened_params[start_index:start_index + self.total_params_bias].view(self.to_wrap.original_bias.size()) + self.to_wrap.original_bias

    def forward(self, *args, **kwargs):
        return self.to_wrap(*args, **kwargs)


class MCNC_Layer_LoRA(nn.Module):
    def __init__(self, to_wrap, lora_rank):
        super().__init__()
        self.to_wrap = to_wrap
        self.lora_rank = lora_rank

        self.out_features, self.in_features = to_wrap.weight.size()
        self.lora_A_size = lora_rank * self.out_features
        self.lora_B_size = lora_rank * self.in_features
        self.total_params_weight = self.lora_A_size + self.lora_B_size
        self.lora_B = nn.Parameter(torch.zeros(lora_rank, self.in_features), requires_grad=False)
        nn.init.kaiming_uniform_(self.lora_B, a=math.sqrt(5))

        self.to_wrap.original_weight = self.to_wrap.weight
        del self.to_wrap.weight

        self.total_params_bias = 0
        if hasattr(self.to_wrap, 'bias') and self.to_wrap.bias is not None:
            self.to_wrap.original_bias = self.to_wrap.bias
            del self.to_wrap.bias
            self.total_params_bias = torch.numel(self.to_wrap.original_bias)
        for p in self.to_wrap.parameters():
            p.requires_grad = False
        
    def set_weights_biases(self, generated_params):
        flattened_params = generated_params.flatten()
        start_index = 0

        lora_B = self.lora_B + flattened_params[:self.lora_B_size].view(self.lora_B.shape)
        start_index += self.lora_B_size
        lora_A = flattened_params[start_index:start_index + self.lora_A_size].view(self.out_features, self.lora_rank)
        start_index += self.lora_A_size

        self.to_wrap.weight = self.to_wrap.original_weight + lora_A @ lora_B
        if self.total_params_bias > 0:
            self.to_wrap.bias = flattened_params[start_index:start_index + self.total_params_bias].view(self.to_wrap.original_bias.size()) + self.to_wrap.original_bias

    def forward(self, *args, **kwargs):
        return self.to_wrap(*args, **kwargs)


class MCNC_Layer(nn.Module):
    def __init__(self, to_wrap):
        super().__init__()
        self.to_wrap = to_wrap
        self.to_wrap.original_weight = self.to_wrap.weight
        del self.to_wrap.weight
        self.total_params_weight = torch.numel(self.to_wrap.original_weight)
        self.total_params_bias = 0
        if hasattr(self.to_wrap, 'bias') and self.to_wrap.bias is not None:
            self.to_wrap.original_bias = self.to_wrap.bias
            del self.to_wrap.bias
            self.total_params_bias = torch.numel(self.to_wrap.original_bias)
        for p in self.to_wrap.parameters():
            p.requires_grad = False
        
    def set_weights_biases(self, generated_params):
        flattened_params = generated_params.flatten()
        self.to_wrap.weight = flattened_params[:self.total_params_weight].view(self.to_wrap.original_weight.size()) + self.to_wrap.original_weight
        if self.total_params_bias > 0:
            self.to_wrap.bias = flattened_params[self.total_params_weight:self.total_params_weight + self.total_params_bias].view(self.to_wrap.original_bias.size()) + self.to_wrap.original_bias

    def forward(self, *args, **kwargs):
        return self.to_wrap(*args, **kwargs)

class MCNC_Wrapper(nn.Module):
    def __init__(self, model, generator, exclude_modules=set(), normalize=False, use_lora=False, lora_rank=1):
        super().__init__()
        self.model = model
        self.generator = generator
        for p in self.generator.parameters():
            p.requires_grad = False
        self.normalize = normalize
        self.mcnc_layers = nn.ModuleList()
        module_update_dict = {}
        for n, m in model.named_modules():
            if m in exclude_modules:
                continue
            if hasattr(m, 'weight'):
                if use_lora:
                    if type(m) is nn.Conv2d:
                        mcnc_layer = MCNC_Layer_LoRA_Conv2d(m, lora_rank)
                    else:
                        mcnc_layer = MCNC_Layer_LoRA(m, lora_rank)
                else:
                    mcnc_layer = MCNC_Layer(m)
                module_update_dict[n] = mcnc_layer
                self.mcnc_layers.append(mcnc_layer)
        for n in module_update_dict:
            parents = n.split('.')
            parent = model
            for p in parents[:-1]:
                try:
                    parent_as_int = int(p)
                    parent = parent[parent_as_int]
                except:
                    parent = getattr(parent, p)
            try:
                parent_as_int = int(parents[-1])
                parent[parent_as_int] = module_update_dict[n]
            except:
                setattr(parent, parents[-1], module_update_dict[n])
        self.gen_in = generator.architecture[0]
        self.gen_size = generator.architecture[-1]
        self.n_k = sum([int(np.ceil((ml.total_params_weight + ml.total_params_bias) / self.gen_size)) for ml in self.mcnc_layers])
        self.k = torch.nn.Parameter(torch.zeros(self.n_k, self.gen_in), requires_grad=True)
        self.a = torch.nn.Parameter(torch.ones(self.n_k, 1), requires_grad=True)

    def forward(self, x):
        generated_weights = self.generator(self.k.view(-1, self.gen_in)).view(-1, self.gen_size)
        if self.normalize:
            generated_weights = generated_weights / (torch.linalg.norm(generated_weights, dim=1) + 1e-5).unsqueeze(-1)
        generated_weights = generated_weights * self.a
        weight_start_index = 0
        for ml in self.mcnc_layers:
            ml.set_weights_biases(generated_weights[weight_start_index:, :])
            weight_start_index += int(np.ceil((ml.total_params_weight + ml.total_params_bias) / self.gen_size))
        
        return self.model(x)