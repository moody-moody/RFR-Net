import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride, bias=True, norm=False, relu=True, transpose=False):
        super(BasicConv, self).__init__()
        if bias and norm:
            bias = False

        padding = kernel_size // 2
        layers = list()
        if transpose:
            padding = kernel_size // 2 -1
            layers.append(nn.ConvTranspose2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        else:
            layers.append(
                nn.Conv2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        if norm:
            groups = min(32, out_channel)
            layers.append(nn.GroupNorm(groups, out_channel))
        if relu:
            layers.append(nn.GELU())
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)

# 深度可分离卷积
class DepthwiseConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, padding=0, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size=kernel_size, padding=padding, groups=in_ch, bias=bias)
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=bias)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.relu(self.pointwise(self.depthwise(x)))


class ResidualAttentionBlock(nn.Module):
    def __init__(self, channel, use_rgca=True, use_dpca=True):
        super(ResidualAttentionBlock, self).__init__()

        self.use_rgca = use_rgca
        self.use_dpca = use_dpca

        self.conv = nn.Conv2d(channel, channel, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)

        if self.use_dpca:
            self.attn = DualPoolECA(channel)
        else:
            self.attn = nn.Identity()

    def forward(self, x):
        if not self.use_rgca:
            return x

        y = self.conv(x)
        y = self.relu(y)
        y = self.attn(y)   # 如果 w/o DPCA，这里就是 Identity
        out = x + y
        return out


class ResBlock(nn.Module):
    def __init__(self, in_channel, out_channel, filter=False):
        super(ResBlock, self).__init__()
        self.main = nn.Sequential(
            BasicConv(in_channel, out_channel, kernel_size=3, stride=1, relu=True),
            DeepPoolLayer(in_channel, out_channel) if filter else nn.Identity(),
            BasicConv(out_channel, out_channel, kernel_size=3, stride=1, relu=False)
        )

    def forward(self, x):
        return self.main(x) + x

class DeepPoolLayer(nn.Module):
    def __init__(self, k, k_out):
        super(DeepPoolLayer, self).__init__()
        self.pools_sizes = [8,4,2] # 确定池化尺寸，对输入进行下采样

        dilation = [7, 9, 11]

        pools, convs, dynas = [],[],[]
        for j, i in enumerate(self.pools_sizes):
            # 将输入按i下采样，从而得到不同分辨率的特征
            pools.append(nn.AvgPool2d(kernel_size=i, stride=i))
            # k->k:保持通道不变；同时使用3*3卷积
            convs.append(nn.Conv2d(k, k, 3, 1, 1, bias=False)) # 3*3卷积
            # 多形态卷积模块：输入输出通道保持k，根据输入自适应生成卷积核组合，从而在同一尺度上捕捉不同形状/方向的细节
            dynas.append(MultiShapeKernel(dim=k, kernel_size=3, dilation=dilation[j]))
        self.pools = nn.ModuleList(pools)
        self.convs = nn.ModuleList(convs)
        self.dynas = nn.ModuleList(dynas)
        self.relu = nn.GELU()
        # 最后卷积部分：将累计的特征（通道k）映射到k_out，保留padding=1保持空间大小不变
        self.conv_sum = nn.Conv2d(k, k_out, 3, 1, 1, bias=False)

    def forward(self, x):
        x_size = x.size()
        resl = x
        for i in range(len(self.pools_sizes)):
            if i == 0:
                y = self.dynas[i](self.convs[i](self.pools[i](x)))
            else:
                y = self.dynas[i](self.convs[i](self.pools[i](x)+y_up))
            # 元素相加
            resl = torch.add(resl, F.interpolate(y, x_size[2:], mode='bilinear', align_corners=True))
            if i != len(self.pools_sizes)-1:
                # 进行上采样，例如从H/8->H/4
                y_up = F.interpolate(y, scale_factor=2, mode='bilinear', align_corners=True)
        resl = self.relu(resl)
        resl = self.conv_sum(resl)

        return resl

class ECA(nn.Module):
    def __init__(self, channel, gamma=2, b=1):
        super(ECA, self).__init__()
        t = int(abs((math.log(channel, 2) + b) / gamma))
        k = t if t % 2 else t + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, 1, c)
        y = self.conv(y)
        y = self.sigmoid(y).view(b, c, 1, 1)
        return y

class DualPoolECA(nn.Module):
    def __init__(self, channel, gamma=2, b=1):
        super(DualPoolECA, self).__init__()
        self.eca = ECA(channel, gamma, b)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.conv = nn.Conv2d(
            2 * channel,
            channel,
            kernel_size=1,
            bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x2 = x
        gap_out = self.avg_pool(x2)
        gmp_out = self.max_pool(x2)

        concat_out = torch.cat([gap_out, gmp_out], dim=1)
        weight1 = self.sigmoid(self.conv(concat_out))
        x_stage1 = x2 * weight1

        weight2 = self.eca(x_stage1)
        out = x2 * weight2

        return out

class dynamic_frequency_filter(nn.Module):
    def __init__(self, inchannels, kernel_size=3, dilation=1, stride=1, group=8, mid_ratio=4):
        super(dynamic_frequency_filter, self).__init__()
        self.stride = stride
        self.kernel_size = kernel_size
        self.group = group
        self.dilation = dilation
        self.inchannels = inchannels

        self.low_conv = nn.Conv2d(inchannels, inchannels * kernel_size**2, kernel_size=1, bias=False)
        out_channels = inchannels * kernel_size ** 2
        groups = min(32, out_channels)
        self.bn = nn.GroupNorm(groups, out_channels)
        self.act = nn.Tanh()
        self.lamb_l = nn.Parameter(torch.zeros(inchannels), requires_grad=True)
        self.inside_all = nn.Parameter(torch.zeros(inchannels, 1, 1), requires_grad=True)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.pad = nn.ReflectionPad2d(dilation * (kernel_size - 1) // 2)

        lo = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        hi_h = torch.tensor([[-0.5, -0.5], [0.5, 0.5]], dtype=torch.float32)
        hi_v = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]], dtype=torch.float32)
        hi_d = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
        self.register_buffer('haar_hi_h', hi_h[None, None, :, :].repeat(inchannels, 1, 1, 1))
        self.register_buffer('haar_hi_v', hi_v[None, None, :, :].repeat(inchannels, 1, 1, 1))
        self.register_buffer('haar_hi_d', hi_d[None, None, :, :].repeat(inchannels, 1, 1, 1))
        self.hf_reduce = nn.Conv2d(3 * inchannels, inchannels, kernel_size=1, bias=False)

        mid_ch = max(8, inchannels // mid_ratio)
        self.mscale_conv1 = DepthwiseConv(inchannels, mid_ch, kernel_size=1, padding=0)
        self.mscale_conv3 = DepthwiseConv(inchannels, mid_ch, kernel_size=3, padding=1)
        self.mscale_conv5 = DepthwiseConv(inchannels, mid_ch, kernel_size=5, padding=2)
        self.mscale_act = nn.ReLU(inplace=False)

        self.attn = DualPoolECA(inchannels)

        self.fuse = nn.Conv2d(mid_ch * 3 + inchannels, inchannels, kernel_size=1, bias=False)

    def dwt_decompose(self, x):
        stride = 2
        LH = F.conv2d(x, self.haar_hi_h, stride=stride, groups=self.inchannels)
        HL = F.conv2d(x, self.haar_hi_v, stride=stride, groups=self.inchannels)
        HH = F.conv2d(x, self.haar_hi_d, stride=stride, groups=self.inchannels)
        hf = torch.cat([LH, HL, HH], dim=1)
        return hf

    def forward(self, x):
        n, c, h, w = x.shape
        identity = x

        low_filter = F.adaptive_avg_pool2d(x, (1, 1))
        low_filter = self.low_conv(low_filter)
        low_filter = self.bn(low_filter)
        x_unfold = F.unfold(self.pad(x), kernel_size=self.kernel_size, dilation=self.dilation).view(n, self.group, c // self.group, self.kernel_size**2, h * w)
        lf = low_filter.view(n, self.group, c // self.group, self.kernel_size**2, 1)
        lf = lf.expand(-1, -1, -1, -1, h * w)
        lf = self.act(lf)
        low_out = torch.sum(x_unfold * lf, dim=3).view(n, c, h, w)
        low_out = low_out * (self.inside_all + 1.0) - self.inside_all * self.gap(identity)
        low_out = low_out * self.lamb_l[None, :, None, None]

        hf = self.dwt_decompose(identity)
        hf = self.hf_reduce(hf)
        hf = F.relu(hf, inplace=True)
        s1 = self.mscale_act(self.mscale_conv1(hf))
        s3 = self.mscale_act(self.mscale_conv3(hf))
        s5 = self.mscale_act(self.mscale_conv5(hf))
        s = torch.cat([s1, s3, s5], dim=1)
        s_attn = self.attn(hf)
        fused = torch.cat([s, s_attn], dim=1)
        fused = self.fuse(fused)
        fused = F.relu(fused, inplace=True)
        high_out = F.interpolate(fused, size=(h, w), mode='bilinear', align_corners=False)

        return low_out + high_out

class cubic_attention(nn.Module):
    def __init__(self, dim, group, dilation, kernel) -> None:
        super().__init__()
        self.H_spatial_att = spatial_strip_att(dim, dilation=dilation, group=group, kernel=kernel)
        self.W_spatial_att = spatial_strip_att(dim, dilation=dilation, group=group, kernel=kernel, H=False)
        self.gamma = nn.Parameter(torch.zeros(dim,1,1))
        self.beta = nn.Parameter(torch.ones(dim,1,1))

    def forward(self, x):
        out = self.H_spatial_att(x)
        out = self.W_spatial_att(out)
        return self.gamma * out + x * self.beta

class spatial_strip_att(nn.Module):
    def __init__(self, dim, kernel=3, dilation=1, group=2, H=True) -> None:
        super().__init__()

        self.k = kernel # 卷积核
        pad = dilation*(kernel-1) // 2 # pad = 1
        self.kernel = (1, kernel) if H else (kernel, 1)
        self.padding = (kernel//2, 1) if H else (1, kernel//2)
        self.dilation = dilation
        self.group = group
        self.pad = nn.ReflectionPad2d((pad, pad, 0, 0)) if H else nn.ReflectionPad2d((0, 0, pad, pad))
        self.conv = nn.Conv2d(dim, group*kernel, kernel_size=1, stride=1, bias=False)
        self.ap = nn.AdaptiveAvgPool2d((1, 1))
        self.filter_act = nn.Tanh()
        self.inside_all = nn.Parameter(torch.zeros(dim,1,1), requires_grad=True)
        self.lamb_l = nn.Parameter(torch.zeros(dim), requires_grad=True)
        self.lamb_h = nn.Parameter(torch.zeros(dim), requires_grad=True)

        gap_kernel = (None,1) if H else (1, None)
        self.gap = nn.AdaptiveAvgPool2d(gap_kernel)

    def forward(self, x):
        identity_input = x.clone()

        filter = self.ap(x)
        filter = self.conv(filter)

        n, c, h, w = x.shape
        x = F.unfold(self.pad(x), kernel_size=self.kernel, dilation=self.dilation)
        x = x.reshape(n, self.group, c//self.group, self.k, h*w)

        n, c1, p, q = filter.shape
        filter = filter.reshape(n, c1//self.k, self.k, p*q).unsqueeze(2)
        filter = self.filter_act(filter)

        out = torch.sum(x * filter, dim=3).reshape(n, c, h, w)
        out_low = out * (self.inside_all + 1.) - self.inside_all * self.gap(identity_input)
        out_low = out_low * self.lamb_l[None,:,None,None]

        out_high = identity_input * (self.lamb_h[None,:,None,None]+1.)

        return out_low + out_high


class MultiShapeKernel(nn.Module):
    def __init__(self, dim, kernel_size=3, dilation=1, group=8):
        super().__init__()

        self.square_att = dynamic_frequency_filter(inchannels=dim, dilation=dilation, group=group, kernel_size=kernel_size)
        self.strip_att = cubic_attention(dim, group=group, dilation=dilation, kernel=kernel_size)

    def forward(self, x):

        x1 = self.strip_att(x) # DRA模块
        x2 = self.square_att(x) # DSA模块

        return x1+x2


