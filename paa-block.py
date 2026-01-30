# Ultralytics YOLO 🚀, AGPL-3.0 license
"""Block modules."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.utils.torch_utils import fuse_conv_and_bn

from .conv import Conv, DWConv, GhostConv, LightConv, RepConv, autopad
from .transformer import TransformerBlock


#################################### PAA  start ##################################

class PAA(nn.Module):
    def __init__(self, dim=64, strip_kernels=[7, 11, 21], square=80):
        """
        参数设置情况：
        1. 80x80: 64,  [7, 11, 21], 80, 2
        2. 40x40: 128, [5, 7, 11],  40, 4
        3. 20x20: 256, [3, 5, 7],   20, 8
        """
        super(PAA, self).__init__()

        self.q1 = nn.Conv1d(dim, dim, strip_kernels[0], padding=strip_kernels[0] // 2, groups=dim, bias=False)
        self.q2 = nn.Conv1d(dim, dim, strip_kernels[1], padding=strip_kernels[1] // 2, groups=dim, bias=False)
        self.q3 = nn.Conv1d(dim, dim, strip_kernels[2], padding=strip_kernels[2] // 2, groups=dim, bias=False)

        self.square = square
        self.linear = nn.Sequential(
            nn.Linear(square, square * 4, bias=False),
            nn.Linear(square * 4, square, bias=False)
        )

        self.project_out = nn.Sequential(nn.Conv1d(dim, dim, 3, padding=1, groups=dim, bias=False),
                                         nn.GroupNorm(num_groups=16, num_channels=dim),
                                         nn.Sigmoid())

        ratio = 2
        self.ffn = nn.Sequential(
            # nn.Conv2d(dim * 2, dim, 1),
            Conv(dim * 2, dim, 3, 1, 1)
            # ln(dim),
            # nn.Conv2d(dim, dim * ratio, 1),
            # nn.BatchNorm2d(dim * ratio),
            # nn.SiLU(inplace=True),
            # nn.Conv2d(dim * ratio, dim * ratio, 3, 1, 1, groups=dim * ratio, bias=False),
            # nn.BatchNorm2d(dim * ratio),
            # nn.SiLU(inplace=True),
            # nn.Conv2d(dim * ratio, dim, 1),
            # nn.BatchNorm2d(dim),
            # nn.SiLU(inplace=True),
        )

    def forward(self, x):
        b, c, h, w = x.shape
        x_h = torch.mean(x, dim=3, keepdim=True).view(b, c, h)
        x_w = torch.mean(x, dim=2, keepdim=True).view(b, c, w)
        x_h_strip = self.project_out(self.q1(x_h) + self.q2(x_h) + self.q3(x_h)).view(b, c, h, 1)
        x_w_strip = self.project_out(self.q1(x_w) + self.q2(x_w) + self.q3(x_w)).view(b, c, 1, w)

        # print(linear)
        x_t = F.interpolate(x, size=(self.square, self.square), mode='bilinear', align_corners=True)
        x_t_h = torch.mean(x_t, dim=3, keepdim=True).view(b, c, self.square)
        x_t_w = torch.mean(x_t, dim=2, keepdim=True).view(b, c, self.square)
        x_h_linear = self.linear(x_t_h).view(b, c, self.square, 1)
        x_w_linear = self.linear(x_t_w).view(b, c, 1, self.square)
        x_h_linear = self.project_out(
            F.interpolate(x_h_linear, size=(h, 1), mode='bilinear', align_corners=True).view(b, c, h)).view(b, c, h, 1)
        x_w_linear = self.project_out(
            F.interpolate(x_w_linear, size=(1, w), mode='bilinear', align_corners=True).view(b, c, w)).view(b, c, 1, w)

        x_strip = x * x_h_strip * x_w_strip
        x_linear = x * x_h_linear * x_w_linear

        # 拼接这两部分
        x_attn = torch.cat((x_strip, x_linear), dim=1)
        out = self.ffn(x_attn)

        return out


class BottleneckPAA(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5, strip_kernels=[7, 11, 21], square=80):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.cv3 = PAA(c_, strip_kernels, square)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        # return x + self.cv2(self.cv1(self.cv3(x))) if self.add else self.cv2(self.cv1(self.cv3(x)))
        return x + self.cv2(self.cv3(self.cv1(x))) if self.add else self.cv2(self.cv3(self.cv1(x)))
        # return x + self.cv2(self.cv3(x)) if self.add else self.cv2(self.cv3(x))


class C2fPAA(C2f):
    def __init__(self, c1, c2, n=1, shortcut=False, strip_kernels=[7, 11, 21], square=80, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            BottleneckPAA(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0, strip_kernels=strip_kernels,
                          square=square) for _ in range(n)
        )


class MANetPAA(nn.Module):

    def __init__(self, c1, c2, n=1, shortcut=False, p=1, kernel_size=3, s=1 ,g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv_first = Conv(c1, 2 * self.c, 1, 1)
        self.cv_final = Conv((4 + n) * self.c, c2, 1, s)
        self.m = nn.ModuleList(BottleneckPAA(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
        self.cv_block_1 = Conv(2 * self.c, self.c, 1, 1)
        dim_hid = int(p * 2 * self.c)
        self.cv_block_2 = nn.Sequential(Conv(2 * self.c, dim_hid, 1, 1), DWConv(dim_hid, dim_hid, kernel_size, 1),
                                      Conv(dim_hid, self.c, 1, 1))

    def forward(self, x):
        y = self.cv_first(x)
        y0 = self.cv_block_1(y)
        y1 = self.cv_block_2(y)
        y2, y3 = y.chunk(2, 1)
        y = list((y0, y1, y2, y3))
        y.extend(m(y[-1]) for m in self.m)

        return self.cv_final(torch.cat(y, 1))


class C3kPAA(C3):

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):

        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        # self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))
        self.m = nn.Sequential(*(BottleneckPAA(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))

class C3k2PAA(C2f):

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):

        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3kPAA(self.c, self.c, 2, shortcut, g) if c3k else BottleneckPAA(self.c, self.c, shortcut, g) for _ in range(n)
        )

class PPAABlock(nn.Module):

    def __init__(self, c, attn_ratio=0.5, num_heads=4, shortcut=True) -> None:
        """Initializes the PSABlock with attention and feed-forward layers for enhanced feature extraction."""
        super().__init__()

        # self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.paa = PAA(c, [7, 11, 21], 80)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.add = shortcut

    def forward(self, x):
        """Executes a forward pass through PSABlock, applying attention and feed-forward layers to the input tensor."""
        x = x + self.paa(x) if self.add else self.paa(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class C2PPAA(nn.Module):

    def __init__(self, c1, c2, n=1, e=0.5):
        """Initializes the C2PSA module with specified input/output channels, number of layers, and expansion ratio."""
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.m = nn.Sequential(*(PPAABlock(self.c, attn_ratio=0.5, num_heads=self.c // 64) for _ in range(n)))
        # self.m = nn.Sequential(*(PAA(self.c,[7, 11, 21], 80) for _ in range(n)))

    def forward(self, x):
        """Processes the input tensor 'x' through a series of PSA blocks and returns the transformed tensor."""
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))

#################################### PAA  end ##################################


######################################## Hyper-YOLO start ########################################

class MANet(nn.Module):

    def __init__(self, c1, c2, n=1, shortcut=False, p=1, kernel_size=3, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv_first = Conv(c1, 2 * self.c, 1, 1)
        self.cv_final = Conv((4 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
        self.cv_block_1 = Conv(2 * self.c, self.c, 1, 1)
        dim_hid = int(p * 2 * self.c)
        self.cv_block_2 = nn.Sequential(Conv(2 * self.c, dim_hid, 1, 1), DWConv(dim_hid, dim_hid, kernel_size, 1),
                                      Conv(dim_hid, self.c, 1, 1))

    def forward(self, x):
        y = self.cv_first(x)
        y0 = self.cv_block_1(y)
        y1 = self.cv_block_2(y)
        y2, y3 = y.chunk(2, 1)
        y = list((y0, y1, y2, y3))
        y.extend(m(y[-1]) for m in self.m)

        return self.cv_final(torch.cat(y, 1))


class MessageAgg(nn.Module):
    def __init__(self, agg_method="mean"):
        super().__init__()
        self.agg_method = agg_method

    def forward(self, X, path):
        """
            X: [n_node, dim]
            path: col(source) -> row(target)
        """
        X = torch.matmul(path, X)
        if self.agg_method == "mean":
            norm_out = 1 / torch.sum(path, dim=2, keepdim=True)
            norm_out[torch.isinf(norm_out)] = 0
            X = norm_out * X
            return X
        elif self.agg_method == "sum":
            pass
        return X

class HyPConv(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.fc = nn.Linear(c1, c2)
        self.v2e = MessageAgg(agg_method="mean")
        self.e2v = MessageAgg(agg_method="mean")

    def forward(self, x, H):
        x = self.fc(x)
        # v -> e
        E = self.v2e(x, H.transpose(1, 2).contiguous())
        # e -> v
        x = self.e2v(E, H)

        return x

class HyperComputeModule(nn.Module):
    def __init__(self, c1, c2, threshold):
        super().__init__()
        self.threshold = threshold
        self.hgconv = HyPConv(c1, c2)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        b, c, h, w = x.shape[0], x.shape[1], x.shape[2], x.shape[3]
        x = x.view(b, c, -1).transpose(1, 2).contiguous()
        feature = x.clone()
        distance = torch.cdist(feature, feature)
        hg = distance < self.threshold
        hg = hg.float().to(x.device).to(x.dtype)
        x = self.hgconv(x, hg).to(x.device).to(x.dtype) + x
        x = x.transpose(1, 2).contiguous().view(b, c, h, w)
        x = self.act(self.bn(x))

        return x

######################################## Hyper-YOLO end ########################################


class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize the CSP Bottleneck with given channels, number, shortcut, groups, and expansion values."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))