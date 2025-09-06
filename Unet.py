
from model import DownSample, DoubleConv, UpSample
import torch
import torch.nn as nn
import torch.nn.functional as F



class UNetPlusPlus(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()


        self.down1 = DownSample(in_channels, 64)
        self.down2 = DownSample(64, 128)
        self.down3 = DownSample(128, 256)
        self.down4 = DownSample(256, 512)


        self.bottleneck = nn.Sequential(
            DoubleConv(512, 1024),
            ChannelAttention(1024))


        self.residual_path = nn.Sequential(
            nn.Conv2d(512, 1024, kernel_size=1, bias=False),
            nn.GroupNorm(32, 1024),
            nn.LeakyReLU(0.2)
        )


        self.res_scale = nn.Parameter(torch.tensor(1.0))


        self.gh_conv = nn.Conv2d(512, 1024, kernel_size=1)
        self.gh_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(512, 1024, kernel_size=1),
            nn.Sigmoid()
        )


        self._init_weights()


        self.up_layers = nn.ModuleDict({
            'up_01': UpSample(128, 64),
            'up_11': UpSample(256, 128),
            'up_21': UpSample(512, 256),
            'up_31': UpSample(1024, 512),
            'up_02': UpSample(128, 64),
            'up_12': UpSample(256, 128),
            'up_22': UpSample(512, 256),
            'up_03': UpSample(128, 64),
            'up_13': UpSample(256, 128),
            'up_04': UpSample(128, 64)
        })

        self.final = nn.Conv2d(64, num_classes, kernel_size=1)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu', a=0.2)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.01)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


        nn.init.constant_(self.res_scale, 0.3)

    def forward(self, x):

        x0_0, p0 = self.down1(x)
        x1_0, p1 = self.down2(p0)
        x2_0, p2 = self.down3(p1)
        x3_0, p3 = self.down4(p2)


        main_path = self.bottleneck(p3)


        gh_transform = self.gh_conv(p3)
        gh_gate = self.gh_gate(p3)
        highway = gh_gate * gh_transform


        residual = self.residual_path(p3)
        if residual.size() != main_path.size():
            residual = F.interpolate(residual, size=main_path.size()[2:],
                                     mode='bilinear', align_corners=True)


        x4_0 = main_path + self.res_scale * residual + highway


        x0_1 = self.up_layers['up_01'](x1_0, x0_0)
        x1_1 = self.up_layers['up_11'](x2_0, x1_0)
        x2_1 = self.up_layers['up_21'](x3_0, x2_0)
        x3_1 = self.up_layers['up_31'](x4_0, x3_0)
        x0_2 = self.up_layers['up_02'](x1_1, x0_0)
        x1_2 = self.up_layers['up_12'](x2_1, x1_0)
        x2_2 = self.up_layers['up_22'](x3_1, x2_0)
        x0_3 = self.up_layers['up_03'](x1_2, x0_0)
        x1_3 = self.up_layers['up_13'](x2_2, x1_0)
        x0_4 = self.up_layers['up_04'](x1_3, x0_0)

        return self.final(x0_4)


class ChannelAttention(nn.Module):


    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channels = channels
        self.reduction = reduction

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.shared_fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.LeakyReLU(0.2),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()


        self.avg_weight = nn.Parameter(torch.tensor(0.5))
        self.max_weight = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        avg_out = self.shared_fc(self.avg_pool(x))
        max_out = self.shared_fc(self.max_pool(x))


        weights = torch.softmax(torch.stack([self.avg_weight, self.max_weight]), 0)
        out = weights[0] * avg_out + weights[1] * max_out

        return x * self.sigmoid(out)
