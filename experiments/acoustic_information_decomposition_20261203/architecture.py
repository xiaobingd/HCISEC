"""Compact temporal residual predictors with matched pooling and heads."""
import torch
from torch import nn


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation, multiscale):
        super().__init__()
        self.multiscale = multiscale
        if multiscale:
            self.convs = nn.ModuleList(nn.Conv1d(width//4, width//4, 3, padding=dilation,
                                                 dilation=dilation) for _ in range(3))
            self.mix = nn.Conv1d(width, width, 1)
            self.squeeze = nn.Sequential(nn.Conv1d(width,16,1), nn.GELU(),
                                         nn.Conv1d(16,width,1), nn.Sigmoid())
        else:
            self.conv = nn.Conv1d(width,width,3,padding=dilation,dilation=dilation)
        self.activation = nn.GELU()

    def forward(self, x, weight):
        if self.multiscale:
            chunks = x.chunk(4, dim=1)
            outputs = [chunks[0]]
            for index, conv in enumerate(self.convs, 1):
                outputs.append(self.activation(conv(chunks[index]+outputs[-1])))
            update = self.mix(torch.cat(outputs, dim=1))
            update = update * self.squeeze((update*weight).sum(2,keepdim=True))
        else:
            update = self.conv(x)
        return self.activation(x+update)


class ResidualPredictor(nn.Module):
    def __init__(self, width, multiscale):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(147,width,3,padding=1),nn.GELU())
        self.blocks = nn.ModuleList(TemporalBlock(width,d,multiscale) for d in (1,2,4))
        self.merge = nn.Conv1d(3*width,64,1)
        self.head = nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,39))

    def forward(self, x, valid):
        mask = valid[:,None]
        weight = mask / mask.sum(2,keepdim=True).clamp_min(1)
        h = self.stem(x * mask)
        levels = []
        for block in self.blocks:
            h = block(h * mask, weight)
            levels.append(h)
        y = self.merge(torch.cat(levels,dim=1))
        mean = (y*weight).sum(2)
        std = ((y-mean[:,:,None]).square().mul(weight).sum(2)+1e-6).sqrt()
        return self.head(torch.cat((mean,std),dim=1))


def model_for(architecture):
    if architecture == 'multiscale':
        return ResidualPredictor(64,True)
    # The 58-channel control is within 1% of the multiscale parameter count.
    return ResidualPredictor(58,False)
