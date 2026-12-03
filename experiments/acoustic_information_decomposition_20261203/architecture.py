"""Compact temporal residual predictors with matched pooling and heads."""
import torch
from torch import nn


class AttentiveStatistics(nn.Module):
    """Learn a bounded blend of uniform and context-dependent frame weights."""
    def __init__(self):
        super().__init__()
        self.attention = nn.Sequential(nn.Conv1d(192,16,1),nn.Tanh(),nn.Conv1d(16,4,1))
        nn.init.zeros_(self.attention[-1].weight)
        nn.init.zeros_(self.attention[-1].bias)

    def forward(self, frames, valid):
        mask = valid[:,None]
        uniform = mask / mask.sum(2,keepdim=True).clamp_min(1)
        mean = (frames*uniform).sum(2,keepdim=True)
        std = ((frames-mean).square().mul(uniform).sum(2,keepdim=True)+1e-6).sqrt()
        context = torch.cat((frames,mean.expand_as(frames),std.expand_as(frames)),dim=1)
        logits = self.attention(context).masked_fill(~mask,-1e4)
        learned = logits.softmax(2).repeat_interleave(16,dim=1)
        weight = (.5*uniform+.5*learned)*mask
        pooled = (frames*weight).sum(2)
        spread = ((frames-pooled[:,:,None]).square().mul(weight).sum(2)+1e-6).sqrt()
        return torch.cat((pooled,spread),dim=1)


class AttentiveCNN(nn.Module):
    def __init__(self):
        super().__init__()
        from objective import Predictor

        base = Predictor('P3')
        self.backbone = base.backbone
        self.head = base.head
        with torch.random.fork_rng(devices=[]):
            self.pool = AttentiveStatistics()

    def forward(self, x, valid):
        return self.head(self.pool(self.backbone(x),valid))


class FrequencyTemporalCNN(nn.Module):
    """Apply local frequency convolution before the unchanged temporal CNN."""
    def __init__(self):
        super().__init__()
        from objective import Predictor

        self.temporal = Predictor('P3')
        # 49 bins become 16 contiguous frequency locations, each with 9 channels.
        self.frequency = nn.Sequential(nn.Conv2d(3,9,(5,1),stride=(3,1),
                                                  padding=(1,0)),nn.GELU())
        self.project = nn.Conv1d(144,147,1,groups=3)

    def forward(self, x, valid):
        spec = x.reshape(x.shape[0],3,49,x.shape[-1])
        frames = self.frequency(spec).flatten(1,2)
        return self.temporal(self.project(frames),valid)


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
    def __init__(self, width, multiscale, attentive=False):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(147,width,3,padding=1),nn.GELU())
        self.blocks = nn.ModuleList(TemporalBlock(width,d,multiscale) for d in (1,2,4))
        self.merge = nn.Conv1d(3*width,64,1)
        self.head = nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,39))
        with torch.random.fork_rng(devices=[]):
            self.pool = AttentiveStatistics() if attentive else None

    def forward(self, x, valid):
        mask = valid[:,None]
        weight = mask / mask.sum(2,keepdim=True).clamp_min(1)
        h = self.stem(x * mask)
        levels = []
        for block in self.blocks:
            h = block(h * mask, weight)
            levels.append(h)
        y = self.merge(torch.cat(levels,dim=1))
        if self.pool is not None:
            return self.head(self.pool(y,valid))
        mean = (y*weight).sum(2)
        std = ((y-mean[:,:,None]).square().mul(weight).sum(2)+1e-6).sqrt()
        return self.head(torch.cat((mean,std),dim=1))


def model_for(architecture):
    if architecture == 'frequency_cnn':
        return FrequencyTemporalCNN()
    if architecture == 'attention_cnn':
        return AttentiveCNN()
    if architecture == 'attention_multiscale':
        return ResidualPredictor(64,True,attentive=True)
    if architecture == 'multiscale':
        return ResidualPredictor(64,True)
    # The 58-channel control is within 1% of the multiscale parameter count.
    return ResidualPredictor(58,False)
