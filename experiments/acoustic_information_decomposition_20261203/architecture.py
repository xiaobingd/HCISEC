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
    def __init__(self, width, multiscale, attentive=False, downsample=False):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(147,width,3,padding=1),nn.GELU())
        self.blocks = nn.ModuleList(TemporalBlock(width,d,multiscale) for d in (1,2,4))
        self.merge = nn.Conv1d(3*width,64,1)
        self.head = nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,39))
        self.downsample = downsample
        with torch.random.fork_rng(devices=[]):
            self.pool = AttentiveStatistics() if attentive else None

    def forward(self, x, valid):
        mask = valid[:,None]
        weight = mask / mask.sum(2,keepdim=True).clamp_min(1)
        h = self.stem(x * mask)
        levels = []
        for index, block in enumerate(self.blocks):
            if self.downsample and index == 1:
                # Group adjacent frames using the valid-frame count as the denominator.
                count = nn.functional.avg_pool1d(mask.float(),2,ceil_mode=True)
                h = nn.functional.avg_pool1d(h*mask,2,ceil_mode=True)/count.clamp_min(.5)
                mask = count > 0
                weight = mask / mask.sum(2,keepdim=True).clamp_min(1)
            h = block(h * mask, weight)
            levels.append(h.repeat_interleave(2,dim=2)[:,:,:x.shape[2]]
                          if self.downsample and index else h)
        y = self.merge(torch.cat(levels,dim=1))
        if self.pool is not None:
            return self.head(self.pool(y,valid))
        weight = valid[:,None] / valid.sum(1,keepdim=True)[:,None].clamp_min(1)
        mean = (y*weight).sum(2)
        std = ((y-mean[:,:,None]).square().mul(weight).sum(2)+1e-6).sqrt()
        return self.head(torch.cat((mean,std),dim=1))


class LocalConsistencyCNN(nn.Module):
    """Pool short ACC segments and the whole window from one convolution pass."""
    def __init__(self):
        super().__init__()
        from objective import Predictor
        original = Predictor('P3')
        self.backbone, self.head = original.backbone, original.head

    def _pool(self, frames, valid):
        weight = valid[:,None].float()
        weight = weight / weight.sum(2,keepdim=True).clamp_min(1)
        mean = (frames*weight).sum(2)
        std = ((frames-mean[:,:,None]).square().mul(weight).sum(2)+1e-6).sqrt()
        return self.head(torch.cat((mean,std),dim=1))

    def forward(self, x, valid, segments=False):
        frames = self.backbone(x)
        whole = self._pool(frames,valid)
        if not segments:
            return whole
        portions = tuple(zip(frames.tensor_split(4,dim=2),valid.tensor_split(4,dim=1)))
        local = torch.stack([self._pool(h,v) for h,v in portions],dim=1)
        usable = torch.stack([v.sum(1) >= 10 for _,v in portions],dim=1)
        return whole, local, usable


def model_for(architecture):
    if architecture == 'redim_time':
        return ResidualPredictor(64,True,downsample=True)
    if architecture == 'fine_local':
        return LocalConsistencyCNN()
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
