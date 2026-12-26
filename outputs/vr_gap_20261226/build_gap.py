from pathlib import Path
s=Path('seen.py').read_text()
s=s[:s.index('        if arm==\'A1\':')]+"""        assert np.array_equal(u[j],np.repeat(np.arange(1,11),4))
        assert len(np.unique(j))==40 and (w[j].reshape(10,4)==w[j[:4]]).all()
        assert w[j[0]]==w[j[1]]!=w[j[2]]==w[j[3]]
        h=m.head[2]
        m.head[2]=nn.Identity()
        hidden=m(x[j],valid[j])
        m.head[2]=h
        z=F.normalize(hidden,dim=1).view(10,4,64).transpose(0,1)
        same=z@z[[1,0,3,2]].transpose(1,2)
        cross=z@z[[3,2,1,0]].transpose(1,2)
        labels=torch.arange(10,device=x.device).repeat(4)
        loss=sum(F.cross_entropy(16*t.reshape(40,10),labels) for t in (same,cross))/2
        def margin(t):
            return t.diagonal(dim1=1,dim2=2)-t.masked_fill(torch.eye(10,device=x.device,dtype=torch.bool),-2).amax(2)
        if arm in ('G1','G3','G4','G5'):
            a=margin(same).detach()
            loss=loss+((a>0)*F.relu(a-margin(cross))).mean()
        if arm in ('G2','G3','G4','G5'):
            ok=mask[j]
            p=h(hidden)[ok]
            t=target[j][ok]
            loss=loss+.5*(F.huber_loss(p[:,:7],t[:,:7])+F.huber_loss(p[:,7:],t[:,7:]))
"""+s[s.index('        loss.backward()'):]
s=s.replace("['A3','A4']","['G4','G5']").replace("arm=='A3'","arm=='G4'").replace("('A0','A2','A5','A6','A1','A3','A4')","('G0','G3','G1','G2','G4','G5')")
s=s.replace('target=torch.tensor(y)','target=torch.tensor(y).cuda();m.cuda();x=x.cuda();valid=valid.cuda()').replace('return m.eval()','return m.cpu().eval()').replace('torch.save(m.state_dict()', 'torch.save(m.cpu().state_dict()')
s=s.replace("f'{arm}_","f'gap_out/{arm}_")
Path('gap_out').mkdir(exist_ok=True)
Path('gap_out/experiment.py').write_text(s)
