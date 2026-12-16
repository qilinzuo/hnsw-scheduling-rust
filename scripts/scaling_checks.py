"""Verify Packed schedule counts on both narrow and wide graphs."""
BATCHES = (4,8,16,32)
KERNELS = ('W2','W4','Mix')
ARMS = ['Original']+[f'B{b}{k}' for b in BATCHES for k in KERNELS]+['Copy16Mix']


def check_scaling(calls, degree, trace, prior):
    if len(calls)!=len(ARMS) or calls[0]!=(0,0,0) or calls[9]!=calls[13]:
        raise ValueError('scaling controls')
    total = calls[1][0]+2*calls[1][1]
    if degree==16:
        if calls[7:10]!=calls[10:13]:
            raise ValueError('B32 crossed an M16 list')
        if total!=sum(k*trace[f'h{k}'] for k in range(9)):
            raise ValueError('historical total')
        if calls[5][2]!=sum((k//4)*trace[f'h{k}'] for k in range(9)):
            raise ValueError('historical quads')
        for i in [1,4,7]:
            r = prior[ARMS[i]]
            if calls[i]!=(int(r['singles']),int(r['pairs']),0):
                raise ValueError('historical pairs')
    previous = (0,0)
    for i in range(1,13,3):
        pair,quad,mix = calls[i:i+3]
        for s,p,q in (pair,quad,mix):
            if min(s,p,q)<0 or s+2*p+4*q!=total:
                raise ValueError('kernel conservation')
        if pair[2] or quad[1] or mix!=(pair[0],pair[1]-2*quad[2],quad[2]):
            raise ValueError('tail decomposition')
        if pair[1]<previous[0] or quad[2]<previous[1]:
            raise ValueError('lost full groups')
        previous = (pair[1],quad[2])
