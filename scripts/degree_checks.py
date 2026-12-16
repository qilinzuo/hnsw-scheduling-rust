"""Invocation invariants for E13-E17."""
CAPS = (8,12,16,24,32,48)
BATCHES = CAPS+(64,)
ARMS = ['Original']+[f'B{b}' for b in BATCHES]+['Static','Dynamic','Probe','Copy16']


def check_degree(calls, degree):
    if len(calls)!=len(ARMS) or calls[0]!=(0,0,0) or calls[3]!=calls[-1]:
        raise ValueError('controls')
    matched = calls[1+CAPS.index(degree)]
    total = sum(x*y for x,y in zip(matched,(1,2,4)))
    for name,(s,p,q) in zip(ARMS[1:],calls[1:]):
        if min(s,p,q)<0 or s+2*p+4*q!=total:
            raise ValueError('work changed')
        if name in ('Static','Dynamic','Probe') or (name.startswith('B') and int(name[1:])>=degree):
            if (s,p,q)!=matched:
                raise ValueError('one-list counts')
    for i,a in enumerate(BATCHES,1):
        for j,b in enumerate(BATCHES,1):
            if b%a==0 and (calls[j][2]<calls[i][2] or calls[j][0]>calls[i][0]):
                raise ValueError('merged chunks')
