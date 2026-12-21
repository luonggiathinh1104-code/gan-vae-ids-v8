import hashlib
import numpy as np

def keys(raw,columns=None):
    a=np.asarray(raw,np.float32)
    if columns is not None:a=a[:,columns]
    a=np.ascontiguousarray(a.copy());a[a==0]=0
    return [hashlib.blake2b(row.tobytes(),digest_size=16).digest() for row in a]


def context_keys(raw,columns):
    # Closing a connection (FIN) is independent of an empty control-message
    # header. Project FIN only for valid zero-body PING/DISCONNECT contexts;
    # the actual network/scoring features remain unmodified.
    x=np.asarray(raw,np.float32).copy()
    empty=((x[:,42]==1)|(x[:,43]==1))&(x[:,34]==1)&(x[:,35]==0)&(x[:,55]==0)&(x[:,37]==1)&(x[:,36]==0)&(x[:,12]==2)
    x[empty,14]=0
    return keys(x,columns)

