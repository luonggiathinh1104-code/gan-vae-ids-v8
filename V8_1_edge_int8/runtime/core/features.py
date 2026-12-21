"""MQTT structural/window features. Labels and source identities never enter X."""
from runtime.paths import RUNTIME_DIR
import hashlib
import struct
import sys
from pathlib import Path
import dpkt
import numpy as np
from functools import lru_cache

HERE=RUNTIME_DIR
PROJECT=HERE.parent.parent
sys.path.insert(0,str(HERE/'vendor'))
from edge_clean_pcap_data import FEATURES as BASIC, packet_features

APP=['mqtt.present','mqtt.invalid_header','mqtt.remaining_length','mqtt.message_count',
     'mqtt.connect','mqtt.connack','mqtt.publish','mqtt.subscribe','mqtt.ping','mqtt.disconnect',
     'mqtt.other_control','mqtt.qos','mqtt.dup','mqtt.retain','mqtt.connect_flags',
     'mqtt.keepalive','mqtt.connack_error','mqtt.topic_length','mqtt.clientid_length',
     'mqtt.username_length','mqtt.password_length','mqtt.trailing_fragment']
AGG=['flow.packet_count','flow.payload_sum','flow.payload_mean','flow.payload_max','flow.payload_std',
     'flow.syn_fraction','flow.finrst_fraction','flow.empty_fraction','flow.mqtt_connect_count',
     'flow.connack_error_count','flow.invalid_count','flow.mqtt_publish_count',
     'flow.direction_balance','flow.unique_windows','flow.mqtt_message_count']
FEATURES=BASIC+APP+AGG


_UNPACK_H = struct.Struct('!H').unpack_from
_APP_LEN = len(APP)
_BASE_APP_LEN = len(BASIC) + len(APP)
_AGG_LEN = len(AGG)
_BASIC_LEN = len(BASIC)


def mqtt_structure(payload):
    v=np.zeros(_APP_LEN,dtype=np.float32)
    if not payload:return v
    pos=0;plen_tot=len(payload)
    while pos<plen_tot:
        b=payload[pos];kind=b>>4;flags=b&15
        if kind==0 or kind==15:
            v[1]=1;break
        length=0;mult=1;head=pos+1;finished=False
        for _ in range(4):
            if head>=plen_tot:break
            byte=payload[head];head+=1;length+=(byte&127)*mult;mult<<=7
            if not byte&128:finished=True;break
        if not finished:v[1]=1;v[-1]=1;break
        v[0]=1;v[2]=max(v[2],length);v[3]+=1
        expected=2 if kind in (6,8,10) else 0
        if kind!=3 and flags!=expected:v[1]=1
        if kind==3 and (flags>>1)&3==3:v[1]=1
        end=head+length;body=payload[head:min(end,plen_tot)]
        if end>plen_tot:v[-1]=1
        if kind==1:
            v[4]+=1
            try:
                plen=_UNPACK_H(body)[0]
                protocol=body[2:2+plen]
                if protocol not in (b'MQTT',b'MQIsdp'):v[1]=1
                cf=body[3+plen];v[14]=cf;v[15]=_UNPACK_H(body,4+plen)[0]
                if cf&1:v[1]=1
                cursor=6+plen
                def take():
                    nonlocal cursor
                    n=_UNPACK_H(body,cursor)[0];cursor+=2+n
                    if cursor>len(body):raise ValueError('Short MQTT field')
                    return n
                v[18]=take()
                if cf&4:take();take()
                if cf&128:v[19]=take()
                if cf&64:v[20]=take()
            except (IndexError,struct.error,ValueError):v[1]=1
        elif kind==2:
            v[5]+=1
            if len(body)>=2:v[16]+=body[1]!=0
            else:v[1]=1
        elif kind==3:
            v[6]+=1;v[11]=(flags>>1)&3;v[12]=bool(flags&8);v[13]=bool(flags&1)
            if len(body)>=2:
                v[17]=_UNPACK_H(body)[0]
                if v[17]+2>length:v[1]=1
        elif kind in (8,9):v[7]+=1
        elif kind in (12,13):v[8]+=1
        elif kind==14:v[9]+=1
        else:v[10]+=1
        if end<=pos:break
        pos=end
    return v


def record(buf,link):
    # Pure packet decoding is reused by inspector and stream. Each caller
    # owns its numeric array; later feature edits cannot alter cached bytes.
    from runtime.core.fast_packet import parse_packet_fast
    p=parse_packet_fast(buf if type(buf) is bytes else bytes(buf),int(link))
    return p.raw.copy(),p.flow,p.direction


def window_features(raw,flow,direction):
    raw=canonicalize(raw);out=np.zeros((len(raw),len(FEATURES)),np.float32)
    out[:,:_BASE_APP_LEN]=raw
    groups={}
    for i,k in enumerate(flow):
        kb=k if type(k) is bytes else bytes(k)
        g=groups.get(kb)
        if g is None:groups[kb]=[i]
        else:g.append(i)
    base_len=_BASIC_LEN
    agg_start=-_AGG_LEN
    for ids in groups.values():
        if len(ids)==1:
            i0=ids[0]
            r0=raw[i0]
            pl=r0[12]+r0[20]
            syn=r0[15]
            fin=r0[14];rst=r0[16]
            out[i0,agg_start:]=(
                1.0, pl, pl, pl, 0.0,
                syn, fin if fin>=rst else rst, 1.0 if pl==0 else 0.0,
                r0[base_len+4], r0[base_len+16], r0[base_len+1], r0[base_len+6],
                0.0, 1.0, r0[base_len+3],
            )
            continue
        ids=np.asarray(ids);r=raw[ids];n=len(r);payload=r[:,12]+r[:,20]
        app=r[:,base_len:]
        d=np.asarray(direction)[ids];p=float(d.mean())
        a=[n,payload.sum(),payload.mean(),payload.max(),payload.std(),r[:,15].mean(),
           np.maximum(r[:,14],r[:,16]).mean(),(payload==0).mean(),app[:,4].sum(),
           app[:,16].sum(),app[:,1].sum(),app[:,6].sum(),min(p,1-p)*2,
           len(np.unique(r[:,13])),app[:,3].sum()]
        out[ids,agg_start:]=a
    if not np.isfinite(out).all() or (out<0).any():raise ValueError('Invalid features')
    return out


def canonicalize(raw):
    """Remove topic-name length as a nuisance from complete single PUBLISHes.

    This is a feature view, not rewritten physical packets. Payload beyond the
    topic, structural/authentication fields and all non-PUBLISH packets remain.
    """
    raw=np.asarray(raw,dtype=np.float32).copy()
    valid=(raw[:,40]==1)&(raw[:,37]==1)&(raw[:,35]==0)&(raw[:,55]==0)
    topic=raw[valid,51].copy()
    for j in [0,1,12,36]:raw[valid,j]=np.maximum(raw[valid,j]-topic,0)
    raw[valid,51]=0
    return raw


def augment_publish(raw,rng):
    """Benign feature-level value-length jitter; no flags/categories changed."""
    raw=canonicalize(raw)
    valid=(raw[:,40]==1)&(raw[:,37]==1)&(raw[:,35]==0)&(raw[:,55]==0)
    delta=rng.integers(-2,5,int(valid.sum())).astype(np.float32)
    delta=np.maximum(delta,2-raw[valid,12])
    for j in [0,1,12,36]:raw[valid,j]=np.maximum(raw[valid,j]+delta,0)
    return raw


FEATURES=FEATURES.copy()
for _j in [0,1,12,36,51]:FEATURES[_j]='canonical.'+FEATURES[_j]
