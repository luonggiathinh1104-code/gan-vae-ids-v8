"""Bounded packet batches and complete state snapshots for offline/live callers."""
import math
import os
from pathlib import Path
import joblib
from runtime.core.features import window_features
from runtime.drift.engine import FinalIDS


class PacketBuffer:
    def __init__(self,engine=None,max_packets=1000,max_wait_seconds=30.):
        if not 1<=max_packets<=1000 or not math.isfinite(max_wait_seconds) or max_wait_seconds<=0:raise ValueError('Invalid buffer bounds')
        self.engine=engine or FinalIDS();self.max_packets=max_packets;self.max_wait_seconds=float(max_wait_seconds)
        self.pending=[];self.watermark=0.;self.last_received_id=-1

    @property
    def deadline(self):return self.pending[0][4]+self.max_wait_seconds if self.pending else None

    def _flush(self,now,reason):
        if not self.pending:return None
        batch=self.pending;raw=[p[0] for p in batch];flow=[p[1] for p in batch];direction=[p[2] for p in batch];ids=[p[3] for p in batch]
        result=self.engine.predict(window_features(raw,flow,direction),ids)
        result.update(flush_reason=reason,emitted_at=float(now),buffered_packets=len(batch),
            max_buffer_wait_seconds=max(float(now-p[4]) for p in batch),
            timeout_bound_exceeded=now-batch[0][4]>self.max_wait_seconds+1e-8)
        self.pending=[];return dict(result=result,packets=[dict(packet_index=p[3],clock=p[4],metadata=p[5]) for p in batch])

    def poll(self,now):
        if not math.isfinite(now) or now<self.watermark:raise ValueError('Clock must be finite and monotonic')
        self.watermark=float(now)
        if self.deadline is not None and now>=self.deadline:return self._flush(now,'timeout')
        return None

    def push(self,raw,flow,direction,packet_id,clock,metadata=None):
        if packet_id<=self.last_received_id:raise ValueError('Duplicate/out-of-order packet ID')
        if not math.isfinite(clock) or clock<self.watermark:raise ValueError('Clock must increase')
        events=[]
        # Replay an on-time timer before the next packet's arrival. A live
        # consumer should call poll(deadline) from its timer even when idle.
        if self.deadline is not None and clock>=self.deadline:
            event=self.poll(self.deadline)
            if event:events.append(event)
        self.watermark=float(clock);self.last_received_id=int(packet_id)
        self.pending.append((raw,flow,direction,int(packet_id),float(clock),metadata or {}))
        if len(self.pending)==self.max_packets:events.append(self._flush(clock,'capacity'))
        return events

    def finish(self,reason='end_of_input'):
        return self._flush(self.watermark,reason) if self.pending else None


def save_state(path,state):
    path=Path(path);temporary=path.with_name(path.name+'.tmp')
    joblib.dump(state,temporary,compress=3);os.replace(temporary,path)


def load_state(path):return joblib.load(path)
