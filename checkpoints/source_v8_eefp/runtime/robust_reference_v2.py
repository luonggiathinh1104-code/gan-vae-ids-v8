"""Isolated bank variant retaining half of its initial pseudo-reference.

The initial rows are not certified benign. This prevents complete eviction
of the initial bank, not poisoning of the initial bank or unseen attacks.
"""
import numpy as np
from robust_reference import RobustReferenceIDS


class RobustReferenceV2IDS(RobustReferenceIDS):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.initial_anchor_fraction=.5
        self.anchor_packet_ids=set();self.initial_bank_packet_ids=set()
        self._anchor_skipped_ids=[]

    def _replace(self,incoming):
        rows=list(self.bank);evicted=[];added=[];self._anchor_skipped_ids=[]
        for row in incoming:
            sessions=[i for i,r in enumerate(rows) if r['sid']==row['sid']]
            groups=[i for i,r in enumerate(rows) if r['group']==row['group']]
            mutable=[i for i,r in enumerate(rows) if r['packet_id'] not in self.anchor_packet_ids]
            if len(sessions)>=self.max_session_rows:
                choices=[i for i in sessions if i in mutable and (len(groups)<self.max_group_rows or i in groups)]
            elif len(groups)>=self.max_group_rows:choices=[i for i in groups if i in mutable]
            else:choices=mutable
            if not choices:
                self._anchor_skipped_ids.append(row['packet_id']);continue
            evicted.append(rows.pop(choices[0])['packet_id'])
            rows.append(row);added.append(row['packet_id'])
        return rows,added,evicted

    def predict(self,raw,ids,core_allowed=None):
        self._anchor_skipped_ids=[]
        result=super().predict(raw,ids,core_allowed)
        event=result['reference_bank']
        if self.bank and not self.initial_bank_packet_ids:
            self.initial_bank_packet_ids={row['packet_id'] for row in self.bank}
            count=int(np.ceil(len(self.bank)*self.initial_anchor_fraction))
            chosen=np.linspace(0,len(self.bank)-1,count,dtype=int)
            self.anchor_packet_ids={self.bank[int(i)]['packet_id'] for i in chosen}
        elif not self.bank:
            self.anchor_packet_ids.clear();self.initial_bank_packet_ids.clear()
        present={row['packet_id'] for row in self.bank}
        protected=len(present&self.anchor_packet_ids)
        retained=len(present&self.initial_bank_packet_ids)
        event.update(initial_pseudo_anchor_fraction=self.initial_anchor_fraction,
            immutable_anchor_rows=protected,mutable_rows=len(self.bank)-protected,
            immutable_anchor_intact=self.anchor_packet_ids<=present,
            original_bank_rows_retained=retained,
            original_bank_retained_ratio=retained/max(1,len(self.initial_bank_packet_ids)),
            anchor_cap_skipped_packet_ids=list(self._anchor_skipped_ids),
            anchor_semantics='Initial pseudo-benign rows remain unverified; immutable half prevents total bank erosion only.')
        result['robust_reference']=event
        return result
