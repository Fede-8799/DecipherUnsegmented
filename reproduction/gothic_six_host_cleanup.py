"""Rank-zero transport garbage collection, never a training acceptance gate.

A validated gradient for step k from every follower proves each received the
broadcast for k-1. Retain ten additional steps behind that proven frontier.
Only transient, attempt-scoped packet names can be passed to the transport.
"""
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
KEEP = 10

def safe_through(validated_step):
    return max(0, validated_step - 1 - KEEP)

def packet_keys(first, last, initial=None):
    assert 1 <= first <= last + 1 and last >= 0
    keys = ["s%04d-%s" % (step, kind) for step in range(first,last+1)
            for kind in ("g1","g2","g3","g4","g5","updated")]
    if initial is not None:
        assert initial >= 0 and initial < last
        keys.append("s%04d-block-initial" % initial)
    return keys

class TransportCleanup:
    def __init__(self, transport, start, rank):
        assert rank == 0
        self.transport = transport
        self.start = start
        self.cursor = max(1,start-KEEP)
        self.initial_pending = True
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = None

    def _delete(self, first, last, initial):
        keys = packet_keys(first,last,initial)
        try:
            for i in range(0,len(keys),60):
                subprocess.run(["node",self.transport,"prune",json.dumps(keys[i:i+60])],
                               check=True,timeout=150)
        except (OSError,subprocess.SubprocessError) as error:
            print("GOTHIC_CLEANUP_WARNING",str(error)[:250],flush=True)
            return False
        return True

    def _harvest(self, wait=False):
        if self.pending is None: return
        future,last,initial = self.pending
        if not wait and not future.done(): return
        if future.result():
            self.cursor=last+1
            if initial is not None: self.initial_pending=False
        self.pending=None

    def advance(self, validated_step, force=False):
        self._harvest()
        if self.pending is not None: return
        if not force and validated_step % 10: return
        last=safe_through(validated_step)
        if last < self.cursor: return
        # The first gradient in a block also proves all ranks read its initial state.
        initial=self.start if self.initial_pending and last>self.start else None
        self.pending=(self.executor.submit(self._delete,self.cursor,last,initial),last,initial)

    def close(self, last_validated_step):
        try:
            self._harvest(wait=True)
            self.advance(last_validated_step,force=True)
            self._harvest(wait=True)
        finally:
            self.executor.shutdown(wait=True)
