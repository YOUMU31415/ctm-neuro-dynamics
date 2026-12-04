"""Diagnose SHD binning against the original delete-at-boundary implementation."""
import json
from pathlib import Path
import h5py
import numpy as np

root=Path(__file__).resolve().parents[1]
cache=np.load(root/'data/shd_train_4ms.npy',mmap_mode='r')
all_times=np.arange(65536,dtype=np.uint16).view(np.float16)
all_times=all_times[np.isfinite(all_times)&(all_times>=0)]
boundaries=(np.arange(250)*.004).astype(np.float16)
computed=np.searchsorted(boundaries,all_times,side='left')
reference=np.full(len(all_times),250,dtype=int)
for tick in range(250):
    reference[(reference==250)&(all_times<=tick*.004)]=tick
np.testing.assert_array_equal(computed,reference)
with h5py.File(root/'data/shd_train.h5','r') as f:
    reports=[]
    for sample in (0,1):
        times=np.asarray(f['spikes/times'][sample]);units=np.asarray(f['spikes/units'][sample],dtype=int)
        ref=[];remaining_times=times.copy();remaining_units=units.copy()
        for tick in range(250):
            idx=np.argwhere(remaining_times<=tick*.004).ravel()
            ids=remaining_units[idx];ids=ids[ids>0]
            vector=np.zeros(700,dtype=np.uint8);vector[700-ids]=1;ref.append(vector)
            remaining_times=np.delete(remaining_times,idx);remaining_units=np.delete(remaining_units,idx)
        ref=np.array(ref)
        boundaries=(np.arange(250)*.004).astype(times.dtype)
        bins=np.searchsorted(boundaries,times,side='left')
        matrix=np.zeros((250,700),dtype=np.uint8)
        keep=(units>0)&(bins<250);matrix[bins[keep],700-units[keep]]=1
        np.testing.assert_array_equal(matrix,ref)
        difference=np.argwhere(cache[sample]!=ref)
        details=[]
        for tick,channel in difference[:8]:
            selected=times[(units==700-channel)&(np.abs(times-tick*.004)<.005)]
            details.append(dict(tick=int(tick),channel=int(channel),boundary=float(tick*.004),
                                boundary_in_time_dtype=float(np.asarray(tick*.004,dtype=times.dtype)),
                                nearby_event_times=selected.astype(float).tolist()))
        reports.append(dict(sample=sample,time_dtype=str(times.dtype),mismatched_cells=int(len(difference)),
                            corrected_matches_original=True,details=details))
result=dict(all_nonnegative_finite_float16_values_verified=len(all_times),samples=reports)
assert all(item['mismatched_cells']==0 for item in reports), 'Cached bins differ from the original source rule'
(root/'results/binning_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
