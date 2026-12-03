"""Explicit M8 controlled calibration, never triggered by ordinary inference."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
from src.config import PROJECT_ROOT
from src.inference import ModelManager,MODELS,runtime_identity,accepted_freeze,file_digest
from src.app_data import EXAMPLES
from src.contracts import canonical_json


def calibrate(root=PROJECT_ROOT):
    root=Path(root);folder=root/'reports/manifests/m8';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'memory_profiles.json'
    if path.exists():
        raise ValueError('Calibration already exists; preserve it and explicitly review a versioned replacement')
    texts=[*EXAMPLES.values(),'not good '*1111+'x']
    assert max(map(len,texts))==10000
    profiles={};manager=ModelManager(root)
    for model_id in MODELS:
        print('CALIBRATING '+model_id,flush=True)
        results=manager.calibrate(model_id,texts)
        peak=max(r.worker_peak_rss_mib for r in results)
        profiles[model_id]=dict(peak_rss_mib=peak,required_available_mib=peak*1.25+256,
            samples=len(texts),max_characters=max(map(len,texts)),load_ms=results[0].load_ms,
            inference_ms=[r.inference_ms for r in results],request_ms=[r.request_ms for r in results],
            cleanup=manager.last_cleanup,synthetic_probes=results[0].as_dict(),
            measurement='20ms RSS sampler plus Windows peak working set when available; includes load and bounded 10,000-character inference',
            inference_time_boundary='preprocessing/tokenization + CPU forward + probability conversion')
        # Save each completed calibration separately so interruptions retain real evidence.
        (folder/(model_id+'_calibration.json')).write_bytes((canonical_json(profiles[model_id])+'\n').encode())
        print(model_id+' peak_mib='+str(peak),flush=True)
    record=dict(schema_version=1,created_at_utc=datetime.now(timezone.utc).isoformat(),runtime=runtime_identity(),
                freeze_sha256=accepted_freeze(root)['payload_sha256'],headroom_factor=1.25,reserve_mib=256,models=profiles)
    path.write_bytes((canonical_json(record)+'\n').encode())
    (root/'configs/inference_runtime.json').write_bytes((canonical_json(dict(schema_version=1,profiles_sha256=file_digest(path),load_timeout_seconds=120,prediction_timeout_seconds=30))+'\n').encode())
    print('CALIBRATION_PASS',flush=True)


if __name__=='__main__':
    calibrate()
