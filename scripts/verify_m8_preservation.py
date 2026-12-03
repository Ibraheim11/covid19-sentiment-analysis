"""Verify preservation without evaluating held-out partitions."""
import json
from scripts.evaluate_models import preservation,ROOT
from src.training.inputs import sha256
from src.contracts import canonical_digest

def run():
    before=json.loads((ROOT/'.runtime/m8-before.json').read_text())
    actual=preservation()
    assert actual==before['preservation'], 'Accepted artifact preservation mismatch'
    for name,digest in before['m7'].items():
        assert sha256(ROOT/name)==digest, 'M7 evidence changed: '+name
    record=dict(status='PASS',m7_files=len(before['m7']),m7_sha256=canonical_digest(before['m7']),
                accepted_preservation_sha256=canonical_digest(actual),originals_and_frozen_m3=True,
                accepted_models_and_training_payloads=True,test_labels_parsed=False)
    (ROOT/'reports/manifests/m8/preservation.json').write_text(json.dumps(record,indent=2)+'\n')
    print('PRESERVATION_PASS',len(before['m7']))
if __name__=='__main__':run()
