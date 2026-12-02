"""M5 BiLSTM entry point; reuses frozen inputs and the accepted recurrent protocol."""

import argparse
import json
from pathlib import Path
import shutil
from src.config import PROJECT_ROOT
from src.training.inputs import DATASET_ID,load_inputs,sha256
from src.training.preservation import verify_m4
from scripts.train_rnn import configure_cpu,synthetic_inputs

INPUTS_SHA256='142415ae23e0ad53c0f1c86f0abd815cd55afca2c45408be5bb4ee6e34b396ff'


def integrity(root=PROJECT_ROOT):
    record=verify_m4(root)
    previous=json.loads((root/'reports/manifests/m5/preservation.json').read_text())
    if record!=previous:
        raise ValueError('Original sources, frozen M3 or accepted M4 payload changed')
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('integrity');sub.add_parser('preflight')
    smoke=sub.add_parser('smoke');smoke.add_argument('--run-dir',type=Path,default=PROJECT_ROOT/'.runtime/m5-bilstm-smoke')
    train=sub.add_parser('train')
    train.add_argument('--inputs',type=Path,default=PROJECT_ROOT/'data/processed'/DATASET_ID/'m4_training_inputs')
    train.add_argument('--inputs-sha256',default=INPUTS_SHA256)
    train.add_argument('--run-dir',type=Path,default=PROJECT_ROOT/'reports/runs/bilstm-m5-cpu-seed42')
    train.add_argument('--resume',action='store_true');train.add_argument('--batch-size',type=int,choices=[32,64],default=64)
    train.add_argument('--fallback-reason')
    args=parser.parse_args()
    if args.command=='integrity':
        r=integrity();print('SOURCE_M3_M4_INTEGRITY_PASS '+str(len(r['m4_payloads']))+' accepted M4 payloads');return
    configure_cpu()
    from src.training.recurrent import atomic_json,fit_recurrent,hardware_record
    if args.command=='preflight':
        import tensorflow as tf
        from src.models.bilstm import build_bilstm
        hardware=hardware_record()
        hardware.update(disk_free_gib=round(shutil.disk_usage(PROJECT_ROOT).free/2**30,1),
                        cpu_tensor_operation=float(tf.reduce_sum(tf.constant([1.,2.])).numpy()))
        model=build_bilstm()
        if model.count_params()!=2667267:
            raise ValueError('Unexpected BiLSTM parameter count')
        hardware.update(parameter_count=model.count_params(),input_shape=list(model.input_shape),output_shape=list(model.output_shape))
        summary=[];model.summary(print_fn=summary.append)
        print('\n'.join(summary))
        atomic_json(PROJECT_ROOT/'reports/manifests/m5/preflight.json',hardware)
        print(json.dumps(hardware,indent=2));return
    if args.command=='smoke':
        result=fit_recurrent(synthetic_inputs(),args.run_dir,evidence_mode='smoke',runtime='local_cpu',maximum_epochs=5,model_id='bilstm')
        atomic_json(PROJECT_ROOT/'reports/manifests/m5/smoke.json',result)
        print('BILSTM_SMOKE_PASS '+json.dumps(result));return
    integrity()
    # M5 explicitly authorizes CPU fitting after genuine BiLSTM preflight/smoke suitability.
    preflight=json.loads((PROJECT_ROOT/'reports/manifests/m5/preflight.json').read_text())
    smoke_record=json.loads((PROJECT_ROOT/'reports/manifests/m5/smoke.json').read_text())
    if preflight['parameter_count']!=2667267 or smoke_record['status']!='complete' or smoke_record['model_id']!='bilstm':
        raise ValueError('Successful BiLSTM-specific preflight and smoke are required before full CPU training')
    if preflight['available_ram_mib']<1024 or preflight['disk_free_gib']<2:
        raise RuntimeError('Resource preflight insufficient; preserve work and use permission-gated external fallback')
    inputs=load_inputs(args.inputs,args.inputs_sha256)
    result=fit_recurrent(inputs,args.run_dir,runtime='local_cpu',batch_size=args.batch_size,
                         fallback_reason=args.fallback_reason,resume=args.resume,model_id='bilstm')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
