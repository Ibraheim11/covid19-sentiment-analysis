"""Render genuine first evaluation records; never run or select a model."""
import csv
import json
from pathlib import Path
import numpy as np
from src.evaluation import LABELS
from src.contracts import canonical_digest
from src.training.inputs import sha256
from scripts.evaluate_models import ROOT, OUT, MODELS, read, once, check_frozen


def summarize():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frozen=check_frozen();payload=frozen['payload'];digest=frozen['payload_sha256']
    figures=ROOT/'reports/figures/m7';figures.mkdir(parents=True,exist_ok=True)
    records=[];comparisons=[];benchmarks={}
    inventory=read(ROOT/'saved_models/artifact_manifest.json')
    # A new aggregate references the already frozen component hashes. The accepted
    # M6 inventory remains byte-identical; neither freeze nor model metadata points back here.
    final_inventory=dict(inventory,freeze_digest=digest,scope='M7_frozen_evaluation',
                         bundle_id=canonical_digest(dict(prior=inventory['bundle_id'],freeze_digest=digest)),
                         payload_root='saved_models',accepted_inventory_sha256=sha256(ROOT/'saved_models/artifact_manifest.json'))
    once(OUT/'final_artifact_manifest.json',final_inventory)
    for model in MODELS:
        bench=read(OUT/(model+'_benchmark.json'));benchmarks[model]=bench
        owned=[r for r in inventory['files'] if r.get('model_id')==model and r['relative_path'] not in ['m4_artifact_manifest.json','m5_artifact_manifest.json']]
        common=[r for r in inventory['files'] if r['role']=='shared']
        # Transformer deployment needs its own tokenizer/config plus canonical labels in config;
        # the recurrent families need the shared encoder/tokenizer/sequence files.
        deployment=owned+(common if model!='distilbert' else [])
        resources=[]
        if model!='distilbert':
            from scripts.provision_nltk import MANIFEST
            from src.config import load_config
            resource_root=load_config().path('nltk_data')
            for name,expected in read(MANIFEST)['files'].items():
                p=resource_root/name
                if sha256(p)!=expected: raise ValueError('Deployment resource integrity failure')
                resources.append(dict(path='resources/nltk_data/'+name,bytes=p.stat().st_size,sha256=expected))
        weights=[r for r in owned if r['relative_path'].endswith(('.keras','.safetensors'))]
        sizes=dict(model_only_bytes=sum(r['bytes'] for r in weights),model_bundle_bytes=sum(r['bytes'] for r in deployment),
                   nlp_resource_bytes=sum(r['bytes'] for r in resources),
                   deployment_payload_bytes=sum(r['bytes'] for r in deployment)+sum(r['bytes'] for r in resources),
                   inventory=[dict(path=r['relative_path'],bytes=r['bytes'],sha256=r['sha256']) for r in deployment],
                   resource_inventory=resources,
                   payload_boundary='model + tokenizer/config/labels + accepted per-model metadata/history + all hash-required NLP resources; excludes environment packages, application source, checkpoints/logs and historical manifests',
                   compressed_archive_bytes=None,compressed_archive_status='no comparable per-model deployment archives created')
        milestone={'rnn':'m4','bilstm':'m5','distilbert':'m6'}[model]
        acceptance=read(ROOT/f'reports/manifests/{milestone}/acceptance.json')
        metadata=read(ROOT/'saved_models'/({'rnn':'model_metadata.json','bilstm':'lstm_metadata.json','distilbert':'distilbert_metadata.json'}[model]))
        if model!='distilbert': metadata=metadata['models'][model]
        training_seconds=metadata.get('training_seconds_cumulative',metadata.get('training_seconds'))
        training_hardware='Colab Tesla T4 GPU' if model=='distilbert' else 'local Intel i5-10300H CPU'
        once(OUT/(model+'_sizes.json'),dict(model_id=model,freeze_sha256=digest,**sizes,training_seconds=training_seconds,
                     training_hardware=training_hardware,training_duration_comparability='different hardware; not a controlled speed benchmark'))
        for part in ['internal_test','external_test']:
            r=read(OUT/(model+'_'+part+'.json'))
            if r['freeze_sha256']!=digest: raise ValueError('Result freeze mismatch')
            records.append(r)
            prefix=model+'_'+part
            (OUT/(prefix+'_classification_report.txt')).write_text(r['classification_report'],encoding='utf-8')
            with (OUT/(prefix+'_per_class.csv')).open('w',encoding='utf-8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(r['per_class'][0]));writer.writeheader();writer.writerows(r['per_class'])
            np.savetxt(OUT/(prefix+'_confusion_counts.csv'),r['confusion_matrix'],fmt='%d',delimiter=',',header='predicted Negative,Neutral,Positive; rows true Negative,Neutral,Positive')
            fig,ax=plt.subplots(figsize=(6.6,5.6))
            matrix=np.array(r['confusion_matrix']);im=ax.imshow(matrix,cmap='Blues');fig.colorbar(im,ax=ax,label='Record count')
            for i in range(3):
                for j in range(3): ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black')
            ax.set(xticks=range(3),xticklabels=LABELS,yticks=range(3),yticklabels=LABELS,xlabel='Predicted sentiment',ylabel='True sentiment',
                   title=f'{model} — {part.replace("_"," ")}\n{r["n_predicted"]:,}/{r["n_total"]:,} predictions; {r["metric_scope"].replace("_"," ")}')
            fig.tight_layout();fig.savefig(figures/(prefix+'_confusion.png'),dpi=240);plt.close(fig)
            training_identity=metadata.get('run_id')
            if training_identity is None:
                training_identity='export-sha256:'+read(ROOT/'reports/manifests/m6/export_receipt.json')['archive_sha256']
            comparisons.append(dict(model_id=model,run_id=r['run_id'],training_run_id=training_identity,
                evidence_mode=r['evidence_mode'],partition=part,benchmark_status=r['benchmark_status'],metric_scope=r['metric_scope'],
                **{k:r[k] for k in ['n_total','n_predicted','accuracy','macro_precision','macro_recall','macro_f1','weighted_f1']},
                selected_epoch=acceptance['selected_epoch'],completed_epochs=acceptance['completed_epochs'],
                batch_effective_batch=16 if model=='distilbert' else 64,training_seconds=training_seconds,training_hardware=training_hardware,
                latency_median_ms=bench['median_ms'],latency_p95_ms=bench['p95_ms'],load_seconds=bench['load_seconds'],
                model_only_bytes=sizes['model_only_bytes'],deployment_payload_bytes=sizes['deployment_payload_bytes'],
                hardware_environment_id=sha256(OUT/(model+'_benchmark.json')),split_sha256=payload['split_sha256'],
                freeze_sha256=digest,artifact_sha256=r['artifact_sha256'],per_class_report=prefix+'_per_class.csv'))
    with (OUT/'model_comparison.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)
    once(OUT/'validation_comparison.json',payload['model_selection'])
    for part in ['internal_test','external_test']:
        subset=[r for r in records if r['partition']==part]
        fig,ax=plt.subplots(figsize=(9,5));x=np.arange(3);width=.18
        for i,key in enumerate(['accuracy','macro_precision','macro_recall','macro_f1']):
            ax.bar(x+(i-1.5)*width,[r[key] for r in subset],width,label=key.replace('_',' '))
        ax.set(xticks=x,xticklabels=MODELS,ylim=(0,1),ylabel='Score',title=part.replace('_',' ')+' model comparison')
        ax.legend(loc='lower right');fig.text(.5,.01,'External RNN/BiLSTM: conditional on 3,796 successes; DistilBERT: all 3,798.' if part=='external_test' else 'All models: 4,085/4,085 records.',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.04,1,1));fig.savefig(figures/(part+'_comparison.png'),dpi=240);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5));x=np.arange(3)
    for i,part in enumerate(['validation','internal_test','external_test']):
        scores=[payload['model_selection'][model]['validation_metrics']['macro_f1'] if part=='validation' else next(r['macro_f1'] for r in records if r['model_id']==model and r['partition']==part) for model in MODELS]
        ax.bar(x+(i-1)*.24,scores,.24,label=part.replace('_',' '))
    ax.set(xticks=x,xticklabels=MODELS,ylim=(0,1),ylabel='Macro F1',title='Validation selection versus frozen test performance');ax.legend(loc='lower right')
    fig.text(.5,.01,'External recurrent scores are conditional; default chosen solely using validation.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(figures/'validation_vs_test.png',dpi=240);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,part in zip(axes,['internal_test','external_test']):
        for i,model in enumerate(MODELS):
            r=next(r for r in records if r['model_id']==model and r['partition']==part)
            ax.bar(np.arange(3)+(i-1)*.24,[v['f1'] for v in r['per_class']],.24,label=model)
        ax.set(xticks=range(3),xticklabels=LABELS,ylim=(0,1),title=part.replace('_',' '),ylabel='Per-class F1');ax.legend(loc='lower right')
    fig.text(.5,.01,'External RNN/BiLSTM conditional coverage; full denominator retained in accounting.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(figures/'per_class_f1.png',dpi=240);plt.close(fig)
    once(OUT/'summary.json',dict(freeze_sha256=digest,deployment_default=payload['deployment_default'],selection_basis='validation macro F1',
        overall_status='WARN',required_full_external_recurrent_benchmark='incomplete (human-approved rejection retained)',
        n_total=sum(r['n_total'] for r in records),n_predicted=sum(r['n_predicted'] for r in records),
        failure_count=sum(r['n_total']-r['n_predicted'] for r in records),
        figures=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha256(p)) for p in sorted(figures.glob('*.png'))],
        final_artifact_manifest_sha256=sha256(OUT/'final_artifact_manifest.json'),
        records=[dict(path=(OUT/(r['model_id']+'_'+r['partition']+'.json')).relative_to(ROOT).as_posix(),sha256=sha256(OUT/(r['model_id']+'_'+r['partition']+'.json'))) for r in records]))
    print(json.dumps([{k:r[k] for k in ['model_id','partition','accuracy','macro_f1','n_predicted','n_total']} for r in records],indent=2))


if __name__=='__main__': summarize()
