"""Render curves from verified genuine completed training history only."""

import json
from pathlib import Path
from src.config import PROJECT_ROOT
from src.training.inputs import sha256


def create_curves(run_dir,output,model_name='Simple RNN',prefix='rnn'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    run_dir,output=Path(run_dir),Path(output)
    manifest=json.loads((run_dir/'artifact_manifest.json').read_text())
    metadata=json.loads((run_dir/'model_metadata.json').read_text())
    if manifest['evidence_mode']!='final_training' or metadata['status']!='complete':
        raise ValueError('Final curves require genuine complete training')
    if sha256(run_dir/'history.json')!=manifest['files']['history.json']['sha256']:
        raise ValueError('History hash mismatch')
    history=json.loads((run_dir/'history.json').read_text())
    output.mkdir(parents=True,exist_ok=True)
    epochs=[h['epoch'] for h in history]
    paths=[]
    for stem,title,keys,ylabel in [
        (prefix+'_accuracy',model_name+': training and validation accuracy',['training_accuracy','validation_accuracy'],'Accuracy'),
        (prefix+'_loss',model_name+': training and validation loss',['training_loss','validation_loss'],'Cross-entropy loss'),
        (prefix+'_macro_f1',model_name+': full-validation macro F1',['validation_macro_f1'],'Macro F1')]:
        fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
        for key in keys:
            ax.plot(epochs,[h[key] for h in history],marker='o',label=key.replace('_',' ').capitalize())
        ax.axvline(metadata['selected_epoch'],color='#555555',linestyle='--',alpha=.7,label='Selected checkpoint')
        ax.set(title=title,xlabel='Completed epoch',ylabel=ylabel,xticks=epochs)
        ax.grid(alpha=.2);ax.legend()
        path=output/(stem+'.png');fig.savefig(path,dpi=180);plt.close(fig);paths.append(path)
    return paths


if __name__=='__main__':
    for path in create_curves(PROJECT_ROOT/'reports/runs/rnn-m4-cpu-seed42',PROJECT_ROOT/'reports/figures/m4'):
        print(path.relative_to(PROJECT_ROOT).as_posix(),sha256(path))
