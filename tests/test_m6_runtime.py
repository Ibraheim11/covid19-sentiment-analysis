"""Tiny locally initialized Auto-model checks; never full pretrained downloads."""
import os
os.environ.setdefault('USE_TF','0')
import numpy as np
import pytest

pytestmark=[pytest.mark.compatibility,pytest.mark.skipif(os.environ.get('RUN_TRANSFORMER_TESTS')!='1',reason='Opt-in tiny offline transformer runtime')]


def test_tiny_tokenizer_config_gradients_and_offline_cpu(tmp_path):
    import torch
    from src.models.distilbert import tiny,encode,offline,check_config,PROBES
    from src.training.transformer import probabilities,seed
    torch.set_num_threads(1);seed();model,tokenizer=tiny(tmp_path/'tiny')
    check_config(model.config)
    text='  This is NOT good.\n'
    encoded=encode(tokenizer,[text,'good '*200])
    assert encoded['input_ids'].shape==(2,128) and 'attention_mask' in encoded
    assert set(encoded)=={'input_ids','attention_mask'}
    assert encode(tokenizer,['good'])['input_ids'].shape[1]<128
    loss=model(**encode(tokenizer,PROBES),labels=torch.tensor([0,2,1])).loss
    loss.backward()
    assert all(p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    expected=probabilities(model,tokenizer,PROBES,'cpu')
    model.save_pretrained(tmp_path/'export',safe_serialization=True);tokenizer.save_pretrained(tmp_path/'export')
    restored,tok=offline(tmp_path/'export')
    assert not restored.training and (tmp_path/'export/model.safetensors').is_file()
    np.testing.assert_allclose(expected,probabilities(restored,tok,PROBES,'cpu'),atol=1e-6)
    assert encode(tokenizer,[text],tensors=None)==encode(tok,[text],tensors=None)


def test_three_epoch_recovery_matches_uninterrupted(tmp_path):
    import torch
    from scripts.train_distilbert import synthetic_data
    from src.models.distilbert import tiny
    from src.training.transformer import fit,seed
    torch.set_num_threads(1)
    def fresh():
        seed();return tiny(tmp_path/'tokenizer')
    model,tok=fresh()
    with pytest.raises(KeyboardInterrupt):
        fit(model,tok,synthetic_data(),tmp_path/'resumed',dict(kind='synthetic'),mode='synthetic_smoke',device='cpu',batch=4,interrupt_after=1)
    model,tok=fresh()
    resumed=fit(model,tok,synthetic_data(),tmp_path/'resumed',dict(kind='synthetic'),mode='synthetic_smoke',device='cpu',batch=4,resume=True)
    model,tok=fresh()
    reference=fit(model,tok,synthetic_data(),tmp_path/'reference',dict(kind='synthetic'),mode='synthetic_smoke',device='cpu',batch=4)
    assert resumed['completed_epochs']==3 and resumed['selected_epoch']==reference['selected_epoch']
    np.testing.assert_allclose(resumed['cpu_equivalence']['probabilities'],reference['cpu_equivalence']['probabilities'],atol=1e-7)
    import json
    h=json.loads((tmp_path/'resumed/history.json').read_text())
    assert [r['global_step'] for r in h]==[2,4,6]
    assert all(r['sample_count']==19 and r['validation_sample_count']==7 and r['last_effective_batch']==3 and r['epoch_seconds']>0 for r in h)
    model,tok=fresh()
    with pytest.raises(ValueError,match='Resume source/data/config'):
        fit(model,tok,synthetic_data(),tmp_path/'resumed',dict(kind='changed-source'),mode='synthetic_smoke',device='cpu',batch=4,resume=True)
    with pytest.raises(ValueError,match='already complete'):
        fit(model,tok,synthetic_data(),tmp_path/'resumed',dict(kind='synthetic'),mode='synthetic_smoke',device='cpu',batch=4,resume=True)


def test_full_cpu_training_and_config_mismatch_rejected(tmp_path):
    from src.models.distilbert import tiny,check_config
    from scripts.train_distilbert import synthetic_data
    from src.training.transformer import fit
    model,tok=tiny(tmp_path/'tiny')
    with pytest.raises(RuntimeError,match='not authorized'):
        fit(model,tok,synthetic_data(),tmp_path/'final',{},device='cpu')
    model.config.id2label={0:'Positive',1:'Neutral',2:'Negative'}
    with pytest.raises(ValueError,match='canonical'):
        check_config(model.config)
