"""Lazy, offline-safe Hugging Face DistilBERT model/tokenizer contracts."""
import os
os.environ.setdefault('USE_TF','0')
os.environ.setdefault('USE_FLAX','0')

MODEL_ID='distilbert/distilbert-base-uncased'
REVISION='12040accade4e8a0f71eabdb258fecc2e7e948be'
ID2LABEL={0:'Negative',1:'Neutral',2:'Positive'}
LABEL2ID={v:k for k,v in ID2LABEL.items()}
PROBES=['This is not good.', 'We can help each other.', 'The shop opens today.']


def check_config(config):
    if config.model_type!='distilbert' or config.num_labels!=3 or config.id2label!=ID2LABEL or config.label2id!=LABEL2ID:
        raise ValueError('DistilBERT canonical configuration mismatch')


def pretrained():
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,revision=REVISION,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(MODEL_ID,revision=REVISION,num_labels=3,
             id2label=ID2LABEL,label2id=LABEL2ID,use_safetensors=True,trust_remote_code=False)
    check_config(model.config)
    model.config.pretrained_revision=REVISION
    return model,tokenizer


def encode(tokenizer, texts, *, tensors='pt'):
    if not texts or any(not isinstance(t,str) for t in texts):
        raise ValueError('Expected raw text strings')
    return tokenizer(texts,truncation=True,max_length=128,padding=True,return_attention_mask=True,
                     return_tensors=tensors,return_token_type_ids=False)


def tiny(folder):
    """Locally initialized synthetic model: no pretrained weights or downloads."""
    from pathlib import Path
    from transformers import AutoConfig,AutoModelForSequenceClassification,AutoTokenizer
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    vocab=['[PAD]','[UNK]','[CLS]','[SEP]','[MASK]','this','is','not','good','.','we','can','help','each','other','the','shop','opens','today']
    (folder/'vocab.txt').write_text('\n'.join(vocab)+'\n',encoding='utf-8')
    config=AutoConfig.for_model('distilbert',vocab_size=len(vocab),n_layers=1,dim=16,hidden_dim=32,n_heads=2,
                                max_position_embeddings=128,num_labels=3,id2label=ID2LABEL,label2id=LABEL2ID)
    config.save_pretrained(folder)
    tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    return AutoModelForSequenceClassification.from_config(config),tokenizer


def offline(folder):
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True,
                       use_safetensors=True,trust_remote_code=False).to('cpu').eval()
    check_config(model.config)
    return model,tokenizer
