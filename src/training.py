"""FLAN-T5 training for the query protocol in Sections 3–5."""
import gc
import json
import os
import tempfile
from pathlib import Path
import numpy as np
from .protocol import acquire, class_scores, metric, VOCAB
from .preprocessing import dataset as data

ROOT = Path(__file__).resolve().parents[1]


def _json_default(value):
    """Serialise numpy diagnostics emitted by the sampling rules."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError('Object of type %s is not JSON serializable'
                    % type(value).__name__)


def load_inputs(task, version, paths):
    for name, path in paths.items():
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        setattr(data, name, str(path))
    data.DATASET_NAME = task
    data.pd_read_csv.cache_clear()
    return data.fetch_dataset(task, label_version=version if task=='MPQA-I' else None)


def encoder(model, tokenizer, texts, labels, kind):
    import torch
    from .methods.conditional_probability import conditional_label_logprobs
    model.eval()
    device = next(model.parameters()).device
    vectors, scores = [], []
    tokens = [tokenizer(word).input_ids[0] for word in labels]
    with torch.no_grad():
        for start in range(0, len(texts), 64):
            b = tokenizer(texts[start:start+64], padding=True, truncation=True,
                          return_tensors='pt').to(device)
            if kind == 'token':
                pred = model.generate(**b, return_dict_in_generate=True,
                    output_scores=True, max_new_tokens=5, renormalize_logits=True,
                    output_hidden_states=True)
                h = pred.encoder_hidden_states[-1]
                scores.append(class_scores([step[:,tokens].cpu().numpy() for step in pred.scores],
                                           pred.sequences.cpu().numpy(), tokens))
                del pred
            else:
                h = model.encoder(**b, return_dict=True).last_hidden_state
            vectors.append((h.sum(1)/b['attention_mask'].sum(1,keepdim=True)).cpu().numpy())
            del h
    if kind=='sequence':
        logits,_ = conditional_label_logprobs(model,tokenizer,texts,labels,text_batch_size=8)
    else:
        logits = np.concatenate(scores) if scores else None
    return logits, np.concatenate(vectors)


def train_round(task, tokenizer, train, val, test, smoke, destination):
    import torch
    from transformers import (AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq,
        EarlyStoppingCallback, Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)
    set_seed(0)
    model = AutoModelForSeq2SeqLM.from_pretrained('google/flan-t5-base')
    def examples(pair):
        b = tokenizer(pair[0],text_target=pair[1],truncation=True)
        return [{k:list(v[i]) for k,v in b.items()} for i in range(len(pair[0]))]
    def decode(a):
        return tokenizer.batch_decode(np.where(a==-100, tokenizer.pad_token_id, a),
                                      skip_special_tokens=True)
    def evaluate(result):
        return {'main_metric':metric(task,decode(result.predictions),decode(result.label_ids))}
    with tempfile.TemporaryDirectory(dir=destination) as folder:
        args = Seq2SeqTrainingArguments(output_dir=folder,learning_rate=1e-4,
            per_device_train_batch_size=10,per_device_eval_batch_size=64,
            num_train_epochs=1 if smoke else 1000,save_strategy='epoch',
            evaluation_strategy='epoch',logging_strategy='epoch',save_total_limit=1,
            seed=0,group_by_length=True,predict_with_generate=True,
            metric_for_best_model='eval_main_metric',greater_is_better=True,
            full_determinism=True,load_best_model_at_end=True,report_to='none')
        trainer = Seq2SeqTrainer(model=model,args=args,train_dataset=examples(train),
            eval_dataset=examples(val),data_collator=DataCollatorForSeq2Seq(tokenizer),
            optimizers=(torch.optim.AdamW(model.parameters(),lr=1e-4),None),
            compute_metrics=evaluate,callbacks=[EarlyStoppingCallback(early_stopping_patience=20)])
        trainer.train()
        result = trainer.predict(examples(test),metric_key_prefix='eval')
        return trainer.model.eval(), float(result.metrics['eval_main_metric']), decode(result.predictions)


def run(params):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
    task,method = params['DATASET_NAME'],params['METHOD_KEY']
    version = params['MPQA_I_LABEL_VERSION']
    (texts,targets),val,test = load_inputs(task,version,{k:v for k,v in params.items() if k.endswith('_link')})
    import torch
    from transformers import AutoTokenizer,AutoModelForSeq2SeqLM,set_seed
    smoke = params['SAMPLING_ITERATIONS']==2
    if smoke:
        texts,targets = texts[:80],targets[:80]
        val,test = [tuple(v[:32] for v in pair) for pair in (val,test)]
    tokenizer = AutoTokenizer.from_pretrained('google/flan-t5-base',model_max_length=512)
    folder = ROOT/'results'
    folder.mkdir(exist_ok=True)
    stem = params['EXPERIMENT_NAME']
    if Path(stem).name != stem:
        raise ValueError('Expected a single experiment name.')
    path = folder/(stem+'_checkpoint.json')
    config = dict(method=method,dataset=task,label_preprocessing=version)
    payload = dict(config=config,INIT_FOLDS_TEST_LOG=[[]],seed_ids=[])
    if path.exists():
        payload = json.loads(path.read_text(encoding='utf8'))
        if payload.get('config')!=config or payload.get('seed_ids')!=list(range(len(payload['INIT_FOLDS_TEST_LOG'][0]))):
            raise ValueError('Use a new result directory for this run.')
    logs = payload['INIT_FOLDS_TEST_LOG'][0]
    for seed in range(len(logs),params['REPEAT_SAMPLING']):
        set_seed(0)
        model = AutoModelForSeq2SeqLM.from_pretrained('google/flan-t5-base').to(
            'cuda' if torch.cuda.is_available() else 'cpu')
        pool, selected, rows = list(range(len(texts))), [], []
        for t in range(params['SAMPLING_ITERATIONS']):
            def encode(ids,kind):
                return encoder(model,tokenizer,[texts[i] for i in ids],VOCAB[task],kind)
            chosen,pool,details=acquire(method,pool,selected,t,seed,
                                      params['NUMBER_OF_SAMPLES_PER_ITERATION'],encode)
            selected.extend(chosen)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            train=([texts[i] for i in selected],[targets[i] for i in selected])
            model,score,outputs=train_round(task,tokenizer,train,val,test,smoke,folder)
            rows.append(dict(eval_main_metric=score,budget=len(selected),query_ids=chosen,**details))
            (folder/f'{stem}_s{seed}_k{len(selected)}.json').write_text(
                json.dumps(dict(predictions=outputs,**rows[-1]),ensure_ascii=False,
                           default=_json_default),encoding='utf8')
            print(seed,len(selected),score)
        del model
        logs.append(rows)
        payload['seed_ids'].append(seed)
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(payload,indent=2,default=_json_default),encoding='utf8')
        tmp.replace(path)
    return path

