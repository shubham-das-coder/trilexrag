import json, os, sys, warnings, hashlib
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
from statistics import fmean

warnings.filterwarnings("ignore")
cache = Path(".score_cache").resolve()
cache.mkdir(exist_ok=True)
os.environ["HF_HUB_CACHE"] = str(cache / "hub")
os.environ["HF_HUB_OFFLINE"] = "1"
groups = "zs os fs se/r1 seh/r1 sh/r1 she/r1 nmt".split()
datasets = ["flores_plus", "in22_conv", "in22_gen", "nios"]
neural = ["wmt22_comet_da", "bert_precision", "bert_recall", "bert_f1"]
metrics = ["bleu", "chrf", "chrf++", "meteor", *neural, "token_precision", "token_recall", "token_f1"]


def jobs():
    for group in groups:
        for folder in sorted({f.parent for f in Path(group).rglob("*.jsonl") if f.stem in datasets}):
            yield folder, [folder / (d+".jsonl") for d in datasets if (folder / (d+".jsonl")).exists()]


def read(path):
    rows = [json.loads(line) for line in path.open(encoding="utf8")]
    return [[r[k].strip() for r in rows] for k in ("san","hin","gen")]


def checkpoint(path, stage):
    key = hashlib.sha256(path.read_bytes()).hexdigest()
    return cache / (key + "." + stage + ".json")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data, encoding="utf8")
    tmp.replace(path)


def cpu(s, r, p):
    from sacrebleu.metrics import CHRF
    from nltk import word_tokenize
    from nltk.translate.meteor_score import single_meteor_score
    from nmt_bleu import compute_bleu
    from tokenizer_13a import Tokenizer13a
    tok = Tokenizer13a()
    bleu = compute_bleu([[tok(t)] for t in r], [tok(t) for t in p])[0]
    refs = " ".join(r).split()
    preds = " ".join(p).split()
    vocab = set(refs)
    matches = sum(t in vocab for t in preds)
    a = matches / max(len(preds),1)
    b = matches / max(len(refs),1)
    return dict(num_samples=len(p), bleu=bleu, chrf=CHRF().corpus_score(p,[r]).score,
                **{"chrf++":CHRF(word_order=2).corpus_score(p,[r]).score},
                meteor=fmean(single_meteor_score(word_tokenize(x),word_tokenize(y)) for x,y in zip(r,p)),
                token_precision=a, token_recall=b, token_f1=2*a*b/(a+b) if a+b else 0)


def format_row(row):
    fields = [json.dumps(k)+": "+json.dumps(row[k]) for k in ("file","num_samples")]
    for k in metrics:
        v = Decimal(str(row[k])) * (1 if k.startswith("chrf") else 100)
        if not 0 <= v <= 100:
            raise ValueError((k,v))
        fields.append(json.dumps(k)+": "+str(v.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)))
    return "{"+", ".join(fields)+"}\n"


def publish(folder, paths):
    lines = []
    for p in paths:
        row = {"file":p.name}
        for stage in ("cpu","comet","bert"):
            target = checkpoint(p,stage)
            if not target.exists():
                return
            row.update(json.loads(target.read_text()))
        lines.append(format_row(row))
    write(Path("scores") / folder.parts[0] / (folder.name.replace("-","_")+".jsonl"), "".join(lines))


def run(stage, fn):
    for folder, paths in jobs():
        for path in paths:
            dest = checkpoint(path,stage)
            if not dest.exists():
                print(stage,path,flush=True)
                result = fn(*read(path))
                write(dest,json.dumps(result,allow_nan=False))
        publish(folder,paths)


def validate():
    gold = {}
    for name in datasets:
        with open("data/"+name+".jsonl", encoding="utf8") as stream:
            gold[name] = [(r["san"].strip(), r["hin"].strip()) for r in map(json.loads, stream)]
    for folder, paths in jobs():
        if len(paths) != 4:
            raise ValueError(folder)
        for path in paths:
            s,r,p = read(path)
            if list(zip(s,r)) != gold[path.stem]:
                raise ValueError(f"Dataset mismatch: {path}")
    print("Verified",len(list(jobs())),"runs", {k:len(v) for k,v in gold.items()},flush=True)


def gpu(stage):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    print(stage,torch.cuda.get_device_name(),flush=True)
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    if stage == "comet":
        from comet import load_from_checkpoint
        ckpt = next((cache/"hub").rglob("model.ckpt"))
        model = load_from_checkpoint(str(ckpt),local_files_only=True).eval().cuda()
        embeddings = {}

        def encode(texts):
            unknown = sorted(set(texts)-embeddings.keys(), key=len, reverse=True)
            for batch in batches(unknown):
                inputs = model.encoder.prepare_sample(batch)
                values = model.get_sentence_embedding(inputs["input_ids"].cuda(),
                                                      inputs["attention_mask"].cuda()).cpu()
                embeddings.update(zip(batch,values))
            return torch.stack([embeddings[t] for t in texts]).cuda()

        def score(s,r,p):
            src,ref,mt = encode(s),encode(r),encode(p)
            scores = torch.cat([model.estimate(a,b,c).score.reshape(-1)
                                for a,b,c in zip(src.split(128),mt.split(128),ref.split(128))])
            return {neural[0]:scores.double().mean().item()}
    else:
        from collections import defaultdict
        from bert_score import BERTScorer
        from bert_score.utils import get_bert_embedding, greedy_cos_idf
        from torch.nn.utils.rnn import pad_sequence
        scorer = BERTScorer(model_type="xlm-roberta-large",device="cuda")
        tok = scorer._tokenizer
        weights = defaultdict(lambda:1.,{tok.sep_token_id:0,tok.cls_token_id:0})
        embeddings = {}

        def pad(texts):
            embs,ids = zip(*(embeddings[t] for t in texts))
            e = pad_sequence(embs,batch_first=True,padding_value=2.).cuda()
            lens = torch.tensor([len(a) for a in ids],device="cuda")
            mask = torch.arange(e.shape[1],device="cuda")[None,:] < lens[:,None]
            return e,mask,pad_sequence(ids,batch_first=True).cuda()

        def score(s,r,p):
            unknown = sorted(set(r+p)-embeddings.keys(),key=len,reverse=True)
            for batch in batches(unknown):
                e,m,w = get_bert_embedding(batch,scorer._model,tok,weights,device="cuda")
                for t,a,n,b in zip(batch,e.cpu(),m.sum(1).tolist(),w.cpu()):
                    embeddings[t] = (a[:n].clone(),b[:n].clone())
            values = []
            for i in range(0,len(r),32):
                result = greedy_cos_idf(*pad(r[i:i+32]),*pad(p[i:i+32]),False)
                values.append(torch.stack(result,dim=1))
            means = torch.cat(values).double().mean(0).tolist()
            return dict(zip(neural[1:],means))

    def batches(texts):
        i = 0
        while i < len(texts):
            size = max(1,min(32, 1800//max(1,len(texts[i]))))
            yield texts[i:i+size]
            i += size

    with torch.inference_mode():
        refs = set()
        for folder, paths in jobs():
            for path in paths:
                dest = checkpoint(path, stage)
                if dest.exists():
                    continue
                print(stage, path, flush=True)
                s, r, p = read(path)
                result = score(s, r, p)
                write(dest, json.dumps(result, allow_nan=False))
                if stage == "bert":
                    refs.update(r)
                    if len(embeddings) > len(refs) + 8000:
                        for t in embeddings.keys() - refs:
                            del embeddings[t]
            publish(folder, paths)


if __name__ == "__main__":
    import subprocess
    if len(sys.argv)==1:
        validate()
        for phase in ("cpu","comet","bert"):
            subprocess.run([sys.executable,"-u",__file__,phase],check=True)
    elif sys.argv[1] == "cpu":
        module = Path.home()/".cache/huggingface/modules/evaluate_modules/metrics/evaluate-metric--bleu"
        sys.path.insert(0,str(next(module.rglob("nmt_bleu.py")).parent))
        run("cpu",cpu)
    elif sys.argv[1] in ("comet","bert"):
        gpu(sys.argv[1])
    elif sys.argv[1]=="check":
        validate()
