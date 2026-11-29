"""Rebuild the selected two-stage LoRA recipe on one CUDA GPU, without a cloud account."""
import argparse
import hashlib
import json
from pathlib import Path


def fit(base, output, variant):
    curriculum = variant == "warm_ff"
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoTokenizer, T5ForConditionalGeneration
    from .data import records, hard_pairs
    torch.manual_seed(5281)
    torch.set_float32_matmul_precision("high")
    assert hashlib.sha256((Path(base)/"model.safetensors").read_bytes()).hexdigest() == "495fa51e204676f1a857a9fc13c4c89f3f5ba9f480b898cebca02add25e6d749"
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    m = T5ForConditionalGeneration.from_pretrained(base, local_files_only=True)
    targets = ["q","v","wi_0","wi_1","wo"]
    rank = 16
    m = get_peft_model(m, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=rank, lora_alpha=rank*2,
                       lora_dropout=.05,target_modules=targets)).cuda()
    m.config.use_cache = False
    demos=json.loads(Path(__file__).with_name("demo_texts.json").read_text())
    train,val = (records(demos, training) for training in (True,False))
    base_n=len(train)
    if curriculum:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(m,load_file(str(output/"attention_ff/adapter_model.safetensors")))
        train += hard_pairs(demos)
    assert not {p for p,_,_ in train} & {p for p,_,_ in val}
    ids = [tok.encode(s,add_special_tokens=False) for s in "ABC"]
    assert all(len(t)==1 for t in ids)
    columns=torch.tensor([t[0] for t in ids],device="cuda")
    def cache(rows):
        a,b,labels=zip(*rows)
        x=tok(list(a)+list(b),return_tensors="pt",padding=True,pad_to_multiple_of=8)
        return x.input_ids.cuda(),x.attention_mask.cuda(),torch.tensor(labels,device="cuda")
    tr,va=cache(train),cache(val)
    swap=torch.tensor([1,0,2],device="cuda")
    def logits(data, i):
        x,mask,y=data
        idx=torch.cat((i,i+len(y)))
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=m(input_ids=x[idx],attention_mask=mask[idx],decoder_input_ids=x.new_zeros((len(idx),1))).logits[:,0,columns]
        a,b=logits.float().chunk(2)
        return a,b[:,swap],y[i]
    @torch.no_grad()
    def assess():
        m.eval()
        right=bad=covered=0
        for i in torch.arange(len(val),device="cuda").split(64):
            a,b,y=logits(va,i)
            a,b=a.softmax(-1),b.softmax(-1)
            probs=(a+b)/2
            predicted=probs.argmax(-1)
            ok=predicted==y
            conf=(a.argmax(-1)==b.argmax(-1)) & (torch.minimum(a.max(-1).values,b.max(-1).values)>=.90)
            right+=ok.sum().item();bad+=(conf&~ok).sum().item();covered+=conf.sum().item()
        m.train()
        return dict(correct=right,wrong_confident=bad,covered=covered,n=len(val))
    init = assess()
    path=output/variant;path.mkdir(parents=True,exist_ok=False)
    lr = 2e-4 if curriculum else 5e-4
    opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=lr,weight_decay=.01)
    best=None
    for step in range(1, (601 if curriculum else 361)):
        i=torch.randint(len(train),(32,),device="cuda")
        if curriculum:
            i[:10]=torch.randint(base_n,(10,),device="cuda")
        a,b,y=logits(tr,i)
        loss=(F.cross_entropy(a,y,label_smoothing=.015)+F.cross_entropy(b,y,label_smoothing=.015))*.5
        loss+=.35*F.mse_loss(a.softmax(-1),b.softmax(-1))
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        if step%60==0:
            s=assess()
            key=(s["covered"]-6*s["wrong_confident"],s["correct"],-s["wrong_confident"])
            print(step,s,flush=True)
            if best is None or key>best[0]:
                best=key,step,s
                m.save_pretrained(path,safe_serialization=True)
    stats = dict(variant=variant, step=best[1], selected=best[2], initial=init, train=len(train),
                 sha=hashlib.sha256((path/"adapter_model.safetensors").read_bytes()).hexdigest())
    (path/"stats.json").write_text(json.dumps(stats, indent=2)+"\n")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Pinned FLAN-T5-small directory")
    parser.add_argument("--output", type=Path, required=True, help="New run directory outside the repository")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for variant in ("attention_ff", "warm_ff"):
        fit(args.base, args.output, variant)
