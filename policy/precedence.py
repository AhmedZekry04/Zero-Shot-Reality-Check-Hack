"""Schedule only existing independent steps; no new moves, part bindings or motor outputs."""
from functools import lru_cache
import os
from pathlib import Path
import re

from .order_text import PART, prompts
from .repair import Policy as RepairPolicy, RepairPlanner

NEUTRAL = re.compile(r"\b(any order|either (?:order|sequence)|independent(?:ly)?|no (?:priority|precedence)|"
                     r"(?:sequence|order) (?:does not matter|is (?:up to you|immaterial))|whichever|"
                     r"neither (?:takes|has)|choose the order)\b")
UNSUPPORTED = re.compile(r"\b(if|unless|without|avoid|skip|through|onto|upright|standing|leave|"
                         r"except|never|don't|do not|stays?|same hole|on its head)\b")


def eligible(text, parsed):
    if len(text)>450 or len(parsed)!=2 or any(s.on_part_id or s.pose or not s.target_seat_id for s in parsed):
        return None
    kinds = tuple(s.part_id.split("_")[0] for s in parsed)
    named = PART.findall(text.lower())
    if len(set(kinds))!=2 or set(named)!=set(kinds) or UNSUPPORTED.search(text):
        return None
    return kinds


def decisive(text, kinds):
    """Explicit first/last annotations on an already bound pair take precedence over a learned score."""
    mentions = list(dict.fromkeys(PART.findall(text)))
    if NEUTRAL.search(text):
        return 2
    for i,k in enumerate(kinds):
        if re.search(rf"\b(?:give the {k} priority|{k} (?:has|takes) priority)\b",text):
            return i
        if re.search(rf"\bsave the {k} for last\b",text):
            return 1-i
    for i,word in enumerate(("former","latter")):
        if re.search(rf"\b{word} (?:goes|comes) first\b",text):
            return kinds.index(mentions[i])
    if re.search(r"\bin reverse (?:sequence|order)\b",text):
        return kinds.index(mentions[1])
    return None


class Classifier:
    def __init__(self, root):
        import torch
        from transformers import AutoTokenizer, T5ForConditionalGeneration
        from peft import PeftModel
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        base = root/"language/base"
        self.tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
        model = T5ForConditionalGeneration.from_pretrained(base, local_files_only=True)
        self.m = PeftModel.from_pretrained(model,root/"order/adapter",local_files_only=True).merge_and_unload().eval().to(self.device)
        self.cols = [self.tok.encode(s,add_special_tokens=False)[0] for s in "ABC"]

    @lru_cache(maxsize=64)
    def predict(self,text,a,b):
        import torch
        with torch.inference_mode():
            x=self.tok(list(prompts(text,a,b)),padding=True,return_tensors="pt").to(self.device)
            d=x.input_ids.new_zeros((2,1))
            p=self.m(**x,decoder_input_ids=d,use_cache=False).logits[:,0,self.cols].float().softmax(-1)
            l,r=p[0],p[1,[1,0,2]]
            choice=int(l.argmax())
            if choice!=int(r.argmax()) or not bool(torch.isfinite(p).all()) or min(l[choice].item(),r[choice].item())<.90:
                return None
            return choice


class OrderPlanner(RepairPlanner):
    classifier = None
    preserve_on_abstain = False

    def _priority(self, text, parsed, scheduled):
        text = text.lower()
        kinds = eligible(text,parsed)
        if kinds is None:
            return scheduled
        i = decisive(text,kinds)
        if i is None and self.classifier:
            i = self.classifier.predict(text,*kinds)
        if i == 2 or (i is None and self.preserve_on_abstain):
            return scheduled
        return list(reversed(parsed)) if i == 1 else parsed


class Fixed(RepairPolicy):
    def _initialize(self, perception):
        super()._initialize(perception)
        self.planner=OrderPlanner(perception)


class Policy(Fixed):
    def _initialize(self, perception):
        super()._initialize(perception)
        self.planner.classifier=Classifier(Path(os.environ.get("RC_WEIGHTS_DIR","/weights")))


class Guarded(Policy):
    def _initialize(self, perception):
        super()._initialize(perception)
        self.planner.preserve_on_abstain = True
