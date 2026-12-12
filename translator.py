"""NLLB-200 + LoRA translator used by the FastAPI service (Phase 3)."""
import json
import os
import re
import threading
import time
import unicodedata

import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# API language code -> display name. The codes must exist in adapter/lang_config.json.
LANGUAGES = {
    "bcl_South": "Bikol (Virac)",
    "eng_Latn": "English",
    "tgl_Latn": "Tagalog",
}
MAX_SENTENCES = 6        # longer inputs are cut after this many sentences


def clean(text: str) -> str:
    """Same cleaning as in Phase 2, so inference sees the text the way training did."""
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> list:
    """The model was trained on single sentences, so longer text is translated sentence by sentence."""
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s]


class Translator:
    def __init__(self, adapter_dir: str, num_beams: int = 2):
        with open(os.path.join(adapter_dir, "lang_config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        self.max_len = cfg["max_len"]
        self.num_beams = max(2, num_beams)               # beam search >= 2 is needed for the confidence score
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.lock = threading.Lock()                     # one generate() at a time keeps latency stable

        self.tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
        self.lang_id = {k: self.tokenizer.convert_tokens_to_ids(v) for k, v in cfg["lang_token"].items()}

        base = AutoModelForSeq2SeqLM.from_pretrained(cfg["base_model"])
        model = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()   # bake LoRA in: no adapter overhead
        if self.device == "cuda":
            model = model.half()
        self.model = model.to(self.device).eval()

        self.translate("Mayad na aga.", "bcl_South", "eng_Latn")                  # warm-up so request #1 is fast

    def _encode(self, sentence: str, lang: str) -> list:
        """[language tag] + tokens + </s>, exactly the format used for training."""
        ids = self.tokenizer(sentence, add_special_tokens=False)["input_ids"][: self.max_len - 2]
        return [self.lang_id[lang]] + ids + [self.tokenizer.eos_token_id]

    @torch.inference_mode()
    def translate(self, text: str, src: str, tgt: str):
        """Returns (translated_text, confidence_score or None, latency_ms)."""
        start = time.perf_counter()
        sentences = split_sentences(clean(text))[:MAX_SENTENCES]
        if not sentences:
            raise ValueError("Nothing to translate")

        rows = [self._encode(s, src) for s in sentences]
        pad_id = self.tokenizer.pad_token_id
        longest = max(len(r) for r in rows)
        input_ids = torch.tensor([r + [pad_id] * (longest - len(r)) for r in rows], device=self.device)
        attention_mask = (input_ids != pad_id).long()

        with self.lock:
            out = self.model.generate(
                input_ids=input_ids, attention_mask=attention_mask,
                forced_bos_token_id=self.lang_id[tgt],
                num_beams=self.num_beams, max_new_tokens=self.max_len,
                return_dict_in_generate=True, output_scores=True,
            )
        translations = self.tokenizer.batch_decode(out.sequences, skip_special_tokens=True)

        # Confidence = geometric-mean token probability of the best beam (0-1), averaged over sentences.
        # It is a heuristic signal, not a calibrated probability.
        seq_scores = getattr(out, "sequences_scores", None)
        confidence = None if seq_scores is None else round(float(torch.exp(seq_scores).mean()), 2)

        latency_ms = int((time.perf_counter() - start) * 1000)
        return " ".join(translations), confidence, latency_ms
