# -*- coding: utf-8 -*-
"""E39 M2 — 미세 학습 체크포인트를 보드용 sherpa-onnx SenseVoice int8로 바꾼다 (12-07, 데이터센터 CPU).

sherpa-onnx가 공식 모델을 만들 때 쓴 export-onnx.py(보드 ~/stt_eval/models/sherpa-onnx-sense-voice-…-2024-07-17/, k2-fsa)와
같은 forward · 같은 메타데이터 · 같은 양자화(MatMul만 QUInt8)를 쓰고, 가중치만 체크포인트에서 읽는다.
  cd code/SenseVoice && python ../e39_export.py --model-dir <SenseVoiceSmall> [--ckpt exp/sv_ft1/model.pt.ep2] --out <폴더>
    → <폴더>/model.int8.onnx · tokens.txt  (--ckpt 없으면 원본 가중치: 공식 int8과 같은지 맞춰 보는 용도)
"""
import argparse, hashlib, os, sys
from typing import Any, Dict, Tuple

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

sys.path.insert(0, os.getcwd())
from model import SenseVoiceSmall  # noqa: E402 — SenseVoice 저장소의 model.py


def add_meta_data(filename: str, meta_data: Dict[str, Any]):
    model = onnx.load(filename)
    while len(model.metadata_props):
        model.metadata_props.pop()
    for key, value in meta_data.items():
        meta = model.metadata_props.add()
        meta.key = key
        meta.value = str(value)
    onnx.save(model, filename)


def modified_forward(self, x, x_length, language, text_norm):
    language_query = self.embed(language).unsqueeze(1)
    text_norm_query = self.embed(text_norm).unsqueeze(1)
    event_emo_query = self.embed(torch.LongTensor([[1, 2]])).repeat(x.size(0), 1, 1)
    x = torch.cat((language_query, event_emo_query, text_norm_query, x), dim=1)
    x_length += 4
    encoder_out, encoder_out_lens = self.encoder(x, x_length)
    if isinstance(encoder_out, tuple):
        encoder_out = encoder_out[0]
    return self.ctc.ctc_lo(encoder_out)


def load_cmvn(filename) -> Tuple[str, str]:
    neg_mean = inv_stddev = None
    with open(filename) as f:
        for line in f:
            if not line.startswith('<LearnRateCoef>'):
                continue
            t = line.split()[3:-1]
            if neg_mean is None:
                neg_mean = ','.join(t)
            else:
                inv_stddev = ','.join(t)
    return neg_mean, inv_stddev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    kw = dict(device='cpu', disable_update=True)
    if a.ckpt:
        kw['init_param'] = a.ckpt
    model, params = SenseVoiceSmall.from_pretrained(model=a.model_dir, **kw)
    model.eval()
    w = model.ctc.ctc_lo.weight.detach().float()
    print('가중치', a.ckpt or '원본', 'ctc_lo 합', round(float(w.sum()), 4), 'md5', hashlib.md5(w.numpy().tobytes()).hexdigest()[:8], flush=True)

    sp = params['tokenizer'].sp
    with open(os.path.join(a.out, 'tokens.txt'), 'w', encoding='utf-8') as f:
        for i in range(sp.vocab_size()):
            f.write(f'{sp.id_to_piece(i)} {i}\n')

    model.__class__.forward = modified_forward
    x = torch.randn(2, 100, 560, dtype=torch.float32)
    x_length = torch.tensor([80, 100], dtype=torch.int32)
    language = torch.tensor([0, 3], dtype=torch.int32)
    text_norm = torch.tensor([14, 15], dtype=torch.int32)
    fp32 = os.path.join(a.out, 'model.onnx')
    torch.onnx.export(model, (x, x_length, language, text_norm), fp32, opset_version=13,
                      input_names=['x', 'x_length', 'language', 'text_norm'], output_names=['logits'],
                      dynamic_axes={'x': {0: 'N', 1: 'T'}, 'x_length': {0: 'N'}, 'language': {0: 'N'},
                                    'text_norm': {0: 'N'}, 'logits': {0: 'N', 1: 'T'}})
    neg_mean, inv_stddev = load_cmvn(params['frontend_conf']['cmvn_file'])
    meta = {
        'lfr_window_size': params['frontend_conf']['lfr_m'], 'lfr_window_shift': params['frontend_conf']['lfr_n'],
        'normalize_samples': 0, 'neg_mean': neg_mean, 'inv_stddev': inv_stddev, 'model_type': 'sense_voice_ctc',
        'version': '2', 'model_author': 'iic', 'maintainer': 'k2-fsa', 'vocab_size': sp.vocab_size(),
        'comment': 'iic/SenseVoiceSmall' + (f' + E39 M2 {os.path.basename(a.ckpt)}' if a.ckpt else ''),
        'lang_auto': model.lid_dict['auto'], 'lang_zh': model.lid_dict['zh'], 'lang_en': model.lid_dict['en'],
        'lang_yue': model.lid_dict['yue'], 'lang_ja': model.lid_dict['ja'], 'lang_ko': model.lid_dict['ko'],
        'lang_nospeech': model.lid_dict['nospeech'], 'with_itn': model.textnorm_dict['withitn'],
        'without_itn': model.textnorm_dict['woitn'], 'url': 'https://huggingface.co/FunAudioLLM/SenseVoiceSmall',
    }
    add_meta_data(fp32, meta)
    quantize_dynamic(model_input=fp32, model_output=os.path.join(a.out, 'model.int8.onnx'),
                     op_types_to_quantize=['MatMul'], weight_type=QuantType.QUInt8)
    os.remove(fp32)
    print('끝', a.out, flush=True)


if __name__ == '__main__':
    torch.manual_seed(20240717)
    main()
