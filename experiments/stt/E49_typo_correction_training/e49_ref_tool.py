# -*- coding: utf-8 -*-
"""E49 정답 만들기 화면 (12-08, 사용자 "엉 추천대로 해 2-02로 정답 만들게"). 맥에서만 — 소리 · 받아쓰기 · 정답은 맥 전용 ~/E49_데이터/.

  python3 experiments/stt/E49_typo_correction_training/e49_ref_tool.py [2-02]
    입력: ~/겹침라벨_1205/원자료/<녹음>/{audio.pcm, audio.json, utts.jsonl}  (12-01 실시간 회의 원자료, 서비스 받아쓰기 그대로)
    출력: ~/E49_데이터/정답_<녹음>/{<녹음>_ch1.wav, index.html}
화면: 조각(서비스가 자른 발언)마다 ▶ 듣기(앞뒤 0.3초) · 서비스 받아쓰기(B0) · 고칠 칸(B0로 채워 둠) · 표시(시스템 목소리 / 알아듣기 어려움) · 들음 확인.
고친 것은 브라우저에 저절로 남고(localStorage), [정답 파일 저장]으로 <녹음>_정답.json을 내려받는다 → ~/E49_데이터/정답_<녹음>/로 옮긴다.
소리는 서비스 받아쓰기가 들은 ch1(E39와 같음). 이 스크립트는 글자를 화면에 찍지 않는다.
"""
import json, os, sys, wave
import numpy as np

REC = sys.argv[1] if len(sys.argv) > 1 else '2-02'
SRC = os.path.expanduser(f'~/겹침라벨_1205/원자료/{REC}')
OUT = os.path.expanduser(f'~/E49_데이터/정답_{REC}')
PAD = 0.3

HTML = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>정답 만들기 · __REC__</title>
<style>
body{font-family:-apple-system,"Apple SD Gothic Neo",sans-serif;margin:0;background:#f6f7f9;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:12px 20px;z-index:2}
h1{font-size:18px;margin:0 0 6px}
.help{font-size:13px;color:#444;line-height:1.55;margin:0}
.bar{display:flex;gap:12px;align-items:center;margin-top:8px;font-size:13px}
button{font-size:13px;padding:5px 10px;border:1px solid #bbb;border-radius:6px;background:#fff;cursor:pointer}
button.save{background:#002060;color:#fff;border-color:#002060}
main{padding:12px 20px 80px}
.row{background:#fff;border:1px solid #e2e2e2;border-radius:8px;padding:10px 12px;margin:8px 0;display:grid;grid-template-columns:70px 1fr;gap:8px}
.row.done{border-left:5px solid #3a8f5c}.row.cur{box-shadow:0 0 0 2px #5B7DB8}
.meta{font-size:12px;color:#666}.meta b{font-size:15px;color:#222}
.b0{font-size:13px;color:#777;margin-bottom:4px}
textarea{width:100%;box-sizing:border-box;font-size:16px;line-height:1.5;padding:6px 8px;border:1px solid #bbb;border-radius:6px;resize:vertical;min-height:40px}
.flags{font-size:12px;color:#555;margin-top:4px;display:flex;gap:14px}
</style></head><body>
<header><h1>__REC__ 정답 만들기 — 들은 그대로 적기</h1>
<p class="help">① 조각마다 <b>▶ 듣기</b>를 누르고(앞뒤 0.3초 더) 그 조각에서 <b>실제로 한 말</b>로 고쳐 주세요. 칸에는 서비스 받아쓰기(B0)가 미리 들어 있어요 — 맞아 보여도 꼭 듣고 확인해 주세요.<br>
② 띄어쓰기 · 문장부호는 채점에서 빠지니 신경 쓰지 않아도 돼요. 숫자는 보통 글로 쓰는 꼴(3만 원, 2시, 20명). <b>군말(어, 음, 그…)은 빼고</b> 적어 주세요.<br>
③ 조각 경계에서 잘린 말은 이 조각 소리에 들리는 만큼만. 두 사람 말이 겹치면 크게 들리는 말만. 진행 보조(스피커) 목소리면 <b>시스템 목소리</b>, 도저히 못 알아들으면 <b>알아듣기 어려움</b>(둘 다 채점에서 뺌).<br>
④ 고친 것은 이 브라우저에 저절로 남아요. 끝나면 <b>정답 파일 저장</b> → 내려받은 파일을 그대로 두시면 제가 옮길게요. 단축키: 칸 안에서 <b>⌘↵</b> = 확인하고 다음 조각 듣기, <b>⌥↵</b> = 이 조각 다시 듣기.</p>
<div class="bar"><span id="prog"></span><label>속도 <select id="rate"><option>0.75</option><option selected>1</option><option>1.25</option></select></label>
<button class="save" onclick="save()">정답 파일 저장</button><button onclick="if(confirm('저장된 고침을 모두 지울까요?')){localStorage.removeItem(KEY);location.reload()}">처음부터</button></div></header>
<main id="m"></main>
<audio id="au" src="__WAV__" preload="auto"></audio>
<script>
const U=__UTTS__, KEY='e49_ref___REC__', au=document.getElementById('au');
let st=JSON.parse(localStorage.getItem(KEY)||'{}'), stopAt=null, cur=-1;
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function persist(){localStorage.setItem(KEY,JSON.stringify(st));prog()}
function prog(){const d=U.filter(u=>st[u.i]&&st[u.i].done).length;document.getElementById('prog').textContent=`확인 ${d} / ${U.length}`}
function play(k){const u=U[k];cur=k;document.querySelectorAll('.row').forEach(r=>r.classList.remove('cur'));
  const r=document.getElementById('r'+k);r.classList.add('cur');
  au.playbackRate=+document.getElementById('rate').value;au.currentTime=Math.max(0,u.s-__PAD__);stopAt=u.e+__PAD__;au.play()}
au.addEventListener('timeupdate',()=>{if(stopAt!==null&&au.currentTime>=stopAt){au.pause();stopAt=null}});
function row(u,k){const s=st[u.i]||{};const div=document.createElement('div');div.className='row'+(s.done?' done':'');div.id='r'+k;
  div.innerHTML=`<div class="meta"><b>${k+1}</b><br>참석자${u.spk==null?'?':u.spk+1}<br>${u.s.toFixed(1)}초<br><button>▶ 듣기</button></div>
  <div><div class="b0">받아쓰기: ${esc(u.b0)}</div><textarea rows="2"></textarea>
  <div class="flags"><label><input type="checkbox" data-f="sys"> 시스템 목소리</label><label><input type="checkbox" data-f="unk"> 알아듣기 어려움</label><label><input type="checkbox" data-f="done"> 들음 확인</label></div></div>`;
  const ta=div.querySelector('textarea');ta.value=s.ref!=null?s.ref:u.b0;
  ta.addEventListener('input',()=>{(st[u.i]=st[u.i]||{}).ref=ta.value;persist()});
  ta.addEventListener('keydown',e=>{if(e.key==='Enter'&&e.metaKey){e.preventDefault();mark(k,true);if(k+1<U.length){const n=document.getElementById('r'+(k+1));n.scrollIntoView({block:'center'});n.querySelector('textarea').focus();play(k+1)}}
    else if(e.key==='Enter'&&e.altKey){e.preventDefault();play(k)}});
  div.querySelector('button').onclick=()=>{play(k);ta.focus()};
  div.querySelectorAll('input[type=checkbox]').forEach(cb=>{cb.checked=!!s[cb.dataset.f];cb.onchange=()=>{const o=(st[u.i]=st[u.i]||{});o[cb.dataset.f]=cb.checked;if(o.ref==null)o.ref=ta.value;persist();div.classList.toggle('done',!!o.done)}});
  return div}
function mark(k,v){const u=U[k],o=(st[u.i]=st[u.i]||{});o.done=v;if(o.ref==null)o.ref=document.querySelector('#r'+k+' textarea').value;
  document.querySelector('#r'+k+' input[data-f=done]').checked=v;document.getElementById('r'+k).classList.toggle('done',v);persist()}
function save(){const out={rec:'__REC__',made:new Date().toISOString(),rule:'군말 뺌 · 숫자 보통 꼴 · 띄어쓰기/문장부호 무시 · sys/unk는 채점에서 뺌',
  utts:U.map(u=>{const s=st[u.i]||{};return {i:u.i,start_ms:u.start_ms,end_ms:u.end_ms,ref:s.ref!=null?s.ref:u.b0,edited:s.ref!=null&&s.ref!==u.b0,sys:!!s.sys,unk:!!s.unk,done:!!s.done}})};
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:'application/json'}));a.download='__REC___정답.json';a.click()}
const m=document.getElementById('m');U.forEach((u,k)=>m.appendChild(row(u,k)));prog();
</script></body></html>'''


def main():
    meta = json.load(open(os.path.join(SRC, 'audio.json')))
    assert meta['rate'] == 16000 and meta['channels'] == 2 and meta['format'] == 'S16_LE', meta
    pcm = np.fromfile(os.path.join(SRC, 'audio.pcm'), dtype='<i2').reshape(-1, 2)
    os.makedirs(OUT, exist_ok=True)
    wav = f'{REC}_ch1.wav'
    with wave.open(os.path.join(OUT, wav), 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm[:, 1].astype('<i2').tobytes())
    utts = [json.loads(l) for l in open(os.path.join(SRC, 'utts.jsonl'), encoding='utf-8') if l.startswith('{')]
    utts = [u for u in utts if 'start_ms' in u]
    t0 = meta['start_ms']
    U = [{'i': k, 'start_ms': u['start_ms'], 'end_ms': u['end_ms'], 's': round((u['start_ms'] - t0) / 1000, 3),
          'e': round((u['end_ms'] - t0) / 1000, 3), 'spk': u.get('spk'), 'b0': u['text'].strip()} for k, u in enumerate(utts)]
    html = (HTML.replace('__UTTS__', json.dumps(U, ensure_ascii=False).replace('<', '\\u003c'))
            .replace('__WAV__', wav).replace('__PAD__', str(PAD)).replace('__REC__', REC))
    open(os.path.join(OUT, 'index.html'), 'w', encoding='utf-8').write(html)
    dur = len(pcm) / 16000
    print(f'{REC}: 조각 {len(U)}개 · 소리 {dur:.1f}초 (ch1) · 첫 조각 {U[0]["s"]:.1f}초 · 마지막 끝 {U[-1]["e"]:.1f}초 → {OUT}/index.html')


if __name__ == '__main__':
    main()
