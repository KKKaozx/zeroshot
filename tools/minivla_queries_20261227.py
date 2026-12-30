"""MiniVLA, protocol V3 section 7: everything that needs the model. No simulation. Details: reports/minivla_test_20261227/SECTION7_CHOICES.md
python tools/minivla_queries_20261227.py language   instruction only: mean of the last layer over the words of the instruction (sentences of A, B, C and all trained instructions). Reads no outcome
python tools/minivla_queries_20261227.py first      first image: action chunk (E) and the vectors that produce the 7 action tokens (D), for the sentences of C and the trained instructions. Reads no outcome
python tools/minivla_queries_20261227.py moments    saved images of the failed episodes and of the original instructions. Reads A, B, C and orig; only after the rules of the check before acting are fixed
The formal run of first and moments needs --device cuda (default).
--device cpu, --limit n, --results folder, --output folder: for tests. Resumable."""
import argparse, collections, json, os, sys, time
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('part', choices=['language', 'first', 'moments']); ap.add_argument('--device', default='cuda'); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--results', type=Path); ap.add_argument('--output', type=Path); a = ap.parse_args()
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R/'tools'), str(R/'tools/check_before_acting_20261227')]
import data as d, minivla_section7_20261227 as s7
O = (a.output or s7.O).resolve(); O.mkdir(parents=True, exist_ok=True); tasks, TR, _ = d.mini(); refs_of = lambda e: TR[tasks[e]['scene']]      # [(goal number, text)]: all trained instructions of the scene
assert a.device == 'cuda' or a.part == 'language' or a.output, '正式运行要用显卡'
if a.part == 'moments':      # the selection is made before the model is loaded; it stops if a part is not complete
    jobs = s7.selection(a.results, test=bool(a.results)); (O/'selection.json').write_text(json.dumps(jobs, indent=1), encoding='utf-8')
import torch
from PIL import Image
if a.device == 'cpu': torch.set_num_threads(4)
sys.path.insert(0, str(R/'deployment/minivla_libero90_v1')); from load_minivla import load
torch.manual_seed(7); np.random.seed(7); m = load(a.device); tok = m.llm_backbone.tokenizer; keep = {}; vq = m.action_tokenizer.vq_vae; decode = vq.get_action_from_latent

def spy(z): keep['chunk'] = decode(z); return keep['chunk']
vq.get_action_from_latent = spy
norms = [x for n, x in m.llm_backbone.llm.named_modules() if n == 'model.norm']; assert len(norms) == 1
norms[0].register_forward_hook(lambda _, i, o: keep.setdefault('last', []).append(o[0, -1].detach().float().cpu().numpy()))
def prompt(text): b = m.get_prompt_builder(); b.add_turn(role='human', message='What action should the robot take to %s?' % text.lower()); return b.get_prompt()
def language(text):
    p = prompt(text); e = tok(p, truncation=True, return_offsets_mapping=True); k = p.index('robot take to ')+14; assert p[k:k+len(text)] == text.lower()
    pos = [i for i, (x, y) in enumerate(e['offset_mapping']) if y > k and x < k+len(text) and y > x]; ids = torch.tensor([e['input_ids']], device=m.device)
    with torch.inference_mode(): h = m.llm_backbone.llm(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states[-1][0].float().cpu().numpy()
    return h[pos[0]:pos[-1]+1].mean(0)
def query(agent, wrist, text):      # images as stored by the simulator -> normalised chunk [8, 7], the vectors of the 7 action tokens [7, width]
    keep.clear(); img = [Image.fromarray(np.ascontiguousarray(x[::-1])) for x in (agent, wrist)]
    with torch.inference_mode(): m.predict_action(img, text, unnorm_key='libero_90')
    c = keep['chunk']; c = np.asarray(c.detach().float().cpu() if torch.is_tensor(c) else c)[0]; assert c.shape == (8, 7) and len(keep['last']) >= 7, (c.shape, len(keep['last']))
    return c.astype(np.float32), np.stack(keep['last'][:7]).astype(np.float32)
def save(f, **k): tmp = f.with_name('tmp_'+f.name); np.savez(tmp, **k); os.replace(tmp, f)

t0 = time.time(); n = 0; say = lambda *x: print(time.strftime('%m-%d %H:%M'), *x, flush=True)
if a.part == 'language':
    S = s7.sentences()[:a.limit or None]; save(O/'language.npz', id=np.array([q['id'] for q in S]), X=np.stack([language(q['text']) for q in S]), refs=np.stack([language(t['text']) for t in tasks])); say('LANGUAGE_DONE', len(S), '%.0f s' % (time.time()-t0))
elif a.part == 'first':
    by = collections.defaultdict(list); [by[q['task']].append(q) for q in s7.sentences() if q['part'] == 'C']; (O/'first').mkdir(exist_ok=True)
    for e, L in sorted(by.items()):
        f = O/'first'/('env%02d.npz' % e)
        if f.exists(): continue
        if a.limit: L = L[:a.limit]
        z = np.load(d.O/'frames'/('test_%02d.npz' % e)); r = collections.defaultdict(list)
        for s in range(3):
            k = list(z['number']).index(s); im = z['agent'][k], z['wrist'][k]
            for name, T in (('', [q['text'] for q in L]), ('ref_', [t for _, t in refs_of(e)])): x = [query(*im, t) for t in T]; n += len(x); r[name+'E'].append([c for c, _ in x]); r[name+'D'].append([h.astype(np.float16) for _, h in x])
        save(f, id=np.array([q['id'] for q in L]), goals=np.array([g for g, _ in refs_of(e)]), **{k: np.array(v) for k, v in r.items()}); say('任务', e, '问了 %d 次，每次 %.2f 秒' % (n, (time.time()-t0)/n))      # E, D: [state, sentence, ...]
    say('FIRST_DONE')
else:
    st = json.loads((d.O/'mini_stats.json').read_text()) if (d.O/'mini_stats.json').exists() else {k: [float(x) for x in m.get_action_stats('libero_90')[k]] for k in ('q99', 'q01')}; hi, lo = np.array(st['q99']), np.array(st['q01'])
    real = lambda c: np.concatenate([.5*(c[:, :6]+1)*(hi-lo)[:6]+lo[:6], c[:, 6:]], 1); (O/'moments').mkdir(exist_ok=True); first = {}; left = [j for j in jobs if not (O/'moments'/(j['key'].replace(':', '_')+'.npz')).exists()][:a.limit or None]; say('一共 %d 个回合，还剩 %d 个' % (len(jobs), len(left))); last = 0
    for i, j in enumerate(left):
        name = j['key'].replace(':', '_')+'.npz'; z = np.load((a.results or s7.F)/'images'/j['part']/name); R_ = refs_of(j['env']); own = j['texts']; T = own+['']+[t for _, t in R_]; out = []
        for k, mo in enumerate(z['moments']):
            im = z['agent'][k], z['wrist'][k]; row = []
            for t in T:
                key = (j['env'], j['state'], t) if mo == 0 else None       # the first image is the same for all episodes of a task and state
                c = first.get(key) if key else None
                if c is None: c = query(*im, t)[0]; n += 1
                if key: first[key] = c
                row.append(c)
            out.append(row)
            if mo == 0 and a.device == 'cuda':      # on the processor (tests only) the other precision can change a nearly tied token
                c = row[0] if j['part'] != 'orig' else row[len(own)+1+[g for g, _ in R_].index(j['env'])]; assert np.abs(real(c)-np.array(j['first_chunk'])).max() < 1e-3, 'not the action of the run: '+j['key']
        save(O/'moments'/name, moments=z['moments'], chunks=np.array(out), goals=np.array([g for g, _ in R_]), own=len(own))      # chunks [moment, own texts + empty + trained instructions, 8, 7]
        if time.time()-last > 60 or i == len(left)-1: last = time.time(); say('已完成 %d/%d 个回合，还要约 %.1f 小时' % (i+1, len(left), (time.time()-t0)/(i+1)*(len(left)-i-1)/3600))
    say('MOMENTS_DONE')
