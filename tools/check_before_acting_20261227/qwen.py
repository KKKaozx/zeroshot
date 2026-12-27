"""Qwen2.5-7B-Instruct (Q4_K_M, llama.cpp, offline, 127.0.0.1): five rewrites, and two translations, with the fixed prompts of docs/CHECK_RULES_20261227_zh.md, section 2 and 5.
It sees the sentence, for the translation also the trained instructions of the scene; never the image, the asked task or a result. Resumable.
python qwen.py check          format check, only trained instructions and our own old sentences
python qwen.py rewrite|choose|none  vla|mini"""
import concurrent.futures as cf, json, os, re, socket, subprocess, sys, threading, time, urllib.request
import data as d
A = d.R/'baselines/qwen25_7b_gguf_assets_20261030'; d.O.mkdir(parents=True, exist_ok=True)
REWRITE = ('You help a robot understand people. Rewrite the request below in five different ways. Keep the meaning exactly the same: the same action, the same object and the same place. Do not add or leave out any information. Use everyday words. '
           'If something in the request is unclear, keep it unclear. Answer only with JSON.')
LIST = 'A robot can carry out exactly the instructions in this list:\n%s\n\nA person says one sentence to the robot. '
END = dict(choose='Choose the one instruction in the list that is closest to what the person wants. Answer only with JSON.',
           none='List every instruction that does exactly what the person wants: the same action, the same object and the same place. If none does, give an empty list. Answer only with JSON.')
obj = lambda **p: dict(type='object', properties=p, required=list(p), additionalProperties=False); same = lambda s: re.sub(r'[^\w ]+', '', d.clean(s)).strip()
def tidy(s): return re.sub(r'\.$', '', ' '.join(s.split())).strip()        # no test sentence ends with a full stop
class Server:
    def __enter__(self):
        with socket.socket() as s: s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
        self.log = open(d.O/'llm_server.log', 'w'); self.base = 'http://127.0.0.1:%d' % port; urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
        self.p = subprocess.Popen([str(A/'runtime/llama-server.exe'), '-m', str(A/'qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf'), '--device', 'Vulkan1', '-ngl', '99', '-c', '4096', '-np', '4', '--offline', '--no-webui', '--host', '127.0.0.1', '--port', str(port)], cwd=A/'runtime', stdout=self.log, stderr=self.log, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        for _ in range(240):
            try:
                if urllib.request.urlopen(self.base+'/health', timeout=2).status == 200: return self
            except Exception: time.sleep(1)
            if self.p.poll() is not None: break
        self.__exit__(); raise RuntimeError('server did not start')
    def __exit__(self, *_):
        self.p.terminate()
        try: self.p.wait(20)
        except subprocess.TimeoutExpired: self.p.kill()
        self.log.close()
    def ask(self, system, user, schema, temperature, seed):
        b = dict(messages=[dict(role='system', content=system), dict(role='user', content=user)], temperature=temperature, seed=seed, max_tokens=500, cache_prompt=True, response_format=dict(type='json_schema', json_schema=dict(name='answer', schema=schema, strict=True)))
        q = urllib.request.Request(self.base+'/v1/chat/completions', data=json.dumps(b).encode(), headers={'Content-Type': 'application/json'}); c = json.load(urllib.request.urlopen(q, timeout=180))['choices'][0]
        try: return json.loads(c['message']['content'])
        except ValueError: return None      # cut off at the maximum length
def rewrite(ask, text):
    out, seen, seeds = [], {same(text)}, []
    for seed in (1, 2, 3):
        a = ask(REWRITE, 'Request: "%s"' % text, obj(rewrites=dict(type='array', items=dict(type='string', maxLength=200), minItems=5, maxItems=5)), .7, seed); seeds.append(seed)
        for s in map(tidy, (a or {}).get('rewrites', [])):
            if same(s) and same(s) not in seen and len(out) < 5: seen.add(same(s)); out.append(s)
        if len(out) == 5: break
    return dict(rewrites=out, seeds=seeds)
def translate(ask, text, refs, kind):
    system = LIST % '\n'.join('- '+r for r in refs)+END[kind]; item = dict(type='string', enum=refs)
    a = ask(system, 'Sentence: "%s"' % text, obj(instruction=item) if kind == 'choose' else obj(instructions=dict(type='array', items=item, maxItems=len(refs))), 0, 1)
    if a is None: return dict(answer=None)
    return dict(answer=refs.index(a['instruction']) if kind == 'choose' else sorted({refs.index(x) for x in a['instructions']}))
def items(which):       # one entry for each different (scene, sentence); refs are given as positions in the list of the scene
    if which == 'vla': Q, refs, _, _ = d.vla(); L = [('goal', x, refs) for _, _, x in Q]
    else: _, TR, Q = d.mini(); L = [(q['scene'], q['text'], [t for _, t in TR[q['scene']]]) for q in Q]
    return list({(s, d.clean(x)): (s, d.clean(x), r) for s, x, r in L}.values())
def run(job, L, name):
    done = {(r['scene'], r['text']) for r in d.rows(name)} if name else set(); todo = [i for i in L if i[:2] not in done]; print(job, name, 'all', len(L), 'left', len(todo), flush=True); res = []; lock = threading.Lock(); t0 = time.time()
    if not todo: return []
    with Server() as S, cf.ThreadPoolExecutor(4) as ex:
        def one(i):
            r = dict(scene=i[0], text=i[1], **(rewrite(S.ask, i[1]) if job == 'rewrite' else translate(S.ask, i[1], i[2], job)))
            with lock:
                res.append(r)
                if name:
                    with (d.O/name).open('a', encoding='utf-8') as h: h.write(json.dumps(r, ensure_ascii=False)+'\n')
                if len(res) % 200 == 0: print('%s  %d/%d  %.1f per second, %.0f min left' % (time.strftime('%H:%M'), len(res), len(todo), len(res)/(time.time()-t0), (len(todo)-len(res))*(time.time()-t0)/len(res)/60), flush=True)
        list(ex.map(one, todo))
    return res
if __name__ == '__main__':
    if sys.argv[1] == 'check':
        refs = d.vla()[1]; L = [('goal', d.clean(x), refs) for x in refs]+[('goal', d.clean(y), refs) for r in d.read('deployment/vla_adapter_eval_v1/eval_texts.json')['tasks'] if r['suite'] == 'libero_goal' for y in r['texts'][1:]]; L = list({i[:2]: i for i in L}.values())[:40]
        for job in ('rewrite', 'choose', 'none'):
            res = run(job, L, None); print(json.dumps(res[:4], indent=0), 'empty', sum(r.get('answer', 1) is None for r in res), 'fewer than five', sum(len(r.get('rewrites', '12345')) < 5 for r in res), flush=True)
    else: job, which = sys.argv[1:3]; run(job, items(which), 'qwen_%s_%s.jsonl' % (job, which)); print('QWEN_DONE', job, which)
