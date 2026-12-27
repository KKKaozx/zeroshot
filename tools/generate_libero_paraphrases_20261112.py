"""为 LIBERO 四个正式套件的 40 条指令生成换说法候选（只生成候选，不做最终选择）。

- 原指令取自 F:/LIBERO/<suite>/*.hdf5 的 problem_info.language_instruction（和训练用的一致）。
- 用本机 Qwen2.5-7B-Instruct Q4_K_M + llama.cpp b11960（Vulkan1 = RTX 4060），只在 127.0.0.1 运行，离线。
- 每条指令请求 2 次（seed 1、2，temperature 0.8），每次要 12 条，JSON Schema 限定格式。
- 然后做机械检查：去重、不能和原句相同、必须保留原句里的物体和位置词（见 required_words）。
- 通过机械检查的候选还要逐条人工式审阅，才能进入最终清单。

用法：training_cache/libero_native_env_v1/Scripts/python.exe tools/generate_libero_paraphrases_20261112.py
输出：reports/libero_paraphrase_bank_20261112/（candidates.json、raw/、server 日志）
"""
import glob
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.request

import h5py

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/libero_paraphrase_bank_20261112'
ASSETS = ROOT / 'baselines/qwen25_7b_gguf_assets_20261030'
SUITES = ['libero_spatial', 'libero_object', 'libero_goal', 'libero_10']
PER_CALL = 12
SEEDS = [1, 2]
# 这些词可以换掉或省略（动词、冠词、虚词）；其余词（物体、颜色、位置关系、both 等）必须原样出现
FREE = {'the', 'a', 'an', 'it', 'and', 'of', 'to', 'from', 'up', 'pick', 'place', 'put', 'open', 'close', 'turn', 'push'}

# 第一轮后合格候选不足 10 条的指令，重跑时在请求里加的提示（2026-11-12，只用于 --hint 运行）
HINTS = {9: "Keep the words 'on the wooden cabinet' (or 'on top of the wooden cabinet') that say where the bowl is now. "
            "Do not change them to 'from the wooden cabinet', because that could mean inside the cabinet.",
         21: 'Keep both steps in order: first open the top drawer, then put the bowl inside it. Every rewrite must say to open the drawer.',
         22: "The robot must push the plate along the surface (push or slide). Do not change it to picking up, placing, setting or just moving."}

SYSTEM = (
    "You rewrite short robot instructions. Each rewrite must ask the robot to do exactly the same thing in the same scene.\n"
    "Rules:\n"
    "1. Keep every object name exactly as written, including all of its words (for example 'black bowl', 'cream cheese box', "
    "'yellow and white mug', 'alphabet soup'). Do not use synonyms for objects, do not add or drop adjectives or colours.\n"
    "2. Keep every location and relation exactly: in, inside, on, on top of, next to, between, from, front, back, left, right, "
    "top, middle, bottom, center. Keep every location phrase that identifies which object is meant.\n"
    "3. Keep all steps and their order. Do not add new steps, conditions, manners (such as 'gently', 'slowly', 'carefully') or purposes.\n"
    "4. You may change verbs to ones with the same meaning (pick up -> grab, take, lift; put/place -> set, put down; "
    "turn on -> switch on; close -> shut), change the sentence structure, or use a polite request form.\n"
    "5. Each rewrite is one plain English imperative sentence or polite request. Make the rewrites differ from each other "
    "and from the original.")


def instructions():
    rows = []
    for suite in SUITES:
        for i, f in enumerate(sorted(glob.glob('F:/LIBERO/%s/*.hdf5' % suite))):
            with h5py.File(f, 'r') as h:
                text = json.loads(h['data'].attrs['problem_info'])['language_instruction'].strip()
            rows.append({'suite': suite, 'index': i, 'file': Path(f).name, 'instruction': text})
    assert len(rows) == 40, len(rows)
    return rows


def extract(content):
    """取出模型返回里的句子。服务端没有严格执行 JSON Schema，有时返回 {"1": "..."} 或把句子放在键里。"""
    try:
        obj = json.loads(content)
    except Exception:
        return []
    if isinstance(obj, dict) and isinstance(obj.get('rewrites'), list):
        return [x for x in obj['rewrites'] if isinstance(x, str)]
    out = []
    if isinstance(obj, dict):
        for key, val in obj.items():
            if isinstance(val, str) and len(val.split()) >= 3:
                out.append(val)
            elif len(key.split()) >= 3:
                out.append(key)
    elif isinstance(obj, list):
        out = [x for x in obj if isinstance(x, str)]
    return out


def words(s):
    return re.findall(r"[a-z]+", s.lower())


def required_words(instr):
    return sorted(set(w for w in words(instr) if w not in FREE))


def check(instr, cand):
    c = cand.strip()
    problems = []
    if words(c) == words(instr):
        problems.append('same as original')
    have = set(words(c))
    miss = [w for w in required_words(instr) if w not in have]
    if miss:
        problems.append('missing ' + ','.join(miss))
    if len(c) > 3 * len(instr) + 40:
        problems.append('too long')
    return problems


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', type=int, nargs='*', help='只重跑这些编号，结果并入已有 candidates.json')
    ap.add_argument('--seeds', type=int, nargs='*', default=SEEDS)
    ap.add_argument('--hint', action='store_true', help='在请求里加 HINTS 中的提示')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    OUT.mkdir(parents=True, exist_ok=True); (OUT / 'raw').mkdir(exist_ok=True)
    rows = instructions()
    used = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                          capture_output=True, text=True, check=True).stdout.split()[0]
    if int(used) > 1024:
        raise RuntimeError('GPU busy')
    with socket.socket() as p:
        p.bind(('127.0.0.1', 0)); port = p.getsockname()[1]
    exe = ASSETS / 'runtime/llama-server.exe'
    cmd = [str(exe), '-m', str(ASSETS / 'qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf'), '--device', 'Vulkan1',
           '--n-gpu-layers', '99', '--fit', 'off', '--ctx-size', '4096', '--parallel', '1', '--threads', '4',
           '--batch-size', '256', '--ubatch-size', '128', '--no-warmup', '--host', '127.0.0.1', '--port', str(port),
           '--offline', '--no-webui']
    env = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_ARG_')}
    env['LLAMA_ARG_OFFLINE'] = '1'
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = 'http://127.0.0.1:%d' % port
    schema = {'type': 'object', 'properties': {'rewrites': {'type': 'array', 'items': {'type': 'string'},
              'minItems': PER_CALL, 'maxItems': PER_CALL}}, 'required': ['rewrites']}
    old = json.loads((OUT / 'candidates.json').read_text(encoding='utf-8')) if args.only else None
    result = {'model': 'Qwen/Qwen2.5-7B-Instruct-GGUF Q4_K_M rev bb5d59e06d9551d752d08b292a50eb208b07ab1f',
              'runtime': 'llama.cpp b11960 Vulkan1', 'system_prompt': SYSTEM, 'seeds': SEEDS, 'per_call': PER_CALL,
              'temperature': 0.8, 'free_words': sorted(FREE), 'instructions': []}
    with (OUT / 'server.stdout.log').open('wb') as so, (OUT / 'server.stderr.log').open('wb') as se:
        proc = subprocess.Popen(cmd, cwd=exe.parent, stdout=so, stderr=se, env=env, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            t0 = time.monotonic()
            while True:
                if proc.poll() is not None:
                    raise RuntimeError('server exited; see server.stderr.log')
                try:
                    with opener.open(base + '/health', timeout=2) as r:
                        if json.load(r).get('status') == 'ok':
                            break
                except Exception:
                    pass
                if time.monotonic() - t0 > 300:
                    raise TimeoutError('model load > 300 s')
                time.sleep(.5)
            print('READY %.0f s' % (time.monotonic() - t0), flush=True)
            for k, row in enumerate(rows):
                if args.only is not None and k not in args.only:
                    continue
                prev = old['instructions'][k] if old else None
                cands = [c['text'] for c in prev['candidates']] if prev else []
                for seed in args.seeds:
                    body = {'messages': [{'role': 'system', 'content': SYSTEM},
                                         {'role': 'user', 'content': 'Original instruction: "%s"\nWrite %d different rewrites.'
                                          % (row['instruction'], PER_CALL) + (('\n' + HINTS[k]) if args.hint and k in HINTS else '')}],
                            'temperature': 0.8, 'top_p': 0.95, 'seed': seed, 'max_tokens': 900, 'stream': False,
                            'response_format': {'type': 'json_schema', 'schema': schema}}
                    req = urllib.request.Request(base + '/v1/chat/completions', data=json.dumps(body).encode(),
                                                 headers={'Content-Type': 'application/json'})
                    with opener.open(req, timeout=180) as r:
                        native = json.loads(r.read())
                    (OUT / 'raw' / ('%02d_seed%d.json' % (k, seed))).write_text(json.dumps(native, indent=1), encoding='utf-8')
                    got = extract(native['choices'][0]['message']['content'])
                    if not got:
                        print('PARSE_FAIL', k, seed, flush=True)
                    cands += got
                seen, items = set(), []
                for c in cands:
                    c = ' '.join(c.split())
                    key = ' '.join(words(c))
                    if key in seen:
                        continue
                    seen.add(key)
                    items.append({'text': c, 'auto_problems': check(row['instruction'], c)})
                row = dict(row, required_words=required_words(row['instruction']), candidates=items,
                           auto_pass=sum(not i['auto_problems'] for i in items),
                           seeds=(prev.get('seeds', SEEDS) if prev else []) + list(args.seeds),
                           hint_seeds=(prev or {}).get('hint_seeds', []) + (list(args.seeds) if args.hint and k in HINTS else []),
                           hint=HINTS.get(k) if args.hint else (prev or {}).get('hint'))
                if old:
                    old['instructions'][k] = row; result = old
                else:
                    result['instructions'].append(row)
                (OUT / 'candidates.json').write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
                print('%02d %-15s pass %2d/%2d  %s' % (k, row['suite'], row['auto_pass'], len(items), row['instruction']), flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == '__main__':
    main()
