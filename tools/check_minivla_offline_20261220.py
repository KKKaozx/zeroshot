"""CPU only, no simulator: does the loaded MiniVLA reproduce demonstration actions, and for which image orientation?
These are training demonstrations, so this checks the wiring and says nothing about success rates."""
import json, os, sys, time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = ''
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R/'deployment/minivla_libero90_v1'))
import numpy as np, torch; torch.set_num_threads(4)
import h5py
from PIL import Image
from load_minivla import load, to_env
t0 = time.time(); m = load('cpu'); print('loaded %.0f s, %.2f billion parameters' % (time.time()-t0, sum(p.numel() for p in m.parameters())/1e9), flush=True)
sel = json.load(open(R/'reports/competing_task_design_20261220/libero90_selected.json', encoding='utf-8'))
tasks = [v[i] for v in sel.values() for i in (0, 3)]
views = {'flipud': lambda x: x[::-1], 'rot180': lambda x: x[::-1, ::-1], 'raw': lambda x: x}
img = lambda x: Image.fromarray(np.ascontiguousarray(x)).resize((224, 224), Image.Resampling.LANCZOS)
rows = []; t0 = time.time()
for t in tasks:
    with h5py.File(Path('F:/LIBERO/libero_90')/t['file'], 'r') as h:
        g = h['data/demo_0']; n = len(g['actions'])
        for k in (int(n*.2), int(n*.45), int(n*.7)):
            a = g['actions'][k]; o = [g['obs/agentview_rgb'][k], g['obs/eye_in_hand_rgb'][k]]
            for name, f in views.items(): rows.append((name, t['lang'], k, a.tolist(), to_env(m.predict_action([img(f(x)) for x in o], t['lang'], unnorm_key='libero_90')).tolist()))
    print(t['lang'], '%.0f s' % (time.time()-t0), flush=True)
for name in views:
    v = [r for r in rows if r[0] == name]; A = np.array([r[3] for r in v]); P = np.array([r[4] for r in v])
    print('%-7s %d frames | position corr %.3f | mean abs error %.3f (always zero: %.3f) | gripper agrees %d' % (name, len(v), np.corrcoef(A[:, :3].ravel(), P[:, :3].ravel())[0, 1], np.abs(A[:, :3]-P[:, :3]).mean(), np.abs(A[:, :3]).mean(), (np.sign(A[:, 6]) == P[:, 6]).sum()))
(R/'reports/minivla_check_20261220/offline.json').write_text(json.dumps(rows), encoding='utf-8')
# can the language be read without the image (place B), and do the instruction tokens change when the image is added (place C)?
tok = m.llm_backbone.tokenizer; b = m.get_prompt_builder(); b.add_turn('human', 'What action should the robot take to put the black bowl on the plate?'); ids = tok(b.get_prompt(), return_tensors='pt').input_ids
with torch.inference_mode():
    B = m.llm_backbone.llm(input_ids=ids, output_hidden_states=True).hidden_states
    px = {k: v[None] for k, v in m.vision_backbone.get_image_transform()([img(views['flipud'](x)) for x in o]).items()}
    C = m(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=px, output_hidden_states=True, return_dict=True).hidden_states
print('layers', len(B), 'without image', tuple(B[-1].shape), 'with image', tuple(C[-1].shape), 'same last token changes by', float((B[-1][0, -1]-C[-1][0, -1]).abs().max()))
