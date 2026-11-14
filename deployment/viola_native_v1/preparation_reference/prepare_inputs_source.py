"""Prepare the VIOLA native-control package inputs; no training/encoding/simulation.

VIOLA 本地副本的 agentview 图像已经是正向（清单第6项看图确认），而训练/评估代码 prepare_pixels 会把
原始 OpenGL 图像上下翻转一次。所以这里先把 VIOLA 图像翻成 OpenGL 方向再存，LIBERO 观测保持原样，
两边进入 DINO 时都是正向。
"""
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
BUNDLE=ROOT/'deployment/viola_native_v1'
VIOLA=Path('E:/dataset/VIOLA-dataset')
UPDATES=8192
sys.path.insert(0,str(BUNDLE))


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()


def main():
    import h5py
    import numpy as np
    from PIL import Image
    from transformers import CLIPTokenizer
    from safetensors import safe_open
    from native_data import (TASKS,TRAIN_DEMOS,DEVELOPMENT_DEMOS,FRAME_STRIDE,causal_chunks,fit_normalizer,
                             proprio_features,normalize_actions,prepare_pixels,viola_actions7)
    started=time.monotonic();out=ROOT/'reports/viola_native_preparation_20261103'
    if (out/'receipt.json').exists():raise FileExistsError('Preparation already bound; do not overwrite')
    out.mkdir(parents=True,exist_ok=True)
    clip=ROOT.parent/'hf_cache/models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41'
    parts=[];train_proprio=[];train_actions=[];bindings=[];sources={}
    for text_index,(task,instruction) in enumerate(TASKS.items()):
        path=VIOLA/task/'augmented_demo.hdf5';sources[task]={'path':str(path),'sha256':sha(path)}
        with h5py.File(path,'r') as f:
            group=f['data'];meta=json.loads(group.attrs['env_args'])['env_kwargs']
            c=meta['controller_configs']
            if (meta['robots']!='Panda' or meta['control_freq']!=20 or c['type']!='OSC_POSITION' or not c['control_delta']
                    or c['output_max']!=[.05]*3 or meta['camera_heights']!=128 or meta['camera_widths']!=128):
                raise ValueError('VIOLA controller/camera metadata differs from the checked contract: '+task)
            if int(group.attrs['num_demos'])!=100:raise ValueError('Expected 100 demos: '+task)
            for demo_id in list(TRAIN_DEMOS)+list(DEVELOPMENT_DEMOS):
                demo=group[f'demo_{demo_id}'];raw=demo['actions'][:]
                actions=viola_actions7(raw);targets,mask=causal_chunks(actions);count=len(targets)
                keep=np.arange(0,count,FRAME_STRIDE)
                rgb=demo['obs/agentview_rgb'][:count][keep][:,::-1]     # 正向 -> OpenGL 方向，prepare_pixels 再翻回正向
                proprio=np.concatenate((demo['obs/joint_states'][:count],demo['obs/gripper_states'][:count]),axis=1).astype(np.float32)
                if rgb.shape!=(len(keep),128,128,3) or not np.isfinite(proprio).all():raise ValueError('Observation shape/value differs')
                role=0 if demo_id in TRAIN_DEMOS else 1
                if role==0:train_proprio.append(proprio);train_actions.append(actions[1:])
                parts.append({'images':np.ascontiguousarray(rgb),'raw_proprio':proprio[keep],'raw_targets':targets[keep],'mask':mask[keep],
                    'previous_action':actions[:count][keep],'split':np.full(len(keep),role,np.uint8),
                    'demo_id':np.full(len(keep),demo_id,np.int16),'obs_index':keep.astype(np.int16),
                    'text_index':np.full(len(keep),text_index,np.uint8)})
                bindings.append({'task':task,'demo':demo_id,'role':'train' if role==0 else 'development','observations':count,
                    'samples':len(keep),'raw_actions_sha256':hashlib.sha256(raw.tobytes()).hexdigest()})
    normalizer=fit_normalizer(np.concatenate(train_proprio),np.concatenate(train_actions))
    normalizer['scope']='Fit VIOLA sort+stack train demos 0..79 only; rotation dims are constant 0 and decode to 0'
    arrays={key:np.concatenate([part[key] for part in parts]) for key in parts[0]}
    arrays['proprio']=proprio_features(arrays.pop('raw_proprio'),normalizer)
    arrays['targets']=normalize_actions(arrays['raw_targets'],normalizer)
    arrays['targets']*=arrays['mask']
    tokens=CLIPTokenizer.from_pretrained(clip,local_files_only=True)(list(TASKS.values()),padding=True,
        truncation=True,max_length=77,return_tensors='np')
    arrays['input_ids']=tokens['input_ids'];arrays['attention_mask']=tokens['attention_mask']
    rng=np.random.default_rng(42);train_ids=np.flatnonzero(arrays['split']==0)
    plan=rng.choice(train_ids,size=(UPDATES,16),replace=True)
    np.savez_compressed(BUNDLE/'inputs.npz',**arrays);np.savez_compressed(BUNDLE/'plan.npz',batches=plan)
    (BUNDLE/'normalizer.json').write_text(json.dumps(normalizer,indent=2)+'\n',encoding='utf-8',newline='\n')
    # 人工核对方向：第一个样本经过训练时同样的 prepare_pixels 后还原成图片
    pixels=prepare_pixels(arrays['images'][:1])[0].permute(1,2,0).numpy()
    mean=np.array([.48145466,.4578275,.40821073]);std=np.array([.26862954,.26130258,.27577711])
    Image.fromarray(np.clip((pixels*std+mean)*255,0,255).astype(np.uint8)).save(out/'orientation_check_first_sample.png')
    text_hash=hashlib.sha256();keys=[]
    with safe_open(clip/'model.safetensors',framework='pt',device='cpu') as weights:
        for name in sorted(k for k in weights.keys() if k.startswith('text_model.')):
            if name.endswith('position_ids'):continue
            value=weights.get_tensor(name);keys.append(name)
            text_hash.update(name.encode());text_hash.update(value.contiguous().numpy().tobytes())
    config=json.loads((clip/'config.json').read_text(encoding='utf-8'))
    (BUNDLE/'text_config.json').write_text(json.dumps(config['text_config'],indent=2)+'\n',encoding='utf-8',newline='\n')
    receipt={'format':'viola-native-supervised-inputs-v1','package':'viola_native_v1','tasks':TASKS,
        'source_supervised_only':True,'libero_data_used':False,'zero_shot_target':'LIBERO-90 living-room pick-and-place (local, later)',
        'formal_matrix_admitted':False,'sources':sources,
        'train_demos':list(TRAIN_DEMOS),'development_demos':list(DEVELOPMENT_DEMOS),'frame_stride':FRAME_STRIDE,
        'image_orientation':'VIOLA stored upright; flipped once here so prepare_pixels flip yields upright, same as LIBERO raw OpenGL',
        'observation_action_alignment':'Same lag pattern as LIBERO demos (eef-step vs action correlation); same causal_chunks: target starts action[i+1]',
        'train_frames':int((arrays['split']==0).sum()),'development_frames':int((arrays['split']==1).sum()),
        'frames_per_task':{t:int((arrays['text_index']==i).sum()) for i,t in enumerate(TASKS)},
        'training_updates':UPDATES,
        'inputs_sha256':sha(BUNDLE/'inputs.npz'),'inputs_bytes':(BUNDLE/'inputs.npz').stat().st_size,
        'plan_sha256':sha(BUNDLE/'plan.npz'),'normalizer_sha256':sha(BUNDLE/'normalizer.json'),
        'text_parameter_names':keys,'text_parameters_sha256':text_hash.hexdigest(),'row_bindings':bindings,
        'model_loaded':False,'new_encoder_forwards':0,'simulation_steps':0,'elapsed_seconds':time.monotonic()-started}
    for path in (BUNDLE/'inputs_receipt.json',out/'receipt.json'):
        path.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('row_bindings','text_parameter_names')},indent=2))


if __name__=='__main__':main()
