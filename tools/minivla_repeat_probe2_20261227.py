import json,os,sys; from pathlib import Path
R=Path(__file__).resolve().parents[1]; lib=R/'training_cache/libero_author_8f1084e'; base=lib/'libero/libero'; os.environ.update(LIBERO_CONFIG_PATH=str(R/'reports/minivla_test_check_20261227/_libero_config'),MUJOCO_GL='glfw'); sys.path.insert(0,str(lib))
import numpy as np; from libero.libero.envs import OffScreenRenderEnv
suite,name=sys.argv[1:3]; f=base/'bddl_files'/suite/(name+'.bddl'); f=f if f.exists() else sorted((base/'bddl_files'/suite).glob(name+'*.bddl'))[0]
env=OffScreenRenderEnv(bddl_file_name=str(f),camera_heights=64,camera_widths=64,ignore_done=True,horizon=500); inner=env.env; P=[]
for i in range(6):
    if i!=3: env.seed(0)      # run 3: without the seed, for comparison
    env.reset(); m=inner.sim.model; P.append(np.array(m.body_pos).copy()); st=np.random.get_state()[2]
    names=[m.body_id2name(j) for j in range(m.nbody)]; d=np.where((P[i]!=P[0]).any(1))[0]; print(suite,i,'random position',st,'| moved:',{names[j]:np.round((P[i]-P[0])[j]*1000,2).tolist() for j in d if not names[j].startswith(('robot','gripper'))} if len(d)<9 else len(d),'(mm)')
