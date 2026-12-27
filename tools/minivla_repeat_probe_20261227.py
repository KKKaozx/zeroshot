"""Why does the same episode differ the second time in one environment? Compares the simulator after reset, without the policy (random fixed actions)."""
import json,os,sys,time; from pathlib import Path
R=Path(__file__).resolve().parents[1]; lib=R/'training_cache/libero_author_8f1084e'; base=lib/'libero/libero'; os.environ.update(LIBERO_CONFIG_PATH=str(R/'reports/minivla_test_check_20261227/_libero_config'),MUJOCO_GL='glfw'); sys.path.insert(0,str(lib))
import numpy as np,torch; from libero.libero.envs import OffScreenRenderEnv
sel=json.loads((R/'reports/competing_task_design_20261220/libero90_selected.json').read_text()); name=[t['file'].replace('_demo.hdf5','') for v in sel.values() for t in v][int(sys.argv[1])]
env=OffScreenRenderEnv(bddl_file_name=str(base/'bddl_files/libero_90'/(name+'.bddl')),camera_heights=224,camera_widths=224,ignore_done=True,horizon=500); I=np.asarray(torch.load(base/'init_files/libero_90'/(name+'.pruned_init'),weights_only=False))
A=np.random.default_rng(0).uniform(-1,1,(120,7)); inner=env.env; print(name,'hard_reset',inner.hard_reset)
def run():
    t=time.time(); env.seed(0); env.reset(); t=time.time()-t; obs=env.set_init_state(I[0]); s=inner.sim; g=lambda o,k: np.array(getattr(o,k)).copy(); d={'model.'+k:g(s.model,k) for k in ('body_pos','body_quat','geom_friction','geom_rgba','site_pos','body_mass','light_pos','cam_pos')}; d.update({'data.'+k:g(s.data,k) for k in ('qpos','qvel','ctrl','qacc_warmstart','qfrc_applied','act')}); d['image0']=obs['agentview_image'].copy()
    d['time']=np.array([s.data.time]); 
    for r in inner.robots:
        c=r.controller; d.update({'controller.'+k:np.array(v,float).copy() for k,v in vars(c).items() if isinstance(v,(np.ndarray,float,int)) and not isinstance(v,bool)}); d['robot.torques']=np.array(r.torques if r.torques is not None else 0.)
        d['gripper']=np.array(getattr(r.gripper,'current_action',0.),float).copy()
    P=[]
    for a in A: obs,_,_,_=env.step(a.tolist()); P.append(np.array(s.data.qpos).copy())
    d['traj']=np.array(P); d['image_end']=obs['agentview_image'].copy(); return d,t
X=[run() for _ in range(3)]; print('reset seconds',[round(t,2) for _,t in X])
for i in (1,2): print('run %d vs 0:'%i,[k for k in X[0][0] if X[0][0][k].shape!=X[i][0][k].shape or not np.array_equal(X[0][0][k],X[i][0][k])]); a,b=X[0][0]['traj'],X[i][0]['traj']; f=np.where((a!=b).any(1))[0]; print('   first different step',f[:1],'largest difference',np.abs(a-b).max())
