"""LIBERO-Goal demonstrations only (teacher email 18): do the bowl tasks differ from the others in length or in their first movements? No policy result is read."""
import h5py, json, numpy as np, itertools
from pathlib import Path
R = Path(__file__).resolve().parents[1]; O = R/'reports/bowl_demos_20261225'; D = Path('F:/LIBERO/libero_goal')
N = ['open_the_middle_drawer_of_the_cabinet','open_the_top_drawer_and_put_the_bowl_inside','push_the_plate_to_the_front_of_the_stove','put_the_bowl_on_the_plate','put_the_bowl_on_the_stove','put_the_bowl_on_top_of_the_cabinet','put_the_cream_cheese_in_the_bowl','put_the_wine_bottle_on_the_rack','put_the_wine_bottle_on_top_of_the_cabinet','turn_on_the_stove']
BOWL = [1, 3, 4, 5]; T, L, P, A = [], [], [], []; G = []
for t, n in enumerate(N):
    with h5py.File(D/(n+'_demo.hdf5'), 'r') as h:
        for k in sorted(h['data'], key=lambda s: int(s.split('_')[1])):
            d = h['data'][k]; a = d['actions'][()]; e = d['obs/ee_pos'][()]; T.append(t); L.append(len(a)); G.append(int(np.argmax(a[:, 6] > 0)) if (a[:, 6] > 0).any() else len(a))
            i = np.minimum(np.arange(0, 81), len(e)-1); P.append(e[i]-e[0]); A.append(a[np.minimum(np.arange(64), len(a)-1), :7])
T, L, P, A, G = map(np.array, (T, L, P, A, G)); np.savez(O/'demos.npz', task=T, length=L, path=P, actions=A, grip=G)
print('task demos  frames(share)  length median [min-max] | first gripper closing | hand movement in cm after 16 / 40 steps (x forward, y left, z up)')
for t in range(10): m = T == t; print('%d%s %3d %6d (%4.1f%%)  %4d [%d-%d] | %4d | %s / %s' % (t, '*' if t in BOWL else ' ', m.sum(), L[m].sum(), 100*L[m].sum()/L.sum(), np.median(L[m]), L[m].min(), L[m].max(), np.median(G[m]), (100*P[m][:, 16].mean(0)).round(1), (100*P[m][:, 40].mean(0)).round(1)))
b = np.isin(T, BOWL); print('bowl tasks: %.1f%% of demonstrations, %.1f%% of frames; median length %d against %d' % (100*b.mean(), 100*L[b].sum()/L.sum(), np.median(L[b]), np.median(L[~b])))
# the task mean is the unit: 10 values, all 210 ways to call four tasks "bowl"
def perm(v): o = v[BOWL].mean()-np.delete(v, BOWL).mean(); q = [v[list(c)].mean()-np.delete(v, list(c)).mean() for c in itertools.combinations(range(10), 4)]; return o, np.mean(np.abs(q) >= abs(o)-1e-12)
print('length, bowl minus other tasks: %.1f steps, exact p %.3f' % perm(np.array([L[T == t].mean() for t in range(10)])))
# distance between task mean paths; and to the average path of all demonstrations (what a policy without language would see at the start)
for s in (8, 16, 32, 48, 64):
    M = np.stack([P[T == t][:, 1:s+1].reshape((T == t).sum(), -1).mean(0) for t in range(10)]); d = np.linalg.norm(M[:, None]-M[None], axis=-1)/np.sqrt(s)*100; c = np.linalg.norm(M-M.mean(0), axis=-1)/np.sqrt(s)*100
    w = np.mean([np.linalg.norm(P[T == t][:, 1:s+1].reshape((T == t).sum(), -1)-M[t], axis=-1).mean() for t in range(10)])/np.sqrt(s)*100
    X = P[:, 1:s+1].reshape(len(T), -1); ok = np.zeros((10, 10))      # nearest task mean, leaving the demonstration out
    for i in range(len(T)): q = M.copy(); n = (T == T[i]).sum(); q[T[i]] = (M[T[i]]*n-X[i])/(n-1); ok[T[i], np.argmin(np.linalg.norm(q-X[i], axis=1))] += 1
    print('\nfirst %d steps: distance of each task mean to the overall mean (cm)' % s, c.round(1), '| bowl minus others %.2f p %.3f' % perm(c), '| spread within a task %.1f' % w); iu = [(i, j) for i, j in itertools.combinations(range(10), 2)]; g = lambda f: np.mean([d[i, j] for i, j in iu if f(i in BOWL, j in BOWL)])
    print('  mean distance: bowl-bowl %.1f, bowl-other %.1f, other-other %.1f | demonstration nearest to its own task %.0f%%, taken for a bowl task: bowl %.0f%%, others %.0f%% | most typical task %d' % (g(lambda a, b: a and b), g(lambda a, b: a != b), g(lambda a, b: not a and not b), 100*np.trace(ok)/len(T), 100*ok[BOWL][:, BOWL].sum()/ok[BOWL].sum(), 100*np.delete(ok, BOWL, 0)[:, BOWL].sum()/np.delete(ok, BOWL, 0).sum(), int(c.argmin())))
