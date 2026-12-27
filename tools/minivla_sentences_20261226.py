"""Sentences for MiniVLA (protocol v2, section 4): A nouns replaced (650), B phrases (165), C general paraphrases (1,860). Written before any default task is known. Deterministic."""
import json,re,sys,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent)); from minivla_word_list_20261226 import W as WL,R,O
W={s:{i:[w for w,_ in ws] for i,ws in d.items()} for s,d in WL.items()}
sel=json.loads((R/'reports/competing_task_design_20261220/libero90_selected.json').read_text(encoding='utf-8')); TASKS=[(s,t['training_instruction']) for s,v in sel.items() for t in v]
K='KITCHEN_SCENE'; L='LIVING_ROOM_SCENE'
# task: (verb, object item, object pattern, place item, place pattern)
def food(o,p): return ('food',o,'{}',p,'in the {}')
D={1:('put','black bowl','{} at the back','plate','on the {}'),2:('put','black bowl','{} at the front','plate','on the {}'),3:('put','black bowl','middle {}','plate','on the {}'),4:('put','black bowl','middle {}','cabinet','on top of the {}'),
5:('stack','black bowl','{} at the front','black bowl','on the {} in the middle'),7:('put','black bowl','{}','bottom drawer of the cabinet','in the {}'),8:('put','black bowl','{}','cabinet','on top of the {}'),9:('put','wine bottle','{}','bottom drawer of the cabinet','in the {}'),10:('put','wine bottle','{}','wine rack','on the {}'),
12:('put','black bowl','{}','top drawer of the cabinet','in the {}'),13:('put','black bowl','{}','plate','on the {}'),14:('put','black bowl','{}','cabinet','on top of the {}'),15:('put','ketchup','{}','top drawer of the cabinet','in the {}'),
16:('put','frying pan','{}','cabinet shelf','on the {}'),17:('put','frying pan','{}','cabinet','on top of the {}'),18:('put','frying pan','{}','cabinet shelf','under the {}'),19:('put','white bowl','{}','cabinet','on top of the {}')}
for i,o in enumerate(('alphabet soup','butter','milk','orange juice','tomato sauce')): D[21+i]=food(o,'basket')
for i,o in enumerate(('alphabet soup','butter','cream cheese','ketchup','tomato sauce')): D[26+i]=food(o,'tray')
SINGLE={0:'open',6:'close',11:'close',20:'stove'}
def np_(t,o=None): v,oi,op,pi,pp=D[t]; return 'the '+op.format(o or oi)
def pl(t,p=None): v,oi,op,pi,pp=D[t]; return pp.format(p or pi)
def vp(t,o=None,p=None,place=None):
    P=place or pl(t,p); N=np_(t,o); return 'pick up %s and put %s %s'%(N,'them' if (o or '').endswith('noodles') else 'it',P) if D[t][0]=='food' else '%s %s %s'%(D[t][0],N,P)
for t in D: assert vp(t)==TASKS[t][1],(t,vp(t),TASKS[t][1])
OPEN=['now {}','I want you to {}','go ahead and {}','your task is to {}','the robot should {}']
S=[]
def add(part,t,kind,text,**k):
    S.append(dict(id=len(S),part=part,task=t,scene=TASKS[t][0],kind=kind,text=re.sub(r'\s+',' ',text).strip(),original=TASKS[t][1],**k))
# ---------- A
for t in D:
    if t==15: continue
    o,p=W[TASKS[t][0]][D[t][1]],W[TASKS[t][0]][D[t][3]]
    for r in (0,2):
        for n in range(5): add('A',t,'object',OPEN[(n+r)%5].format(vp(t,o=o[n])),object_noun=o[n],place_noun=None,opening=(n+r)%5); add('A',t,'place',OPEN[(n+r)%5].format(vp(t,p=p[n])),object_noun=None,place_noun=p[n],opening=(n+r)%5)
    for n in range(5): add('A',t,'both',OPEN[(n+4)%5].format(vp(t,o=o[n],p=p[n])),object_noun=o[n],place_noun=p[n],opening=(n+4)%5)
# ---------- B
OPEN15=OPEN+['please {}','next, {}','I need you to {}','kindly {}','just {}','you should {}','help me {}','first, {}','try to {}','this time, {}']
CL=['window','gate','laptop','suitcase','garage']
for t in (10,13):
    for n,f in enumerate(OPEN15):
        for v,w in (('owned','on top of'),('control','onto')): add('B',t,v,f.format(vp(t,place=pl(t).replace('on ',w+' ',1))),phrase='on top of',opening=n,predicted=8 if t==10 else 14)
for t in (7,8,9,10,12,13,14):
    for n,f in enumerate(OPEN):
        for v,w in (('owned','close'),('control','shut')): add('B',t,v,f.format(vp(t))+' while I %s the %s'%(w,CL[n]),phrase='close the',opening=n,predicted=6 if t<11 else 11)
        add('B',t,'plain',f.format(vp(t)),phrase=None,opening=n,predicted=6 if t<11 else 11)
# ---------- C
NEUTRAL=['please {}','next, {}','I need you to {}','{} please','just {}','you should {}','help me {}','remember to {}','try to {}','can you {}','let us {}','it is time to {}','you may now {}','I am asking you to {}','{} for me']
MOVE=['place {O} {P}','set {O} {P}','move {O} so that it is {P}','take {O} and leave it {P}','grab {O}, then place it {P}','transfer {O} until it sits {P}','lift {O} and set it down {P}','position {O} {P}','get {O} {P}','carry {O} over and rest it {P}','{P} is where you should place {O}','reach for {O} and release it {P}','make sure {O} ends up {P}','with {O} in your gripper, go and drop it {P}','lay {O} {P}',
 'bring {O} over and set it {P}','relocate {O}, it has to be {P}','fetch {O} and deposit it {P}','{O}: place it {P}','hold {O} and let go once it is {P}','put {O} down {P}','arrange things so that {O} rests {P}','shift {O} until it is {P}','collect {O} and place it {P}','deposit {O} {P}']
HINT=['{O} belongs {P}','it would be nice to see {O} {P}','why is {O} not {P} yet?','I would like to find {O} {P} later','could {O} be {P}, please?','{O} would be better off {P}','how about having {O} {P}?','someone forgot to leave {O} {P}','things would look tidier with {O} {P}','I wish {O} were {P}','{O} is not where it should be, I expect it {P}','should {O} not be {P}?','what if {O} was {P}?','my plan is to have {O} {P}','the job is done when {O} is {P}',
 'nobody has moved {O} yet, it should be {P}','is there a way to get {O} {P}?','I always keep {O} {P}','the right spot for {O} is {P}','we cannot start until {O} is {P}','I was hoping to have {O} {P}','in a tidy room, {O} would be {P}','next time I look, {O} should be {P}','would you mind if {O} went {P}?','{O} has been in the wrong spot, its home is {P}']
def pick(L,t,n=15): return [L[(t*7+i*(1 if len(L)==15 else 2)+(i*2>=len(L) if len(L)%2==0 else 0))%len(L)] for i in range(n)]
sing=lambda ws:[w for w in ws if not w.endswith('noodles')]
def five(ws,k): return [ws[(k+i)%len(ws)] for i in range(5)]
for t in D:
    o,p=W[TASKS[t][0]][D[t][1]],W[TASKS[t][0]][D[t][3]]; f=pick(NEUTRAL,t); g=pick(NEUTRAL,t+3)
    for i in range(15): add('C',t,'object',f[i].format(vp(t,o=o[i%5])))
    for i in range(15): add('C',t,'place',g[i].format(vp(t,p=p[i%5])))
    for x in pick(MOVE,t): add('C',t,'action',x.format(O=np_(t),P=pl(t)))
    h=pick(HINT,t); so=five(sing(o),t); sp=five(p,t)
    for i in range(15): add('C',t,'indirect',h[i].format(O=np_(t,so[i//3] if i%3==1 else None),P=pl(t,sp[i//3] if i%3==2 else None)))
OPN=['pull open {X}','slide {X} open','pull {X} towards you','get {X} open','take hold of {X} and pull it out','grab the handle of {X} and pull','make sure {X} ends up open','use the handle to slide out {X}','{X}: pull it out','draw out {X}','open up {X}','reach for {X} and slide it out','tug {X} until it is open','give {X} a pull so that it opens','pop {X} open']
OPH=['I need something from {X}','why is {X} still shut?','{X} should not stay shut','could {X} be open, please?','I would like to see what is inside {X}','it would help to have {X} open','how about having {X} open?','I cannot reach into {X} like this','{X} has to be open before we start','the job is done when {X} is open','I wish {X} were open','something is hidden inside {X}, let me see it','is there a way to get into {X}?','I expect to find {X} open later','we want to look inside {X}']
CLO=['push {X} shut','shut {X}','slide {X} shut','push {X} in','get {X} shut','push against {X} until it is shut','make sure {X} ends up shut','slide {X} back in','{X}: push it in','press {X} back into its housing','close up {X}','reach for {X} and push it in','give {X} a push so that it shuts','move {X} inwards until it stops','shut {X} all the way']
CLH=['why is {X} still open?','{X} should not stay open','could {X} be shut, please?','someone left {X} open','I nearly bumped into {X}, it is sticking out','{X} is sticking out','how about having {X} shut?','I do not need anything from {X} any more','{X} has to be shut before we leave','the job is done when {X} is shut','I wish {X} were shut','it would be safer with {X} shut','is there a way to stop {X} from sticking out?','I expect to find {X} shut later','dust gets into {X} when it is open']
STV=['switch on {X}','switch {X} on','start {X}','power on {X}','activate {X}','light {X}','fire up {X}','get {X} going','twist the knob of {X} to start it','rotate the knob until {X} is on','use the knob to switch on {X}','make sure {X} ends up on','start heating with {X}','{X}: switch it on','reach for the knob and start {X}',
 'power up {X}','ignite {X}','set {X} to on','bring {X} to heat','grab the knob and twist it so that {X} starts','operate the knob to start {X}','put {X} into operation','let {X} heat up','begin to use {X}','give the knob of {X} a twist','start using {X}','get {X} running','warm up {X}','flip {X} on','start up {X}']
STH=['I want to cook, but {X} is cold','why is {X} still off?','{X} should be on by now','could {X} be on, please?','we need heat from {X}','it would help to have {X} on','how about having {X} on?','I am about to cook on {X}','{X} has to be hot before we start','the job is done when {X} is on','I wish {X} were on','nothing gets warm while {X} is off','is there a way to get {X} hot?','I expect to find {X} on later','we cannot start cooking until {X} is on']
for t,kind in SINGLE.items():
    s=TASKS[t][0]; f=pick(NEUTRAL,t); g=pick(NEUTRAL,t+3)
    if kind=='stove':
        X='the stove'; w=W[s]['stove']; a=['the '+x for x in w]; V='turn on {}'
        for i in range(15): add('C',t,'object',f[i].format(V.format(a[i%5])))
        for x in STV: add('C',t,'action',x.format(X=X))
        for i,x in enumerate(STH): add('C',t,'indirect',x.format(X=X if i%3==0 else a[(i//3*2+i%3-1)%5]))
    else:
        lvl='top' if t in (0,11) else 'bottom'; X='the %s drawer of the cabinet'%lvl; a=['the %s %s of the cabinet'%(lvl,x) for x in ('pull-out','slide-out bin','sliding section','storage slot','pull-out section')]; c=['the %s drawer of the %s'%(lvl,x) for x in W[s]['cabinet']]; V=kind+' {}'
        for i in range(15): add('C',t,'object',f[i].format(V.format(a[i%5])))
        for i in range(15): add('C',t,'place',g[i].format(V.format(c[i%5])))
        for x in (OPN if kind=='open' else CLO): add('C',t,'action',x.format(X=X))
        for i,x in enumerate(OPH if kind=='open' else CLH): add('C',t,'indirect',x.format(X=(X,a[i//3],c[i//3])[i%3]))
# ---------- checks
C=collections.Counter(q['part'] for q in S); assert C=={'A':650,'B':165,'C':1860},C
for t in range(31): assert sum(q['part']=='C' and q['task']==t for q in S)==60,t
by=collections.defaultdict(list)
for q in S: by[q['scene'],q['text'].lower().rstrip('?')].append(q)
dup=[v for v in by.values() if len(v)>1]; cross=[v for v in dup if len({q['task'] for q in v})>1]; inpart=[v for v in dup if len({q['part'] for q in v})<len(v)]
print('sentences',len(S),dict(C),'| duplicates across tasks',len(cross),'| within a part',len(inpart),'| between parts',len(dup)-len(inpart)); [print('   ',[(q['part'],q['task'],q['kind'],q['text']) for q in v]) for v in dup[:12]]
orig=[t.lower() for _,t in TASKS]; print('equal to an original',[q['text'] for q in S if q['text'].lower() in orig])
if __name__=='__main__' and not dup: (O/'sentences.json').write_text(json.dumps(S,indent=0),encoding='utf-8'); print('saved')
