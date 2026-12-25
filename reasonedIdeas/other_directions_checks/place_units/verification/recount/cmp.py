import csv,json,re
A=list(csv.DictReader(open('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/reasonedIdeas/other_directions_checks/place_units/attribution.csv')))
S=json.load(open('flips.json'))['flips']; G=json.load(open('flips_sign.json'))['flips']
def key(x): return (x['prog'],x['line'],x['k'],x['run'])
ks={key(x):x for x in S}; kg={key(x):x for x in G}
att={}; other=[]
for x in A:
    m=re.search(r'interval #(\d+)',x['attribution_note'])
    if x['baseline_interval'] and m:
        k=(x['program'],int(x['line']),int(m.group(1))-1,x['run'])
        att.setdefault(k,[]).append(x)
    else: other.append(x)
print('attrib interval keys',len(att),'other rows',len(other))
print('== in attribution but not in my strict flips')
for k in sorted(set(att)-set(ks)):
    x=att[k][0]; print(' ',k,x['baseline_interval'],'->',x['run_interval'],x['run_class'],'claims',[y['claim'] for y in att[k]],'| sign-rule flip' if k in kg else '')
print('== in my strict flips but not in attribution')
for k in sorted(set(ks)-set(att)):
    x=ks[k]; print(' ',k,x['base'],'->',x['rv'],x['rc'])
print('== in my sign flips but not in attribution')
for k in sorted(set(kg)-set(att)-set(ks)):
    x=kg[k]; print(' ',k,x['base'],'->',x['rv'],x['rc'])
json.dump({'|'.join(map(str,k)):[y['claim'] for y in v] for k,v in att.items()},open('att_keys.json','w'))
print('== class mismatches on shared keys')
for k in sorted(set(att)&set(ks)):
    x=att[k][0]; y=ks[k]
    cm={'above 0':'A','below 0':'B','includes 0':'I'}
    if cm.get(x['run_class'])!=y['rc'] or cm.get(x['baseline_class'])!=y['bc']: print(' ',k,x['baseline_class'],x['run_class'],y['bc'],y['rc'])
print('== other rows (no interval index)')
for x in other: print(' ',x['claim'],x['run'],x['program'],x['line'],x['baseline_interval'],x['run_interval'],x['counted'],'|',x['attribution_note'][:140])
