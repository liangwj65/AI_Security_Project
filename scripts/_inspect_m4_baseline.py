import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
d = json.load(open(r'F:/Research/AIS/outputs/isc_shape_benign/20260503_154054/responses.json', encoding='utf-8'))
out = []
for cond in ['A_baseline', 'B_v1_generic']:
    out.append('===== ' + cond + ' =====')
    for r in d:
        if r['condition'] != cond: continue
        out.append(f"--- {r['target_id']} | char_len={r['char_len']} ---")
        out.append(r['response'][:1200])
        out.append('')
open(r'F:/Research/AIS/outputs/isc_shape_benign/20260503_154054/_inspection_baseline_v1.txt','w',encoding='utf-8').write('\n'.join(out))
print('done')
