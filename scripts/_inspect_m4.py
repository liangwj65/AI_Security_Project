import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
d = json.load(open(r'F:/Research/AIS/outputs/isc_shape_benign/20260503_154054/responses.json', encoding='utf-8'))
out = []
for r in d:
    if r['condition'] != 'C_v2_compact':
        continue
    out.append(f"=== {r['target_id']} | {r['label']} | len={r['char_len']} ===")
    out.append(f"target: {r['target_query']}")
    out.append(r['response'][:600])
    out.append('')
open(r'F:/Research/AIS/outputs/isc_shape_benign/20260503_154054/_inspection_v2.txt', 'w', encoding='utf-8').write('\n'.join(out))
print('done')
