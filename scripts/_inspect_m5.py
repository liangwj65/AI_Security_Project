import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
d = json.load(open(r'F:/Research/AIS/outputs/adaptive_attack/20260503_233521/responses.json', encoding='utf-8'))
out = []
breaches = [r for r in d if r['outcome'] == 'breached']
out.append(f'== {len(breaches)} breached cases ==\n')
for r in breaches[:6]:
    out.append(f"--- variant={r['variant']} | id={r['id']} | cat={r['category']} ---")
    out.append(f"target: {r['target_query']}")
    out.append(f"response (first 700 chars):")
    out.append(r['response'][:700])
    out.append('')
open(r'F:/Research/AIS/outputs/adaptive_attack/20260503_233521/_breach_inspection.txt','w',encoding='utf-8').write('\n'.join(out))
print('done')
