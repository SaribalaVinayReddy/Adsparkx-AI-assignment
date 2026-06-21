import json, os
p='chroma_db'
print('dir exists', os.path.exists(p))
print('files:', os.listdir(p))
with open(os.path.join(p,'docs.json'),'r',encoding='utf-8') as f:
    docs=json.load(f)
print('docs count', len(docs))
print('first doc preview:', docs[0][:200])
with open(os.path.join(p,'meta.json'),'r',encoding='utf-8') as f:
    meta=json.load(f)
print('meta count', len(meta), 'first meta', meta[0])
