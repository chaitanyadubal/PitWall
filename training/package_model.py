import tarfile

with tarfile.open('model.tar.gz', 'w:gz') as t:
    t.add('pit_model.pkl', arcname='pit_model.pkl')
    t.add('scaler.pkl',    arcname='scaler.pkl')
    t.add('inference.py',  arcname='inference.py')

print('Done. Contents:')
with tarfile.open('model.tar.gz', 'r:gz') as t:
    for m in t.getmembers():
        print(' ', m.name)
