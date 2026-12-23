# -*- coding: utf-8 -*-
"""校验 data/manifest.csv 中每个样例的大小与 SHA-256。"""
import csv
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    mf = os.path.join(ROOT, 'data', 'manifest.csv')
    if not os.path.isfile(mf):
        print('未找到 data/manifest.csv')
        return 1
    ok = bad = miss = 0
    with open(mf, encoding='utf-8-sig') as fh:
        for row in csv.DictReader(fh):
            p = os.path.join(ROOT, row['file'].replace('/', os.sep))
            if not os.path.isfile(p):
                print('缺失:', row['file'])
                miss += 1
                continue
            size = os.path.getsize(p)
            h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
            if size == int(row['bytes']) and h == row['sha256']:
                ok += 1
            else:
                print('不一致:', row['file'])
                bad += 1
    print('通过 %d | 不一致 %d | 缺失 %d' % (ok, bad, miss))
    return 0 if bad == 0 and miss == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
