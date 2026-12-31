"""
重建 Home Credit 公开原始文件并核验 SHA256（用于不入 git 的大文件）。

来源说明：
- 官方 Kaggle Home Credit Default Risk 需登录认证；此处使用两个独立 HuggingFace 公开镜像。
- 下载后强制校验 SHA256（两镜像实测逐字节一致）；若哈希不匹配立即报错退出，绝不静默使用。
- 这是 Home Credit 公开竞赛数据，非工商银行生产数据。
"""
import os
import sys
import hashlib
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, 'data')

FILES = {
    'application_train.csv': {
        'expected_sha256': '52e96b895b1112e1c853f670e58372719c8441c5ed1c57ac2f7fad559d784f5f',
        'expected_bytes': 166133370,
        'urls': [
            'https://huggingface.co/datasets/Rohanerk/home-credit-default-risk/resolve/main/application_train.csv',
            'https://huggingface.co/datasets/minhSpaceX/home_credit/resolve/main/application_train.csv',
        ],
    },
    'HomeCredit_columns_description.csv': {
        'expected_sha256': 'eef7665398228a80f7367c9258220c5fbe1038f3f54094244f354d54e2d4fb03',
        'expected_bytes': 37383,
        'urls': [
            'https://huggingface.co/datasets/Rohanerk/home-credit-default-risk/resolve/main/HomeCredit_columns_description.csv',
            'https://huggingface.co/datasets/minhSpaceX/home_credit/resolve/main/HomeCredit_columns_description.csv',
        ],
    },
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    for name, meta in FILES.items():
        dst = os.path.join(DATA_DIR, name)
        if os.path.exists(dst) and sha256_file(dst) == meta['expected_sha256']:
            print(f"[OK] 已存在且哈希一致: {name}")
            continue
        for url in meta['urls']:
            print(f"下载 {url} ...", flush=True)
            tmp = dst + '.part'
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, 'wb') as w:
                while True:
                    chunk = r.read(1024 * 1024)
                    if not chunk:
                        break
                    w.write(chunk)
            h = sha256_file(tmp)
            size = os.path.getsize(tmp)
            if h == meta['expected_sha256'] and size == meta['expected_bytes']:
                os.replace(tmp, dst)
                print(f"[OK] 下载并校验通过: {name} ({size} bytes, sha256={h})")
                break
            os.remove(tmp)
            print(f"[WARN] 哈希不符，尝试下一镜像: size={size} sha256={h}", flush=True)
        else:
            sys.exit(f"[ERROR] 所有镜像均未能通过 SHA256 校验: {name}")


if __name__ == '__main__':
    main()
