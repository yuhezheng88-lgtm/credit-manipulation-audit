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


EXTERNAL_FILES = {
    'bureau.csv': {
        'expected_sha256': '9d799143423f280720cf51c1bfbbab2a0422da8ff2763335bb30bf43155494f7',
        'expected_bytes': 170016717,
        'urls': [
            'https://huggingface.co/datasets/Rohanerk/home-credit-default-risk/resolve/main/bureau.csv',
            'https://huggingface.co/datasets/minhSpaceX/home_credit/resolve/main/bureau.csv',
        ],
    },
    'previous_application.csv': {
        'expected_sha256': '5046cd657ee04df2eaa6dc8308ae86be6b3b1763674a3f63574886a2f2896505',
        'expected_bytes': 404973293,
        'urls': [
            'https://huggingface.co/datasets/Rohanerk/home-credit-default-risk/resolve/main/previous_application.csv',
            'https://huggingface.co/datasets/minhSpaceX/home_credit/resolve/main/previous_application.csv',
        ],
    },
}


def _open_url(url):
    """优先直连，失败后回退到环境代理或本机 127.0.0.1:7897 代理。"""
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=20)
    except Exception as e:
        proxy = os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') or 'http://127.0.0.1:7897'
        print(f"  直连失败({type(e).__name__})，尝试代理 {proxy} ...", flush=True)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({'http': proxy, 'https': proxy}))
        return opener.open(req, timeout=180)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    files = dict(FILES)
    if '--external' in sys.argv:
        files.update(EXTERNAL_FILES)
    for name, meta in files.items():
        dst = os.path.join(DATA_DIR, name)
        if os.path.exists(dst) and sha256_file(dst) == meta['expected_sha256']:
            print(f"[OK] 已存在且哈希一致: {name}")
            continue
        for url in meta['urls']:
            print(f"下载 {url} ...", flush=True)
            tmp = dst + '.part'
            try:
                with _open_url(url) as r, open(tmp, 'wb') as w:
                    while True:
                        chunk = r.read(1024 * 1024)
                        if not chunk:
                            break
                        w.write(chunk)
            except Exception as e:
                if os.path.exists(tmp):
                    os.remove(tmp)
                print(f"[WARN] 下载异常，尝试下一镜像: {type(e).__name__}: {e}", flush=True)
                continue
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
