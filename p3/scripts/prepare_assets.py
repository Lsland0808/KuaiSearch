import concurrent.futures as cf, hashlib, json, subprocess, time
from pathlib import Path


def metadata(url):
    return json.loads(
        subprocess.check_output(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "90", url]
        )
    )


def fetch(path, url, size, digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    for attempt in range(4):
        target = path if path.exists() else part
        if not target.exists() or target.stat().st_size < size:
            print("download", path, size, flush=True)
            if subprocess.call(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "25",
                    "--speed-time",
                    "120",
                    "--speed-limit",
                    "1024",
                    "--max-time",
                    "7200",
                    "-C",
                    "-",
                    "-o",
                    str(part),
                    url,
                ]
            ):
                time.sleep(5)
                continue
            target = part
        h = hashlib.sha256()
        with target.open("rb") as f:
            for block in iter(lambda: f.read(8 << 20), b""):
                h.update(block)
        if target.stat().st_size == size and h.hexdigest() == digest.lower():
            if target != path:
                target.rename(path)
            print("verified", path, digest, flush=True)
            return
        if target == path:
            break
        part.rename(str(part) + ".invalid." + str(time.time_ns()))
    raise RuntimeError(str(path))


def data(name):
    rev = "16f555af360f6a86209f60eb1f12462f9e25be2c"
    base = "https://hf-mirror.com"
    info = metadata(
        f"{base}/api/datasets/benchen4395/KuaiSearch/tree/{rev}/{name}_lite"
    )[0]
    assert info["path"] == name + "_lite/train.jsonl"
    fetch(
        Path("data/raw") / info["path"],
        f"{base}/datasets/benchen4395/KuaiSearch/resolve/{rev}/" + info["path"],
        info["size"],
        info["lfs"]["oid"],
    )


def model(repo):
    url = "https://www.modelscope.cn/api/v1/models/" + repo + "/repo"
    files = metadata(url + "/files?Recursive=true")["Data"]["Files"]
    for item in files:
        name = item["Path"]
        if "/" in name or not name.endswith(
            (".json", ".bin", ".model", ".txt", ".safetensors")
        ):
            continue
        fetch(
            Path("models") / repo.split("/")[-1] / name,
            url + "?Revision=master&FilePath=" + name,
            item["Size"],
            item["Sha256"],
        )


if __name__ == "__main__":
    with cf.ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(data, n) for n in ("users", "items", "rank", "recall")]
        jobs.extend(
            pool.submit(model, n)
            for n in (
                "BAAI/bge-base-zh-v1.5",
                "google/mt5-base",
                "Qwen/Qwen2.5-7B-Instruct",
            )
        )
        for job in jobs:
            job.result()
