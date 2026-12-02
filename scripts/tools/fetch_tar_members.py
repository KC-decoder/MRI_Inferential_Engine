"""Extract selected members from a remote (uncompressed) tar via HTTP Range requests.

Walks 512-byte tar headers without downloading member payloads that are not needed.
Usage: python fetch_tar_members.py URL OUTDIR PATTERN [PATTERN...] [--stop-after N]
"""
import fnmatch, os, sys, tarfile, requests

def main(url, outdir, patterns, stop_after=None):
    s = requests.Session()
    total = int(s.head(url).headers["Content-Length"])
    off, found, longname = 0, 0, None
    while off < total:
        hdr = s.get(url, headers={"Range": f"bytes={off}-{off+511}"}).content
        if hdr == b"\0" * 512:
            break
        ti = tarfile.TarInfo.frombuf(hdr, "utf-8", "surrogateescape")
        name = longname or ti.name
        longname = None
        data_off, size = off + 512, ti.size
        if ti.type == tarfile.GNUTYPE_LONGNAME:
            longname = s.get(url, headers={"Range": f"bytes={data_off}-{data_off+size-1}"}).content.rstrip(b"\0").decode()
        elif ti.isfile() and any(fnmatch.fnmatch(name, p) for p in patterns):
            dest = os.path.join(outdir, name)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with s.get(url, headers={"Range": f"bytes={data_off}-{data_off+size-1}"}, stream=True) as r, open(dest, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            assert os.path.getsize(dest) == size, dest
            found += 1
            print("extracted", name, size)
            if stop_after and found >= stop_after:
                break
        off = data_off + ((size + 511) // 512) * 512
    print("members extracted:", found)

if __name__ == "__main__":
    args = sys.argv[3:]
    stop = None
    if "--stop-after" in args:
        i = args.index("--stop-after")
        stop = int(args[i + 1])
        args = args[:i] + args[i + 2:]
    main(sys.argv[1], sys.argv[2], args, stop)
