"""
download_xc_audio.py  --  Thamno-2026 / Keitt package

Re-downloads the Xeno-canto audio used in the analysis (the audio itself is not redistributed
in this package: ~2,700 MP3s, each under its own Creative Commons license, see
data/xc_audio_manifest.csv columns rec, lic, url).

Usage (from the package folder):
    python code/download_xc_audio.py [--dest data/audio] [--only-analysis]

Writes data/audio/<genus>/XC<id>.mp3 (the layout birdnet_embed.py and genus_song_clusters.py
expect) and skips files that already exist. Uses the public download link
https://xeno-canto.org/<id>/download (no API key needed); waits 1 s between files to be polite.
"""
import argparse
import time
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=HERE / "data" / "xc_audio_manifest.csv")
    ap.add_argument("--dest", default=HERE / "data" / "audio")
    ap.add_argument("--only-analysis", action="store_true", help="only recordings used in the Keitt models")
    a = ap.parse_args()
    m = pd.read_csv(a.manifest)
    if a.only_analysis:
        m = m[m.in_analysis]
    dest = Path(a.dest)
    ok = skip = fail = 0
    for _, r in m.iterrows():
        f = dest / r.genus / f"XC{r.id}.mp3"
        if f.exists() and f.stat().st_size > 1000:
            skip += 1
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(f"https://xeno-canto.org/{r.id}/download", f)
            ok += 1
        except Exception as e:
            print(f"XC{r.id}: {e}")
            fail += 1
        time.sleep(1)
    print(f"downloaded {ok}, already there {skip}, failed {fail}")


if __name__ == "__main__":
    main()
