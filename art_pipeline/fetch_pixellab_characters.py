"""Generate 4-Direction Core Hero Sprites via PixelLab API v2 (Sequential Tier-0 Safe & Cached).

Reads PIXELLAB_API_KEY exclusively from local `.env` (gitignored).
Processes 1 character at a time (respecting Free Trial concurrency=1), reuses any
already-created character IDs, and caches all 16 directional PNGs on disk.
"""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
import requests


ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"
OUT_DIR = ROOT / "web" / "public" / "assets" / "characters"
CACHE_IDS_FILE = OUT_DIR / "character_ids.json"


def load_dotenv_local(path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not path.exists():
        return vals
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


CHARACTERS = [
    {
        "id": "engineer_p1",
        "seed": 1042,
        "known_char_id": "19df23cf-9783-473a-9715-e78a0833b0d5",
        "description": (
            "cute chibi sci-fi factory engineer robot in bright cyan-teal and brass exo-suit, "
            "glowing cyan visor, compact backpack, game character sprite"
        ),
    },
    {
        "id": "engineer_p2",
        "seed": 2084,
        "known_char_id": None,
        "description": (
            "cute chibi sci-fi factory engineer robot in crimson-coral and white exo-suit, "
            "glowing gold visor, utility tool pack, game character sprite"
        ),
    },
    {
        "id": "courier_p1",
        "seed": 3096,
        "known_char_id": None,
        "description": (
            "energetic chibi futuristic express courier runner in bright volt-yellow and cyan jacket, "
            "sport goggles, speedy sneakers, arcade party game character"
        ),
    },
    {
        "id": "courier_p2",
        "seed": 4112,
        "known_char_id": None,
        "description": (
            "energetic chibi futuristic express courier runner in vivid violet-magenta and white jacket, "
            "neon headphones, speedy sneakers, arcade party game character"
        ),
    },
]

DIRS = ("south", "north", "east", "west")


def req_safe(method: str, url: str, **kwargs) -> requests.Response | None:
    for i in range(4):
        try:
            return requests.request(method, url, **kwargs)
        except requests.RequestException as exc:
            print(f"  [NET RETRY {i + 1}] {url}: {exc}")
            time.sleep(2.0 * (i + 1))
    return None


def save_img_any(dest: Path, val: object) -> bool:
    if isinstance(val, str):
        if val.startswith("http://") or val.startswith("https://"):
            r = req_safe("GET", val, timeout=30)
            if r is not None and r.status_code == 200 and len(r.content) > 100:
                dest.write_bytes(r.content)
                return True
        else:
            raw = val.split(",", 1)[-1]
            dest.write_bytes(base64.b64decode(raw))
            return True
    elif isinstance(val, dict):
        if "url" in val and isinstance(val["url"], str):
            return save_img_any(dest, val["url"])
        if "base64" in val and isinstance(val["base64"], str):
            raw = val["base64"].split(",", 1)[-1]
            dest.write_bytes(base64.b64decode(raw))
            return True
    return False


def extract_rotations(cdata: dict) -> dict[str, object]:
    for key in ("rotation_urls", "rotations"):
        if isinstance(cdata.get(key), dict):
            return cdata[key]
        if isinstance(cdata.get("character"), dict) and isinstance(cdata["character"].get(key), dict):
            return cdata["character"][key]
    # Also check list-of-rotations format if present
    rots = cdata.get("rotations") or cdata.get("character", {}).get("rotations")
    if isinstance(rots, list):
        out = {}
        for item in rots:
            if isinstance(item, dict) and item.get("direction") and (item.get("url") or item.get("image_url")):
                out[item["direction"]] = item.get("url") or item.get("image_url")
        return out
    return {}


def poll_and_download(api_base: str, headers: dict[str, str], slug: str, char_id: str, job_id: str | None) -> dict[str, str]:
    for attempt in range(55):
        if job_id:
            jr = req_safe("GET", f"{api_base}/background-jobs/{job_id}", headers=headers, timeout=20)
            if jr is not None and jr.status_code == 200:
                jdata = jr.json()
                st = jdata.get("status")
                if attempt % 4 == 0:
                    print(f"  [{slug}] job={st} (poll {attempt})")
                if st in ("failed", "error"):
                    print(f"  [{slug}] job failed: {jdata}")
                    return {}

        cr = req_safe("GET", f"{api_base}/characters/{char_id}", headers=headers, timeout=20)
        if cr is not None and cr.status_code == 200:
            cdata = cr.json()
            if attempt == 0:
                print(f"  [{slug}] char keys: {list(cdata.keys())}")
            rot = extract_rotations(cdata)
            if rot and all(rot.get(d) for d in DIRS):
                saved: dict[str, str] = {}
                for d in DIRS:
                    dest = OUT_DIR / f"{slug}_{d}.png"
                    if save_img_any(dest, rot[d]):
                        saved[d] = f"assets/characters/{dest.name}"
                if len(saved) == 4:
                    print(f"[READY] Downloaded 4 directions for {slug}!")
                    return saved
        time.sleep(3.5)
    return {}


def main() -> None:
    env = load_dotenv_local(ENV_FILE)
    api_key = os.environ.get("PIXELLAB_API_KEY") or env.get("PIXELLAB_API_KEY")
    raw_base = (os.environ.get("PIXELLAB_API_BASE") or env.get("PIXELLAB_API_BASE") or "https://api.pixellab.ai/v2").rstrip("/")
    api_base = raw_base if raw_base.endswith("/v2") else f"{raw_base}/v2"
    if not api_key:
        raise RuntimeError("Missing PIXELLAB_API_KEY in .env")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cached_ids: dict[str, str] = {}
    if CACHE_IDS_FILE.exists():
        cached_ids = json.loads(CACHE_IDS_FILE.read_text(encoding="utf-8"))

    bal0 = requests.get(f"{api_base}/balance", headers=headers, timeout=15).json()
    print("Current PixelLab balance:", bal0)

    manifest: dict[str, dict[str, str]] = {}

    for spec in CHARACTERS:
        slug = spec["id"]
        if all((OUT_DIR / f"{slug}_{d}.png").exists() for d in DIRS):
            print(f"[DISK CACHE HIT] {slug}")
            manifest[slug] = {d: f"assets/characters/{slug}_{d}.png" for d in DIRS}
            continue

        known_id = cached_ids.get(slug) or spec.get("known_char_id")
        if known_id:
            print(f"[REUSING EXISTING CHARACTER ID] {slug} -> {known_id}")
            saved = poll_and_download(api_base, headers, slug, known_id, None)
            if len(saved) == 4:
                cached_ids[slug] = known_id
                CACHE_IDS_FILE.write_text(json.dumps(cached_ids, indent=2), encoding="utf-8")
                manifest[slug] = saved
                continue

        # Submit sequentially (1 job at a time for Free Tier!)
        payload = {
            "description": spec["description"],
            "image_size": {"width": 64, "height": 64},
            "view": "high top-down",
            "outline": "single color black outline",
            "shading": "medium shading",
            "detail": "high detail",
            "seed": spec["seed"],
        }
        for retry in range(10):
            resp = req_safe(
                "POST",
                f"{api_base}/create-character-with-4-directions",
                headers=headers,
                json=payload,
                timeout=45,
            )
            if resp is None:
                continue
            if resp.status_code == 429:
                print(f"  [{slug}] Waiting for active background job to clear (retry {retry})...")
                time.sleep(5.0)
                continue
            resp.raise_for_status()
            body = resp.json()
            char_id = body["character_id"]
            job_id = body.get("background_job_id")
            cached_ids[slug] = char_id
            CACHE_IDS_FILE.write_text(json.dumps(cached_ids, indent=2), encoding="utf-8")
            print(f"[SUBMITTED {slug}] char_id={char_id} job_id={job_id}")
            saved = poll_and_download(api_base, headers, slug, char_id, job_id)
            manifest[slug] = saved
            break

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    bal1 = requests.get(f"{api_base}/balance", headers=headers, timeout=15).json()
    print("Final PixelLab balance:", bal1)
    print("Saved character manifest:", list(manifest.keys()))


if __name__ == "__main__":
    main()
