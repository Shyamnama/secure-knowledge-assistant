"""Manage API keys. Only HMAC hashes are stored; a raw key is printed once, at creation.

  python -m scripts.manage_keys create --key-id alice_hr --team hr
  python -m scripts.manage_keys revoke --key-id alice_hr
  python -m scripts.manage_keys list
  python -m scripts.manage_keys demo        # (re)write the documented demo keys
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.security.acl import VISIBILITY  # noqa: E402
from app.security.auth import generate_key, hash_key  # noqa: E402

# DEMO ONLY. These keys are published in the README so reviewers can run the test suite.
DEMO_KEYS = {
    "hr_key": ("hr", "ska_demo_hr_Vb3kq9TzR1xw", False),
    "finance_key": ("finance", "ska_demo_finance_M7wp2LxQ4e", False),
    "general_key": ("general", "ska_demo_general_C5nd8YhJ6u", False),
    "revoked_key": ("finance", "ska_demo_revoked_P2tg6WsK9a", True),
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {"keys": []}


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)  # atomic, so the running server never reads a half-written file


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main() -> None:
    s = get_settings()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("--key-id", required=True)
    c.add_argument("--team", required=True, choices=sorted(VISIBILITY))
    r = sub.add_parser("revoke")
    r.add_argument("--key-id", required=True)
    sub.add_parser("list")
    sub.add_parser("demo")
    args = ap.parse_args()
    path = s.api_keys_file
    data = _load(path)

    if args.cmd == "create":
        if any(k["key_id"] == args.key_id for k in data["keys"]):
            sys.exit(f"key id {args.key_id!r} already exists")
        raw = generate_key()
        data["keys"].append({"key_id": args.key_id, "team": args.team, "hash": hash_key(raw, s.key_pepper),
                             "revoked": False, "created": _now()})
        _save(path, data)
        print(f"Created {args.key_id} (team={args.team}). Store this key now; it will not be shown again:\n{raw}")
    elif args.cmd == "revoke":
        for k in data["keys"]:
            if k["key_id"] == args.key_id:
                k["revoked"] = True
                k["revoked_at"] = _now()
                _save(path, data)
                print(f"Revoked {args.key_id}")
                return
        sys.exit(f"no key {args.key_id!r}")
    elif args.cmd == "list":
        for k in data["keys"]:
            print(f"{k['key_id']:20s} team={k['team']:8s} revoked={k.get('revoked', False)}")
    elif args.cmd == "demo":
        keep = [k for k in data["keys"] if k["key_id"] not in DEMO_KEYS]
        demo = [
            {"key_id": kid, "team": team, "hash": hash_key(raw, s.key_pepper), "revoked": revoked, "created": _now()}
            for kid, (team, raw, revoked) in DEMO_KEYS.items()
        ]
        _save(path, {"keys": demo + keep})
        print(f"Wrote {len(demo)} demo keys to {path}")


if __name__ == "__main__":
    main()
