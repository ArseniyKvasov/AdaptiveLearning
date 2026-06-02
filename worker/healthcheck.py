from __future__ import annotations

import asyncio

from backend.health import backend_health, ml_health
from backend.storage import init_storage


async def main() -> int:
    init_storage()
    backend = await backend_health()
    ml = await ml_health()
    ok = bool(backend.get("ok")) and bool(ml.get("ok"))
    if not ok:
        print({"backend": backend, "ml": ml})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
