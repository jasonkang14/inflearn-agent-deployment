"""브라우저 창 2개 데모 자동화 (2.2 클리프행어 · 2.3 동시성 · 3.1 세션 격리 · 4.1 동시 스트리밍 · 8.1 캐시 공유).

같은 브라우저(컨텍스트) 안의 탭 2개를 열고, 각 탭이 자기 메시지 목록을 순서대로 보내되 두 탭은 동시에 진행한다.
각 메시지의 시작/완료 시각(epoch ms)·소요 시간·응답을 JSON으로 출력하고, 원하면 중간 스크린샷을 남긴다.
(육안 데모의 대체가 아니라 **측정 기록용**이다 — 촬영은 실제 탭 2개로 한다)

    uv run python scripts/two_windows.py --a "질문 A" --b "질문 B"
    uv run python scripts/two_windows.py --a "내 이름은 철수야" --a "내 이름이 뭐지?" --b "내 이름이 뭐지?" --b-delay 6 --storage localStorage
    uv run python scripts/two_windows.py --a "..." --b "..." --shots data/shots/2.2
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from playwright.async_api import async_playwright

BASE = "http://localhost:8000"


async def send(page, message: str) -> dict:
    await page.fill("#input", message)
    t0 = time.time()
    await page.click("#send")
    last = None
    while time.time() - t0 < 180:  # 완료될 때까지 window.__bt.last.doneEpoch 폴링
        last = await page.evaluate("window.__bt && window.__bt.last")
        if last and last.get("doneEpoch"):
            break
        await asyncio.sleep(0.1)
    last = last or {}
    return {
        "message": message,
        "startedEpoch": last.get("startedEpoch"),
        "doneEpoch": last.get("doneEpoch"),
        "elapsedMs": last.get("elapsedMs"),
        "status": last.get("status"),
        "cache": last.get("cache"),
        "pid": last.get("pid"),
        "firstTokenMs": last.get("firstTokenMs"),
        "firstProgressMs": last.get("firstProgressMs"),
        "answer": last.get("answer"),
    }


async def run_tab(page, url: str, label: str, messages: list[str], delay: float, results: dict):
    if delay:
        await asyncio.sleep(delay)
    await page.goto(url)  # 지연 후에 페이지를 연다 = "두 번째 사용자가 나중에 접속"
    out = []
    for i, m in enumerate(messages):
        r = await send(page, m)
        r["tab"], r["i"] = label, i
        out.append(r)
        print(
            f"[{label}#{i}] {r['elapsedMs']}ms status={r['status']} cache={r.get('cache')} :: {str(r['answer'])[:60]}",
            file=sys.stderr,
        )
    results[label] = out


async def snapshots(pages: dict, shots: Path, every: float, stop: asyncio.Event):
    t0 = time.time()
    while not stop.is_set():
        for label, page in pages.items():
            try:
                await page.screenshot(path=str(shots / f"t{int(time.time() - t0):03d}s-{label}.png"))
            except Exception:
                pass
        try:
            await asyncio.wait_for(stop.wait(), timeout=every)
        except asyncio.TimeoutError:
            pass


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", action="append", default=[], help="탭 A가 보낼 메시지(여러 번 가능)")
    ap.add_argument("--b", action="append", default=[], help="탭 B가 보낼 메시지(여러 번 가능)")
    ap.add_argument("--b-delay", type=float, default=0.5, help="탭 B가 페이지를 열고 보내기 시작할 때까지의 지연(초)")
    ap.add_argument("--shots", default=None, help="스크린샷 디렉토리")
    ap.add_argument("--every", type=float, default=2.0, help="스크린샷 간격(초)")
    ap.add_argument("--url", default=BASE)
    ap.add_argument("--storage", default=None, help="'localStorage' | 'sessionStorage' — 두 탭의 session_id를 함께 출력")
    args = ap.parse_args()

    shots = Path(args.shots) if args.shots else None
    if shots:
        shots.mkdir(parents=True, exist_ok=True)

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        context = await browser.new_context(viewport={"width": 640, "height": 600})
        page_a = await context.new_page()
        page_b = await context.new_page()

        results: dict = {}
        stop = asyncio.Event()
        snap = asyncio.create_task(snapshots({"A": page_a, "B": page_b}, shots, args.every, stop)) if shots else None
        await asyncio.gather(
            run_tab(page_a, args.url, "A", args.a, 0, results),
            run_tab(page_b, args.url, "B", args.b, args.b_delay, results),
        )
        stop.set()
        if snap:
            await snap
            await page_a.screenshot(path=str(shots / "final-A.png"))
            await page_b.screenshot(path=str(shots / "final-B.png"))

        storage = None
        if args.storage:
            storage = {  # 저장소에 남은 값과 각 탭이 실제로 쓴 세션 id
                "A": await page_a.evaluate(f"window.{args.storage}.getItem('session_id')"),
                "B": await page_b.evaluate(f"window.{args.storage}.getItem('session_id')"),
                "used_A": await page_a.evaluate("window.__bt && window.__bt.sessionId"),
                "used_B": await page_b.evaluate("window.__bt && window.__bt.sessionId"),
            }
        await browser.close()

    allr = [r for v in results.values() for r in v]  # 타임라인 요약 (첫 시작을 0으로)
    t0 = min((r["startedEpoch"] for r in allr if r["startedEpoch"]), default=0)
    for r in allr:
        r["start_s"] = round((r["startedEpoch"] - t0) / 1000, 2) if r["startedEpoch"] else None
        r["done_s"] = round((r["doneEpoch"] - t0) / 1000, 2) if r["doneEpoch"] else None
    print(json.dumps({"results": allr, "storage": storage}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
