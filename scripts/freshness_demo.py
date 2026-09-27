"""9.3 — 문서 최신화: 메타데이터 버전 관리 · 결정적 id(재실행해도 중복 없음) · stale 삭제 · 최신본만 인용.

배포 관점 포인트: 이 쓰기(upsert/삭제)가 서비스 중에도 안전한 것은 벡터DB가 앱과 분리된 전용 컨테이너(5.2)이기
때문이다 — 서비스가 읽는 동안 관리 스크립트가 HTTP로 쓴다. (로컬 파일 Chroma였다면 프로세스 간 동시 쓰기가 안전하지 않다)

    CHROMA_HOST=localhost CHROMA_PORT=8001 uv run python scripts/freshness_demo.py [--collection inhouse-versioned] [--cleanup]
흐름: [1] v1 색인 → 개정 전 답 · [2] v2 추가 → v1·v2 혼재(오래된 답변 위험) · [3] stale(v1) 삭제 · [4] 최신 버전 필터 검색 · [5] 잔여 v1 = 0
"""

import argparse
import sys
import warnings

from dotenv import load_dotenv

from app.config import ROOT, get_settings

warnings.filterwarnings("ignore")
load_dotenv(ROOT / ".env")

from langchain_core.documents import Document  # noqa: E402
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402

from app.retrieval import build_vector_store  # noqa: E402

SOURCE = "it_support_guide"
SERVICE_COLLECTIONS = ("inhouse-collection", "inhouse-contextual")  # 서비스가 쓰는 컬렉션(기본 · 9.2 블루/그린) — 데모가 건드리면 안 된다
V2_ADDITION = """

## 2025년 개정 — VPN 접속 정책

2025년 6월 1일부터 사내 VPN 접속 시 **SSO 인증이 필수**이며, 기존 VPN 전용 비밀번호는 폐지된다.
VPN 접속 요청은 IT 지원팀 승인 후 SSO 계정에 권한이 부여되며, 미승인 단말의 접속은 차단된다.
"""


def chunks_for(text: str, version: int, updated_at: str) -> tuple[list[Document], list[str]]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs, ids = [], []
    for i, part in enumerate(splitter.split_text(text)):
        docs.append(Document(page_content=part, metadata={"source": SOURCE, "version": version, "updated_at": updated_at}))
        ids.append(f"{SOURCE}-v{version}-{i}")  # 결정적 id → 같은 버전을 다시 넣으면 덮어쓴다(재실행해도 중복 없음). 버전이 다르면 id도 달라 공존한다
    return docs, ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", default="inhouse-versioned")
    ap.add_argument("--cleanup", action="store_true", help="끝나면 데모 컬렉션 삭제")
    args = ap.parse_args()
    settings = get_settings()
    q = "VPN 접속은 어떻게 하나요?"

    # 이 셸의 CHROMA_COLLECTION만으로는 모른다(compose의 앱은 다른 값일 수 있다) → 알려진 서비스 이름도 막는다
    if args.collection in {settings.chroma_collection, *SERVICE_COLLECTIONS}:
        print(f"{args.collection}은 서비스가 쓰는 컬렉션입니다 — 데모는 별도 컬렉션에서 (--collection)")
        return 2
    if not settings.chroma_host:  # 관리 스크립트가 서비스의 Chroma 서버가 아니라 로컬 파일을 열면 서버는 이 변경을 못 본다
        print(f"⚠️ CHROMA_HOST가 없어 로컬 파일({settings.chroma_persist_dir})을 엽니다 — compose의 Chroma를 고치려면 CHROMA_HOST=localhost CHROMA_PORT=8001")
    store = build_vector_store(settings, collection=args.collection)
    store.delete_collection()  # 데모 컬렉션 — 재실행해도 같은 결과가 나오게 처음부터
    store = build_vector_store(settings, collection=args.collection)

    v1_text = (ROOT / "documents" / f"{SOURCE}.md").read_text(encoding="utf-8")
    docs, ids = chunks_for(v1_text, 1, "2024-01-01")
    store.add_documents(docs, ids=ids)
    before = store.similarity_search(q, k=3)
    print(f"[1] v1 색인: {len(ids)}청크 → 질문 {q!r} → 'SSO' 언급? {'예' if any('SSO' in d.page_content for d in before) else '아니오 (개정 전 내용)'}")

    docs2, ids2 = chunks_for(v1_text + V2_ADDITION, 2, "2025-06-01")  # 개정판 발행
    store.add_documents(docs2, ids=ids2)
    mixed = store.similarity_search(q, k=3)
    print(f"[2] v2 추가(id가 달라 v1과 공존): {len(ids2)}청크 → 총 {store._collection.count()}청크. 그냥 검색하면 버전이 섞인다: {[d.metadata.get('version') for d in mixed]}")

    stale = store.get(where={"$and": [{"source": SOURCE}, {"version": 1}]})
    store.delete(ids=stale["ids"])
    print(f"[3] stale 삭제: v1 청크 {len(stale['ids'])}개 제거 → 총 {store._collection.count()}청크")

    latest = max((m["version"] for m in store.get(where={"source": SOURCE})["metadatas"]), default=None)  # 최신 버전은 데이터에서 찾는다
    if latest is None:
        print(f"[4] {SOURCE} 청크가 하나도 없습니다 — 색인부터")
        return 1
    after = store.similarity_search(q, k=3, filter={"version": latest})
    has_sso = any("SSO" in d.page_content for d in after)
    print(f"[4] 최신본(version={latest}) 필터 검색 → 'SSO 인증 필수' 회수? {'예 ✓' if has_sso else '아니오 ✗'}")
    if after:
        print(f"    인용: {after[0].page_content.strip()[:110]}…")
    left = store.get(where={"$and": [{"source": SOURCE}, {"version": 1}]})
    print(f"[5] 남은 v1 청크: {len(left['ids'])}개 (0이어야 한다)")

    if args.cleanup:
        store.delete_collection()
        print("데모 컬렉션 삭제")
    return 0 if has_sso and not left["ids"] else 1


if __name__ == "__main__":
    sys.exit(main())
