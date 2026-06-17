#!/usr/bin/env python3
"""
옵션 3 (진짜 벡터 검색) 데모·시연 스크립트.

이 스크립트는 워크샵 데이터 폴더의 embeddings.json과 함께 배포됩니다.
같은 폴더에 두고 실행하면, 임의의 질문을 Bedrock Cohere Embed v4로
임베딩해서 가장 가까운 문서 청크 3개를 찾아 출력합니다.

사용 예:
  python3 demo-vector-search.py "외담대가 뭔가요?"
  python3 demo-vector-search.py --mode keyword "외담대가 뭔가요?"
  python3 demo-vector-search.py --mode both "자금 어려운데 지원받을 수 있나요?"

준비물:
  1. pip install boto3
  2. AWS 자격증명 (다음 중 하나)
     - 환경변수: AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_SESSION_TOKEN
     - 프로파일: aws configure --profile <name> 후 AWS_PROFILE=<name>
  3. Bedrock Cohere Embed v4 사용 권한
     - 서울 리전(ap-northeast-2)에서는 Global inference profile(global.cohere.embed-v4:0)로 호출

옵션:
  --embeddings-file PATH   embeddings.json 위치 (기본: 스크립트와 같은 폴더)
  --model MODEL_ID         기본: global.cohere.embed-v4:0
  --region REGION          기본: ap-northeast-2
  --mode {vector|keyword|both}  기본: vector
  --top-k N                상위 몇 개 (기본 3)
"""
import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

DEFAULT_MODEL_ID = "global.cohere.embed-v4:0"
DEFAULT_REGION = "ap-northeast-2"
OUTPUT_DIMENSION = 1024
PREVIEW_CHARS = 120

# ANSI 색상
BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
GREEN = "\033[32m"
MAGENTA = "\033[35m"
RESET = "\033[0m"


def load_embeddings(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"❌ {path} 이 없습니다. 같은 폴더에 embeddings.json을 두거나 --embeddings-file 로 경로를 지정하세요.")
    data = json.loads(path.read_text(encoding="utf-8"))
    print(f"{DIM}[로드] {path.name} — 모델={data['model']} 차원={data['dimension']} 청크={len(data['chunks'])}{RESET}")
    return data


def embed_query(text: str, model_id: str, region: str) -> list[float]:
    try:
        import boto3
    except ImportError:
        sys.exit("❌ boto3 가 없습니다. `pip install boto3` 후 다시 실행하세요.")
    session = boto3.Session(region_name=region)
    client = session.client("bedrock-runtime")
    resp = client.invoke_model(
        modelId=model_id,
        body=json.dumps({
            "texts": [text],
            "input_type": "search_query",
            "output_dimension": OUTPUT_DIMENSION,
            "embedding_types": ["float"],
        }),
    )
    payload = json.loads(resp["body"].read())
    return payload["embeddings"]["float"][0]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


def vector_search(query: str, data: dict, model_id: str, region: str, top_k: int):
    print(f"\n{BOLD}{CYAN}[벡터 검색]{RESET} 질문: {YELLOW}{query}{RESET}")
    print(f"{DIM}1) Bedrock {model_id} 호출 → {OUTPUT_DIMENSION}차원 쿼리 벡터 생성...{RESET}")
    q_vec = embed_query(query, model_id, region)
    head = ", ".join(f"{v:+.4f}" for v in q_vec[:5])
    print(f"{DIM}   vector[:5] = [{head}, ...]{RESET}")
    print(f"{DIM}2) 전체 {len(data['chunks'])}개 청크와 코사인 유사도 계산...{RESET}")
    scored = [(cosine(q_vec, c["vector"]), c) for c in data["chunks"]]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


def keyword_search(query: str, data: dict, top_k: int):
    print(f"\n{BOLD}{MAGENTA}[키워드 매칭]{RESET} 질문: {YELLOW}{query}{RESET}")
    terms = [t for t in re.findall(r"\w+", query) if len(t) >= 2]
    print(f"{DIM}   검색어 분리: {terms}{RESET}")
    scored = []
    for c in data["chunks"]:
        hits = sum(c["text"].count(t) for t in terms)
        if hits > 0:
            scored.append((hits, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


def print_hits(hits, score_fmt):
    if not hits:
        print(f"   {DIM}(결과 없음){RESET}")
        return
    for rank, (score, chunk) in enumerate(hits, 1):
        preview = chunk["text"][:PREVIEW_CHARS].replace("\n", " ")
        heading = (chunk.get("heading") or "")[:30]
        print(f"  {GREEN}[{rank}] {score_fmt(score)}{RESET}  "
              f"{chunk['id']}  {DIM}({chunk['source']} · {heading}){RESET}")
        print(f"      {preview}...")


def default_embeddings_path() -> Path:
    # 스크립트와 같은 폴더의 embeddings.json 을 기본으로 찾음.
    return Path(__file__).resolve().parent / "embeddings.json"


def main():
    ap = argparse.ArgumentParser(
        description="옵션 3 벡터 검색 데모",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="embeddings.json 과 같은 폴더에 두고 실행하는 게 가장 간단합니다.",
    )
    ap.add_argument("query", help="질문 텍스트")
    ap.add_argument("--embeddings-file", default=str(default_embeddings_path()),
                    help="embeddings.json 경로 (기본: 스크립트와 같은 폴더)")
    ap.add_argument("--model", default=DEFAULT_MODEL_ID,
                    help=f"Bedrock 모델 ID (기본: {DEFAULT_MODEL_ID})")
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", DEFAULT_REGION),
                    help=f"AWS 리전 (기본: {DEFAULT_REGION}, 환경변수 AWS_REGION으로도 설정 가능)")
    ap.add_argument("--mode", choices=["vector", "keyword", "both"], default="vector",
                    help="vector(기본) | keyword | both — 두 방식 비교")
    ap.add_argument("--top-k", type=int, default=3, help="상위 몇 개 (기본 3)")
    args = ap.parse_args()

    data = load_embeddings(Path(args.embeddings_file))

    if args.mode in ("vector", "both"):
        hits = vector_search(args.query, data, args.model, args.region, args.top_k)
        print(f"\n{BOLD}상위 {args.top_k}개 (코사인 유사도){RESET}")
        print_hits(hits, lambda s: f"{s:.3f}")

    if args.mode in ("keyword", "both"):
        hits = keyword_search(args.query, data, args.top_k)
        print(f"\n{BOLD}상위 {args.top_k}개 (단어 출현 횟수){RESET}")
        print_hits(hits, lambda s: f"{s:3d}회")


if __name__ == "__main__":
    main()
