"""Chạy baseline B2: hệ thống nền (mã gốc, Gemini) trên 100 câu hỏi miền Quy chế.

Mã gốc không nằm trong repo; script nạp nó từ một thư mục ngoài repo. Chuẩn bị:
    git archive <commit-cố-định-trong-docs/reuse_vs_new.md> legacy | tar -x -C <B2_BASE_DIR>
    pip install langchain-google-genai langchain-core langchain-text-splitters qdrant-client \
        "markitdown[pdf]" pdfplumber pymupdf pydantic-settings   # nên dùng venv riêng
    export GEMINI_API_KEY=...   # đặt trong .env (đã bị .gitignore chặn), không commit

Chạy (cấu hình giữ nguyên bản gốc: RRF_K = 15, top_k = 5, nhiệt độ 0,2, cắt đoạn bằng MarkItDown;
đổi model sinh bằng biến môi trường GEMINI_CHAT_MODEL, giá trị được ghi vào từng dòng kết quả):
    python scripts/run_b2.py --base-dir <B2_BASE_DIR> --pdf data/domain/<quy_che>.pdf \
        --gold-dir data/gold --out <kết_quả>.jsonl --embed-cache <đệm>.pkl

Bảo vệ hạn mức (gói miễn phí: sinh văn bản 20 lượt/ngày/dự án/model, embedding 1000 lượt/ngày):
- Mỗi câu gửi đúng MỘT request sinh: không thử lại (`max_retries=1`), không tự nối tiếp
  (`automatic_continuation=False`), có timeout HTTP thật. Lỗi 429/503 vẫn có thể bị tính vào hạn mức.
- Gặp bất kỳ lỗi nào thì ghi dòng lỗi và DỪNG cả lần chạy (không sang câu kế).
- Ngân sách lượt sinh trong ngày được trừ TRƯỚC khi gọi và lưu bền ở tệp DÙNG CHUNG (`--budget-file`,
  mặc định ~/.cache/run_b2_budget.json), tính riêng theo (model, ngày hạn mức), có khóa liên tiến trình;
  hai lần chạy với hai đường dẫn kết quả khác nhau vẫn trừ chung một ngân sách.
- Mỗi request sinh được ghi vào `<kết_quả>.calls.jsonl` (giờ, câu hỏi, model, trạng thái, thời gian, token).
- `<kết_quả>.manifest.json` ghi model, cấu hình, SHA-256 của PDF, gold, prompt và chính script, commit của
  mã gốc (`--base-commit`) và dòng lệnh; chạy tiếp mà manifest không khớp thì dừng (mã thoát 5).
- Nạp tài liệu không thành công hoàn toàn thì dừng (mã thoát 2), không chạy trên index thiếu chunk.
- Khóa `<kết_quả>.lock` chặn hai lần chạy chồng nhau; bộ canh giờ kết thúc cả tiến trình nếu một câu treo.
- Embedding được điều tiết (100 lượt/phút) và lưu ra --embed-cache để lần sau không tốn lại.
Chỉ lưu kết quả thô, không tính điểm.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
import sys
import threading
import time
import types
from pathlib import Path


class QuotaStop(Exception):
    """Ngân sách lượt sinh trong ngày hạn mức đã hết: dừng lần chạy."""


def _install_settings_stub(api_key: str) -> None:
    """Thay `legacy/config.py` (cần PostgreSQL, MinIO... của backend) bằng cấu hình tối thiểu."""
    stub = types.ModuleType("legacy.config")
    stub.settings = types.SimpleNamespace(
        GEMINI_API_KEY=api_key, QDRANT_URL=":memory:", QDRANT_API_KEY=""
    )
    sys.modules["legacy.config"] = stub


def _call_once(fn, *args, **kwargs):
    """Gọi đúng một lần, không thử lại: lỗi 429/503 vẫn có thể bị tính vào hạn mức ngày."""
    return fn(*args, **kwargs)


def _quota_day() -> str:
    """Ngày hạn mức: hồi lúc nửa đêm giờ Thái Bình Dương (UTC-8 mùa đông = 15:00 giờ Việt Nam)."""
    return str((dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=8)).date())


DEFAULT_BUDGET_FILE = Path.home() / ".cache" / "run_b2_budget.json"


@contextlib.contextmanager
def _file_lock(path: Path, timeout: float = 30.0):
    """Khóa liên tiến trình bằng tệp tạo độc quyền (dùng cho tệp ngân sách dùng chung)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + timeout
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.time() > deadline:
                raise TimeoutError(f"không lấy được khóa {path}; xóa khóa nếu không còn tiến trình nào giữ")
            time.sleep(0.05)
    try:
        yield
    finally:
        os.close(fd)
        path.unlink(missing_ok=True)


def _spend_generate_budget(path: Path, cap: int, model: str) -> int:
    """Trừ một lượt sinh vào ngân sách của (model, ngày hạn mức); dừng khi hết.

    Tệp ngân sách và khóa dùng chung cho mọi lần chạy (không phụ thuộc đường dẫn kết quả),
    vì hạn mức là của dự án và model chứ không phải của từng tệp kết quả.
    """
    with _file_lock(path.with_suffix(".lock")):
        state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        day = _quota_day()
        if state.get("day") != day:
            state = {"day": day, "used": {}}
        used = state["used"].get(model, 0)
        if used >= cap:
            raise QuotaStop(f"đã dùng {used}/{cap} lượt sinh của {model} trong ngày hạn mức {day}")
        state["used"][model] = used + 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state), encoding="utf-8")
        return used + 1


class ManifestMismatch(Exception):
    """Lần chạy tiếp dùng cấu hình hoặc đầu vào khác với lần đã ghi trong manifest."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Các khóa của manifest chỉ mang tính ghi chép, không so khi chạy tiếp.
_MANIFEST_VOLATILE = {"argv", "gen_budget", "created_at"}


def _check_manifest(path: Path, new: dict, has_results: bool, allow_missing: bool = False) -> None:
    """Ghi manifest ở lần chạy đầu; chạy tiếp thì bắt buộc khớp mọi khóa định danh."""
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        diff = sorted(k for k in (set(old) | set(new)) - _MANIFEST_VOLATILE if old.get(k) != new.get(k))
        if diff:
            raise ManifestMismatch(
                "lần chạy tiếp khác manifest ở: " + ", ".join(f"{k} ({old.get(k)!r} -> {new.get(k)!r})" for k in diff))
        return
    if has_results and not allow_missing:
        raise ManifestMismatch(f"đã có kết quả nhưng chưa có manifest {path}; dùng --allow-no-manifest nếu chấp nhận "
                               "không kiểm được cấu hình của các câu đã chạy")
    path.write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8")


def _ingest_ok(result) -> bool:
    """Chỉ chạy tiếp khi nạp tài liệu thành công hoàn toàn: index thiếu chunk làm sai kết quả."""
    return result.status == "success"


def _throttle_embeddings(cache_path: Path, max_per_minute: int = 80, slice_size: int = 40) -> None:
    """Điều tiết và lưu đệm lời gọi embedding để không vượt hạn mức miễn phí (100 lượt/phút).

    Chỉ thay cách gọi, không đổi kết quả: embedding của cùng một văn bản là xác định, nên
    văn bản đã gọi được dùng lại (tiêu đề chunk lặp lại nhiều lần trong bước xếp hạng lại).
    """
    import pickle

    from legacy.rag.embeddings import gemini as g

    cls = g.GeminiEmbeddingService
    orig_docs, orig_query = cls.embed_documents, cls.embed_query
    cache: dict[str, list[float]] = pickle.load(open(cache_path, "rb")) if cache_path.exists() else {}
    print(f"[embed] đệm trên đĩa: {len(cache)} văn bản", flush=True)
    window: list[float] = []

    def wait(n: int) -> None:
        while True:
            now = time.time()
            while window and now - window[0] > 60:
                window.pop(0)
            if len(window) + n <= max_per_minute:
                window.extend([now] * n)
                return
            time.sleep(max(1.0, 60 - (now - window[0]) + 0.5))

    def embed_documents(self, texts):
        missing = list(dict.fromkeys(t for t in texts if t not in cache))
        for i in range(0, len(missing), slice_size):
            part = missing[i : i + slice_size]
            wait(len(part))
            vecs = _call_once(orig_docs, self, part)
            cache.update(zip(part, vecs))
            pickle.dump(cache, open(cache_path, "wb"))
        return [cache[t] for t in texts]

    def embed_query(self, text):
        wait(1)
        return _call_once(orig_query, self, text)

    cls.embed_documents, cls.embed_query = embed_documents, embed_query


def _make_llm(st, api_key: str, calls_log: Path | None = None, cur: dict | None = None,
              timeout: float = 120, base_url: str | None = None):
    """LLM sinh: đúng một request HTTP mỗi lần gọi, có timeout thật, không tự nối tiếp.

    Mỗi request được ghi vào `calls_log` (nếu có) kèm mã câu hỏi `cur["qid"]`.
    """
    from langchain_google_genai import ChatGoogleGenerativeAI

    kwargs = {"base_url": base_url} if base_url else {}
    llm = ChatGoogleGenerativeAI(
        model=st.GEMINI_CHAT_MODEL, google_api_key=api_key,
        temperature=st.GEMINI_TEMPERATURE, max_output_tokens=st.GEMINI_MAX_OUTPUT_TOKENS,
        max_retries=1,  # 1 = không thử lại (0 bị SDK hiểu là mặc định 5)
        timeout=timeout, **kwargs)
    if calls_log is not None:
        models = llm.client.models
        orig = models.generate_content

        def logged(*a, **kw):
            rec, t0 = ({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "qid": (cur or {}).get("qid"),
                        "model": st.GEMINI_CHAT_MODEL}, time.time())
            try:
                r = orig(*a, **kw)
                u = getattr(r, "usage_metadata", None)
                rec.update(status=200, thoughts=getattr(u, "thoughts_token_count", None),
                           out=getattr(u, "candidates_token_count", None))
                return r
            except Exception as exc:  # noqa: BLE001
                rec.update(status=getattr(exc, "code", None), err=str(exc)[:200])
                raise
            finally:
                rec["s"] = round(time.time() - t0, 1)
                with open(calls_log, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        models.generate_content = logged
    # Model 3.x trả content là danh sách các phần (text + thoughtSignature); mã gốc gọi .strip() trên chuỗi.
    # Chỉ ghép các phần text thành một chuỗi, không đổi nội dung câu trả lời.
    from langchain_core.runnables import RunnableLambda

    def _flatten(msg):
        c = getattr(msg, "content", None)
        if isinstance(c, list):
            msg.content = "".join(p if isinstance(p, str) else (p.get("text") or "")
                                  for p in c if isinstance(p, (str, dict)) and (isinstance(p, str) or p.get("type", "text") == "text"))
        return msg

    return llm.bind(automatic_continuation=False) | RunnableLambda(_flatten)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default=os.environ.get("B2_BASE_DIR"), required=not os.environ.get("B2_BASE_DIR"))
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--gold-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sleep", type=float, default=7.0, help="giây nghỉ giữa hai câu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=120, help="giây chờ tối đa cho request sinh (timeout HTTP thật)")
    ap.add_argument("--gen-budget", type=int, default=18, help="số lượt sinh tối đa mỗi (model, ngày hạn mức) (hạn mức thật là 20)")
    ap.add_argument("--budget-file", default=str(DEFAULT_BUDGET_FILE),
                    help="tệp ngân sách dùng chung cho mọi lần chạy, khóa kèm theo cùng thư mục")
    ap.add_argument("--base-commit", default=os.environ.get("B2_BASE_COMMIT"),
                    help="commit mà thư mục --base-dir được xuất ra (ghi vào manifest)")
    ap.add_argument("--allow-no-manifest", action="store_true",
                    help="cho chạy tiếp trên tệp kết quả cũ chưa có manifest")
    ap.add_argument("--embed-cache", required=True, help="tệp pickle lưu embedding đã gọi (dùng lại khi chạy tiếp)")
    args = ap.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        print("Thiếu GEMINI_API_KEY", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = out.with_suffix(".lock")
    try:
        lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print(f"Đã có phiên chạy khác hoặc phiên trước chưa dọn khóa: {lock}. Kiểm tra không còn tiến trình "
              "run_b2.py rồi xóa khóa.", file=sys.stderr)
        return 1
    try:
        return _run(args, api_key, out)
    finally:
        os.close(lock_fd)
        lock.unlink(missing_ok=True)


def _run(args, api_key: str, out: Path) -> int:
    sys.path.insert(0, args.base_dir)
    _install_settings_stub(api_key)

    from qdrant_client import QdrantClient

    from legacy.rag.pipeline import MarketingRAGEngine

    _throttle_embeddings(Path(args.embed_cache))

    engine = MarketingRAGEngine(qdrant_client=QdrantClient(":memory:"))
    cur: dict = {"qid": None}
    calls_log = out.with_suffix(".calls.jsonl")
    engine.generator.llm = _make_llm(engine.settings, api_key, calls_log, cur, timeout=args.timeout)

    t0 = time.time()
    result = engine.processor.process_document(file_path=args.pdf, filename=Path(args.pdf).name)
    print(f"[ingest] status={result.status} chunks={result.chunks_count} msg={result.message} ({time.time() - t0:.0f}s)")
    if not _ingest_ok(result):
        print("[ingest] không thành công hoàn toàn: dừng, không chạy trên index thiếu chunk", file=sys.stderr)
        return 2

    questions = []
    gold_hash = hashlib.sha256()
    for split in ("dev", "test"):
        gold_path = Path(args.gold_dir) / f"gold_{split}.jsonl"
        gold_hash.update(gold_path.read_bytes())
        with open(gold_path, encoding="utf-8") as f:
            questions += [json.loads(line) | {"split": split} for line in f if line.strip()]
    questions.sort(key=lambda x: x["id"])
    if args.limit:
        questions = questions[: args.limit]

    st = engine.settings
    manifest = {
        "chat_model": st.GEMINI_CHAT_MODEL, "embedding_model": st.GEMINI_EMBEDDING_MODEL,
        "rrf_k": st.RRF_K, "top_k": st.DEFAULT_TOP_K, "chunk_size": st.CHUNK_SIZE,
        "chunk_overlap": st.CHUNK_OVERLAP, "temperature": st.GEMINI_TEMPERATURE,
        "max_output_tokens": st.GEMINI_MAX_OUTPUT_TOKENS, "max_retries": 1, "automatic_continuation": False,
        "pdf_sha256": _sha256(Path(args.pdf)), "gold_sha256": gold_hash.hexdigest(),
        "prompt_sha256": _text_sha256(repr(engine.generator.prompt)),
        "runner_sha256": _sha256(Path(__file__)), "base_commit": args.base_commit,
        "argv": sys.argv[1:], "gen_budget": args.gen_budget,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    done: set[str] = set()
    has_results = out.exists() and out.stat().st_size > 0
    try:
        _check_manifest(out.with_suffix(".manifest.json"), manifest, has_results, args.allow_no_manifest)
    except ManifestMismatch as exc:
        print(f"[manifest] {exc}", file=sys.stderr)
        return 5
    if out.exists():  # chạy tiếp: giữ các câu đã có câu trả lời, bỏ các dòng lỗi để chạy lại
        kept = [line for line in open(out, encoding="utf-8") if line.strip() and not json.loads(line).get("error")]
        out.write_text("".join(kept), encoding="utf-8")
        done = {json.loads(line)["id"] for line in kept}
    top_k = engine.settings.DEFAULT_TOP_K
    budget_file = Path(args.budget_file)
    watchdog_s = args.timeout + 180  # truy hồi (embedding) + sinh; quá giờ thì kết thúc cả tiến trình

    with open(out, "a", encoding="utf-8", newline="\n") as f:
        for q in questions:
            if q["id"] in done:
                continue
            cur["qid"] = q["id"]
            row = {"id": q["id"], "split": q["split"], "question": q["question"], "system": "B2_original_chunks",
                   "config": {"chat_model": engine.settings.GEMINI_CHAT_MODEL, "rrf_k": engine.settings.RRF_K,
                              "top_k": top_k, "chunk_size": engine.settings.CHUNK_SIZE,
                              "temperature": engine.settings.GEMINI_TEMPERATURE,
                              "max_retries": 1, "automatic_continuation": False}}
            start = time.time()

            def _kill():
                print(f"[canh giờ] {q['id']} quá {watchdog_s:.0f}s: kết thúc tiến trình", flush=True)
                os._exit(4)

            timer = threading.Timer(watchdog_s, _kill)
            timer.daemon = True
            timer.start()
            try:
                docs = _call_once(engine.retriever.retrieve, question=q["question"], top_k=top_k)
                t_ret = time.time() - start
                used = _spend_generate_budget(budget_file, args.gen_budget, engine.settings.GEMINI_CHAT_MODEL)
                resp = engine.generator.generate(question=q["question"], documents=docs)
            except Exception as exc:  # noqa: BLE001
                timer.cancel()
                row.update(answer=None, contexts=[], error=repr(exc)[:500], total_s=round(time.time() - start, 3))
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[dừng] {q['id']}: {type(exc).__name__}: giữ hạn mức, không thử câu kế", flush=True)
                return 3
            timer.cancel()
            row.update(
                answer=resp.answer, retrieval_s=round(t_ret, 3), total_s=round(time.time() - start, 3),
                contexts=[{"headings": (d.metadata or {}).get("headings"), "chunk_id": (d.metadata or {}).get("chunk_id"),
                           "text": d.page_content} for d in docs],
                error=None, generate_calls_today=used)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{q['id']} ok {row['total_s']}s (lượt sinh hôm nay: {used})", flush=True)
            time.sleep(args.sleep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
