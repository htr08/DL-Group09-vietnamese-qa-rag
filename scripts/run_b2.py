"""Chạy baseline B2: hệ thống nền (mã gốc, Gemini) trên 100 câu hỏi miền Quy chế.

Mã gốc không nằm trong repo; script nạp nó từ một thư mục ngoài repo. Chuẩn bị:
    git archive <commit-cố-định-trong-docs/reuse_vs_new.md> legacy | tar -x -C <B2_BASE_DIR>
    pip install langchain-google-genai langchain-core langchain-text-splitters qdrant-client \
        "markitdown[pdf]" pdfplumber pymupdf pydantic-settings   # nên dùng venv riêng
    export GEMINI_API_KEY=...   # PowerShell: $env:GEMINI_API_KEY = "..."
Script chỉ đọc biến môi trường, không nạp tệp `.env`. Không commit API key.

Chạy (cấu hình giữ nguyên bản gốc: RRF_K = 15, top_k = 5, nhiệt độ 0,2, cắt đoạn bằng MarkItDown;
đổi model sinh bằng biến môi trường GEMINI_CHAT_MODEL, giá trị được ghi vào từng dòng kết quả):
    python scripts/run_b2.py --base-dir <B2_BASE_DIR> --pdf data/domain/<quy_che>.pdf \
        --gold-dir data/gold --out <kết_quả>.jsonl --embed-cache <đệm>.pkl

Bảo vệ hạn mức (gói miễn phí: sinh văn bản 20 lượt/ngày/dự án/model, embedding 1000 lượt/ngày):
- Mỗi câu gửi đúng MỘT request sinh: không thử lại (`max_retries=1`), không tự nối tiếp
  (`automatic_continuation=False`), có timeout HTTP thật. Lỗi 429/503 vẫn có thể bị tính vào hạn mức.
- `--base-dir` được đối chiếu với mã gốc ở commit cố định (SHA-256 của mọi file trong `legacy/`, bỏ qua
  `__pycache__` và khác biệt xuống dòng); thừa, thiếu hoặc khác nội dung thì dừng (mã thoát 9).
- Lượt embedding cũng được trừ trước khi gọi vào ngân sách theo (model, ngày hạn mức), tệp
  `run_b2_embed_day.json` cạnh `--budget-file` (`--embed-budget`, mặc định 950). Mã gốc thử lại
  `embed_query` tối đa 3 lần; mỗi lần thử được trừ một lượt.
- Gặp bất kỳ lỗi nào thì ghi dòng lỗi và DỪNG cả lần chạy (không sang câu kế).
- Ngân sách lượt sinh trong ngày được trừ TRƯỚC khi gọi và lưu bền ở tệp DÙNG CHUNG (`--budget-file`,
  mặc định ~/.cache/run_b2_budget.json), tính riêng theo (model, ngày hạn mức), có khóa liên tiến trình;
  hai lần chạy với hai đường dẫn kết quả khác nhau vẫn trừ chung một ngân sách.
- Mỗi request sinh được ghi vào `<kết_quả>.calls.jsonl` (giờ, câu hỏi, model, trạng thái, thời gian, token).
- `<kết_quả>.manifest.json` ghi model, cấu hình, SHA-256 của PDF, gold, prompt và chính script, commit và
  mã băm của mã gốc đã đối chiếu, và dòng lệnh; chạy tiếp mà manifest không khớp thì dừng (mã thoát 5).
- Nạp tài liệu không thành công hoàn toàn thì dừng (mã thoát 2), không chạy trên index thiếu chunk.
- Manifest, đệm embedding và tệp kết quả cũ được kiểm TRƯỚC khi nạp tài liệu; đệm gắn với model embedding
  (khác model thì dừng, mã thoát 6). Tệp kết quả chỉ được ghi lại sau khi nạp thành công. Bộ giới hạn embedding dùng chung mọi tiến trình qua tệp cạnh `--budget-file`.
- Manifest ghi phiên bản các thư viện đã cài (`libraries`, `python`); chạy tiếp với phiên bản khác thì dừng.
  Phiên bản không được ghim trong script: ghim bằng requirements riêng của venv chạy B2 rồi để manifest xác nhận.
- Khóa `<kết_quả>.lock` chặn hai lần chạy chồng nhau; bộ canh giờ gỡ khóa rồi kết thúc cả tiến trình nếu
  một câu treo.
- Embedding được điều tiết (80 lượt/phút, hạn mức 100) và lưu ra --embed-cache để lần sau không tốn lại.
  Đệm được đọc, ghi dưới khóa `<đệm>.lock`; khi ghi thì gộp với nội dung trên đĩa rồi thay tệp nguyên tử.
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


def _quota_day(now: dt.datetime | None = None) -> str:
    """Ngày hạn mức: hồi lúc nửa đêm giờ Thái Bình Dương (UTC-7 khi có giờ mùa hè, còn lại UTC-8).

    Giờ mùa hè theo quy tắc của Mỹ: từ 2:00 Chủ nhật thứ hai của tháng 3 (10:00 UTC) đến 2:00 Chủ nhật đầu
    của tháng 11 (09:00 UTC). Tính trực tiếp vì `zoneinfo` trên Windows cần thêm gói `tzdata`.
    """
    now = now or dt.datetime.now(dt.timezone.utc)

    def sunday(month: int, nth: int, hour: int) -> dt.datetime:
        first = dt.datetime(now.year, month, 1, hour, tzinfo=dt.timezone.utc)
        return first + dt.timedelta(days=(6 - first.weekday()) % 7 + 7 * (nth - 1))

    offset = 7 if sunday(3, 2, 10) <= now < sunday(11, 1, 9) else 8
    return str((now - dt.timedelta(hours=offset)).date())


DEFAULT_BUDGET_FILE = Path.home() / ".cache" / "run_b2_budget.json"

# Mã gốc của hệ thống nền (docs/reuse_vs_new.md): 52 file trong `legacy/`, mã băm blob trùng bản sao ở `ec633c1`.
BASE_COMMIT = "718631f371be011bb7d96f1bd27214f368dfa12e"
BASE_DIGEST = "25c6cc8c56713c5687e18c1254701ceec71e95d83e395fae3a911412a8b369e9"


def _base_digest(base_dir: Path) -> str:
    """Mã băm của mọi file trong `<base_dir>/legacy` (đường dẫn và nội dung đã chuẩn hóa LF)."""
    base = Path(base_dir)
    lines = []
    for path in (base / "legacy").rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            content = path.read_bytes().replace(b"\r\n", b"\n")
            lines.append(f"{path.relative_to(base).as_posix()} {hashlib.sha256(content).hexdigest()}\n")
    return hashlib.sha256("".join(sorted(lines)).encode("utf-8")).hexdigest()


@contextlib.contextmanager
def _file_lock(path: Path, timeout: float = 30.0):
    """Khóa liên tiến trình bằng tệp tạo độc quyền (dùng cho tệp ngân sách dùng chung)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + timeout
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except (FileExistsError, PermissionError):  # Windows: khóa đang chờ xóa trả PermissionError
            if time.time() > deadline:
                raise TimeoutError(f"không lấy được khóa {path}; xóa khóa nếu không còn tiến trình nào giữ")
            time.sleep(0.05)
    try:
        yield
    finally:
        os.close(fd)
        path.unlink(missing_ok=True)


def _spend_budget(path: Path, cap: int, model: str, n: int = 1, unit: str = "sinh") -> int:
    """Trừ `n` lượt (sinh hoặc embedding) vào ngân sách của (model, ngày hạn mức); dừng khi vượt.

    Tệp ngân sách và khóa dùng chung cho mọi lần chạy (không phụ thuộc đường dẫn kết quả),
    vì hạn mức là của dự án và model chứ không phải của từng tệp kết quả.
    """
    with _file_lock(path.with_suffix(".lock")):
        state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        day = _quota_day()
        if state.get("day") != day:
            state = {"day": day, "used": {}}
        used = state["used"].get(model, 0)
        if used + n > cap:
            raise QuotaStop(f"đã dùng {used}/{cap} lượt {unit} của {model} trong ngày hạn mức {day}")
        state["used"][model] = used + n
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state), encoding="utf-8")
        return used + n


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


class ResumeInvalid(Exception):
    """Tệp kết quả cũ không dùng để chạy tiếp được (JSON hỏng, id trùng, câu trả lời rỗng, khác gold hoặc khác cấu hình)."""


def _load_resume_rows(path: Path, questions: list[dict], config: dict) -> list[str]:
    """Đọc tệp kết quả cũ để chạy tiếp; trả về các dòng hợp lệ (đã bỏ dòng lỗi) hoặc nêu ResumeInvalid.

    Dòng có `error` bị bỏ để chạy lại. Mọi dòng còn lại phải: là JSON, có id thuộc gold và không trùng,
    có `question` và `split` khớp gold, `answer` không rỗng và `config` bằng cấu hình đang chạy.
    """
    by_id = {q["id"]: q for q in questions}
    kept: list[str] = []
    seen: set[str] = set()
    problems: list[str] = []
    for n, line in enumerate(open(path, encoding="utf-8"), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f"dòng {n}: JSON hỏng ({exc.msg})")
            continue
        if row.get("error"):
            continue
        qid = row.get("id")
        if qid not in by_id:
            problems.append(f"dòng {n}: id {qid!r} không có trong gold đang chạy")
            continue
        if qid in seen:
            problems.append(f"dòng {n}: id {qid} trùng")
            continue
        seen.add(qid)
        if row.get("question") != by_id[qid]["question"]:
            problems.append(f"dòng {n}: {qid} có câu hỏi khác gold")
        if row.get("split") != by_id[qid].get("split"):
            problems.append(f"dòng {n}: {qid} có split {row.get('split')!r} khác gold ({by_id[qid].get('split')!r})")
        if not isinstance(row.get("answer"), str) or not row["answer"].strip():
            problems.append(f"dòng {n}: {qid} có câu trả lời rỗng")
        if row.get("config") != config:
            problems.append(f"dòng {n}: {qid} có config khác lần chạy hiện tại ({row.get('config')} so với {config})")
        kept.append(line if line.endswith("\n") else line + "\n")
    if problems:
        raise ResumeInvalid("; ".join(problems[:10]) + (f" (và {len(problems) - 10} lỗi khác)" if len(problems) > 10 else ""))
    return kept


class CacheMismatch(Exception):
    """Đệm embedding thuộc model khác hoặc không ghi model."""


def _cache_lock(path: Path):
    return _file_lock(path.with_name(path.name + ".lock"))


def _load_embed_cache(path: Path, model: str, allow_legacy: bool = False) -> dict:
    """Đọc đệm embedding; từ chối đệm của model khác (vector của model cũ làm sai truy hồi)."""
    import pickle

    if not path.exists():
        return {}
    with _cache_lock(path), open(path, "rb") as fh:
        obj = pickle.load(fh)
    if isinstance(obj, dict) and set(obj) == {"model", "vectors"}:
        if obj["model"] != model:
            raise CacheMismatch(f"đệm {path} thuộc model {obj['model']!r}, đang chạy {model!r}; dùng --embed-cache khác")
        return obj["vectors"]
    if allow_legacy:
        return obj
    raise CacheMismatch(f"đệm {path} ở định dạng cũ, không ghi model; xóa đệm hoặc dùng --allow-legacy-embed-cache "
                        "nếu chắc chắn nó thuộc đúng model đang chạy")


def _save_embed_cache(path: Path, model: str, vectors: dict) -> None:
    """Gộp với đệm trên đĩa (tiến trình khác có thể đã ghi thêm) rồi thay tệp nguyên tử."""
    import pickle

    with _cache_lock(path):
        if path.exists():
            with open(path, "rb") as fh:
                old = pickle.load(fh)
            if isinstance(old, dict) and set(old) == {"model", "vectors"}:
                if old["model"] != model:
                    raise CacheMismatch(f"đệm {path} thuộc model {old['model']!r}, đang ghi {model!r}")
                vectors = {**old["vectors"], **vectors}
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        with open(tmp, "wb") as fh:
            pickle.dump({"model": model, "vectors": vectors}, fh)
        os.replace(tmp, path)


def _acquire_embed_slots(path: Path, n: int, max_per_minute: int, now: float | None = None) -> float:
    """Lấy `n` lượt embedding trong cửa sổ 60 giây dùng chung mọi tiến trình (tệp + khóa).

    Trả về 0 nếu đã lấy được; ngược lại trả về số giây cần chờ trước khi thử lại.
    """
    with _file_lock(path.with_suffix(".lock")):
        t = time.time() if now is None else now
        stamps = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        stamps = [s for s in stamps if t - s <= 60]
        if len(stamps) + n <= max_per_minute:
            stamps += [t] * n
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(stamps), encoding="utf-8")
            return 0.0
        drop = len(stamps) + n - max_per_minute  # số mốc cũ nhất phải hết hạn
        return max(1.0, 60 - (t - stamps[min(drop, len(stamps)) - 1]) + 0.5)


_LIBRARIES = ("langchain-google-genai", "google-genai", "langchain-core", "langchain-text-splitters",
              "qdrant-client", "markitdown", "pdfplumber", "pymupdf", "pydantic-settings")


def _library_versions() -> dict:
    """Phiên bản đã cài của các thư viện runner can thiệp hoặc phụ thuộc; None nếu chưa cài."""
    from importlib import metadata

    out = {}
    for name in _LIBRARIES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


class _CountedQueryClient:
    """Bọc client embedding để mỗi lần thử `embed_query` (mã gốc thử lại tối đa 3 lần) đều qua `before`."""

    def __init__(self, inner, before) -> None:
        self._inner, self._before = inner, before

    def embed_query(self, text):
        self._before(1)
        return self._inner.embed_query(text)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _throttle_embeddings(cache_path: Path, model_getter, rate_path: Path, allow_legacy_cache: bool = False,
                         max_per_minute: int = 80, slice_size: int = 40, day_cap: int = 950) -> None:
    """Điều tiết và lưu đệm lời gọi embedding để không vượt hạn mức miễn phí (100 lượt/phút).

    Chỉ thay cách gọi, không đổi kết quả: embedding của cùng một văn bản là xác định, nên
    văn bản đã gọi được dùng lại (tiêu đề chunk lặp lại nhiều lần trong bước xếp hạng lại).
    Đệm gắn với model embedding (đọc muộn qua `model_getter`, khi engine đã có) và bộ giới hạn tốc độ
    dùng chung mọi tiến trình qua `rate_path`.
    """
    from legacy.rag.embeddings import gemini as g

    cls = g.GeminiEmbeddingService
    orig_docs, orig_query = cls.embed_documents, cls.embed_query
    state: dict = {}

    def cache() -> dict:
        if "vectors" not in state:
            state["model"] = model_getter()
            state["vectors"] = _load_embed_cache(cache_path, state["model"], allow_legacy_cache)
            print(f"[embed] đệm trên đĩa: {len(state['vectors'])} văn bản ({state['model']})", flush=True)
        return state["vectors"]

    def wait(n: int) -> None:
        while True:
            delay = _acquire_embed_slots(rate_path, n, max_per_minute)
            if delay <= 0:
                break
            time.sleep(delay)
        _spend_budget(rate_path.with_name("run_b2_embed_day.json"), day_cap, state["model"], n, "embedding")

    def embed_documents(self, texts):
        vectors = cache()
        missing = list(dict.fromkeys(t for t in texts if t not in vectors))
        for i in range(0, len(missing), slice_size):
            part = missing[i : i + slice_size]
            wait(len(part))
            vecs = _call_once(orig_docs, self, part)
            vectors.update(zip(part, vecs))
            _save_embed_cache(cache_path, state["model"], vectors)
        return [vectors[t] for t in texts]

    def embed_query(self, text):
        cache()  # kiểm tra đệm khớp model trước khi gọi API
        if not isinstance(self.client, _CountedQueryClient):
            self.client = _CountedQueryClient(self.client, wait)
        return orig_query(self, text)  # lượt được trừ trong client, theo từng lần thử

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
    for stream in (sys.stdout, sys.stderr):  # console Windows mặc định cp1252 không in được tiếng Việt
        if (stream.encoding or "").lower() != "utf-8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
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
    ap.add_argument("--embed-budget", type=int, default=950,
                    help="số lượt embedding tối đa mỗi (model, ngày hạn mức) (hạn mức thật là 1000)")
    ap.add_argument("--allow-no-manifest", action="store_true",
                    help="cho chạy tiếp trên tệp kết quả cũ chưa có manifest")
    ap.add_argument("--embed-cache", required=True, help="tệp pickle lưu embedding đã gọi (dùng lại khi chạy tiếp); "
                    "gắn với model embedding, khác model thì dừng (mã thoát 6)")
    ap.add_argument("--allow-legacy-embed-cache", action="store_true",
                    help="cho dùng đệm cũ không ghi model (chỉ khi chắc chắn thuộc đúng model đang chạy)")
    args = ap.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        print("Thiếu biến môi trường GEMINI_API_KEY (script không đọc .env)", file=sys.stderr)
        return 1
    if _base_digest(Path(args.base_dir)) != BASE_DIGEST:
        print(f"[mã gốc] {args.base_dir}/legacy không khớp commit {BASE_COMMIT}; xuất lại bằng git archive",
              file=sys.stderr)
        return 9
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = out.with_suffix(".lock")
    try:
        lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print(f"Đã có phiên chạy khác hoặc phiên trước chưa dọn khóa: {lock}. Kiểm tra không còn tiến trình "
              "run_b2.py rồi xóa khóa.", file=sys.stderr)
        return 1
    release = _lock_releaser(lock_fd, lock)
    try:
        return _run(args, api_key, out, release)
    finally:
        release()


def _lock_releaser(fd: int, path: Path):
    """Hàm đóng và xóa khóa kết quả, gọi nhiều lần vẫn an toàn (Windows không xóa được file đang mở)."""
    done = []

    def release() -> None:
        if not done:
            done.append(True)
            os.close(fd)
            path.unlink(missing_ok=True)

    return release


def _watchdog_kill(qid: str, seconds: float, release, exit_fn=os._exit) -> None:
    """`os._exit` không chạy khối `finally`, nên khóa phải được gỡ trước."""
    print(f"[canh giờ] {qid} quá {seconds:.0f}s: kết thúc tiến trình", flush=True)
    try:
        release()
    finally:
        exit_fn(4)


def _run(args, api_key: str, out: Path, release=lambda: None) -> int:
    sys.path.insert(0, args.base_dir)
    _install_settings_stub(api_key)

    from qdrant_client import QdrantClient

    from legacy.rag.pipeline import MarketingRAGEngine

    engine = None  # gán bên dưới; đệm embedding đọc model từ engine ở lần gọi đầu tiên
    _throttle_embeddings(Path(args.embed_cache), lambda: engine.settings.GEMINI_EMBEDDING_MODEL,
                         Path(args.budget_file).with_name("run_b2_embed_rate.json"),
                         allow_legacy_cache=args.allow_legacy_embed_cache,
                         day_cap=args.embed_budget)

    engine = MarketingRAGEngine(qdrant_client=QdrantClient(":memory:"))
    cur: dict = {"qid": None}
    calls_log = out.with_suffix(".calls.jsonl")
    engine.generator.llm = _make_llm(engine.settings, api_key, calls_log, cur, timeout=args.timeout)

    questions = []
    gold_hash = hashlib.sha256()
    for split in ("dev", "test"):
        gold_path = Path(args.gold_dir) / f"gold_{split}.jsonl"
        gold_hash.update(gold_path.read_bytes())
        with open(gold_path, encoding="utf-8") as f:
            questions += [json.loads(line) | {"split": split} for line in f if line.strip()]
    questions.sort(key=lambda x: x["id"])
    all_questions = list(questions)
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
        "runner_sha256": _sha256(Path(__file__)), "base_commit": BASE_COMMIT, "base_digest": BASE_DIGEST,
        "libraries": _library_versions(), "python": sys.version.split()[0],
        "argv": sys.argv[1:], "gen_budget": args.gen_budget,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    done: set[str] = set()
    has_results = out.exists() and out.stat().st_size > 0
    top_k = st.DEFAULT_TOP_K
    row_config = {"chat_model": st.GEMINI_CHAT_MODEL, "rrf_k": st.RRF_K, "top_k": top_k, "chunk_size": st.CHUNK_SIZE,
                  "temperature": st.GEMINI_TEMPERATURE, "max_retries": 1, "automatic_continuation": False}
    # Kiểm manifest, đệm embedding và kết quả cũ TRƯỚC khi nạp tài liệu: không tiêu tốn embedding nếu không khớp.
    try:
        _check_manifest(out.with_suffix(".manifest.json"), manifest, has_results, args.allow_no_manifest)
    except ManifestMismatch as exc:
        print(f"[manifest] {exc}", file=sys.stderr)
        return 5
    try:
        _load_embed_cache(Path(args.embed_cache), st.GEMINI_EMBEDDING_MODEL, args.allow_legacy_embed_cache)
    except CacheMismatch as exc:
        print(f"[embed] {exc}", file=sys.stderr)
        return 6
    kept = None
    if out.exists():  # chạy tiếp: giữ các câu đã có câu trả lời hợp lệ, bỏ các dòng lỗi để chạy lại
        try:
            kept = _load_resume_rows(out, all_questions, row_config)
        except ResumeInvalid as exc:
            print(f"[resume] {exc}", file=sys.stderr)
            return 7

    t0 = time.time()
    try:
        result = engine.processor.process_document(file_path=args.pdf, filename=Path(args.pdf).name)
    except CacheMismatch as exc:
        print(f"[embed] {exc}", file=sys.stderr)
        return 6
    except QuotaStop as exc:
        print(f"[hạn mức] {exc}", file=sys.stderr)
        return 3
    print(f"[ingest] status={result.status} chunks={result.chunks_count} msg={result.message} ({time.time() - t0:.0f}s)")
    if not _ingest_ok(result):
        print("[ingest] không thành công hoàn toàn: dừng, không chạy trên index thiếu chunk", file=sys.stderr)
        return 2
    if kept is not None:  # chỉ ghi lại tệp sau khi nạp thành công
        out.write_text("".join(kept), encoding="utf-8")
        done = {json.loads(line)["id"] for line in kept}
    budget_file = Path(args.budget_file)
    watchdog_s = args.timeout + 180  # truy hồi (embedding) + sinh; quá giờ thì kết thúc cả tiến trình

    with open(out, "a", encoding="utf-8", newline="\n") as f:
        for q in questions:
            if q["id"] in done:
                continue
            cur["qid"] = q["id"]
            row = {"id": q["id"], "split": q["split"], "question": q["question"], "system": "B2_original_chunks",
                   "config": row_config}
            start = time.time()

            timer = threading.Timer(watchdog_s, _watchdog_kill, args=(q["id"], watchdog_s, release))
            timer.daemon = True
            timer.start()
            try:
                docs = _call_once(engine.retriever.retrieve, question=q["question"], top_k=top_k)
                t_ret = time.time() - start
                used = _spend_budget(budget_file, args.gen_budget, engine.settings.GEMINI_CHAT_MODEL)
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
    if not args.limit:  # chạy đủ: kiểm lại toàn bộ tệp kết quả (id duy nhất, không rỗng, cùng cấu hình, đủ số câu)
        try:
            final = _load_resume_rows(out, all_questions, row_config)
        except ResumeInvalid as exc:
            print(f"[kiểm cuối] {exc}", file=sys.stderr)
            return 8
        if len(final) != len(all_questions):
            print(f"[kiểm cuối] có {len(final)}/{len(all_questions)} câu", file=sys.stderr)
            return 8
    return 0


if __name__ == "__main__":
    sys.exit(main())
