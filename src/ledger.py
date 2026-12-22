"""Append-only, hash-chained pre-draw prediction ledger.

Locks are immutable PREDICTION_LOCK events; outcomes are separate
DRAW_RESOLUTION events. Each lock stores its complete forecast PMF and source
snapshot so different models cannot inherit one another's evaluation.
"""
from __future__ import annotations

import base64
import copy
import fcntl
import hashlib
import json
import os
import time
import uuid
import zlib
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterator

from .model import DrawEvaluation, ForecastResult, ModelConfig, UNIFORM_BITS_4D, evaluate_draw_with_forecast
from .parser import DEFAULT_DATA_PATH, file_sha256, load_records, validate_result

DEFAULT_LEDGER_PATH = DEFAULT_DATA_PATH.parent / "prediction_ledger.jsonl"
GENESIS_HASH = "0" * 64
LEDGER_SCHEMA_VERSION = 2


def _canonical(record: dict[str, Any]) -> bytes:
    payload = {key: value for key, value in record.items() if key != "entry_hash"}
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _record_hash(record: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(record)).hexdigest()


def _pack(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def _unpack(value: str) -> Any:
    return json.loads(zlib.decompress(base64.b64decode(value.encode("ascii"))).decode("utf-8"))


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@contextmanager
def _exclusive(path: Path, timeout: float = 30.0) -> Iterator[None]:
    """Atomic sibling lock prevents concurrent read/append loss between processes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    deadline = time.monotonic() + timeout
    fd: int | None = None
    while fd is None:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Ledger sedang dipakai proses lain: {lock_path}")
            try:
                st = lock_path.stat()
                if time.time() - st.st_mtime > 300:
                    raw_pid = lock_path.read_text(encoding="ascii", errors="ignore").strip()
                    owner_pid = int(raw_pid) if raw_pid.isdigit() else 0
                    if not _pid_is_alive(owner_pid):
                        # Recheck inode just before unlinking stale dead-owner lock.
                        if lock_path.stat().st_ino == st.st_ino:
                            lock_path.unlink()
                            continue
            except FileNotFoundError:
                continue
            time.sleep(0.05)
    try:
        yield
    finally:
        os.close(fd)
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def _read_shared(path: Path) -> list[dict[str, Any]]:
    """Read and verify ledger without creating any lock file or directory."""
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
        try:
            text = handle.read()
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return _parse_and_verify_text(text)


def _parse_and_verify_text(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            event = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Ledger korup pada baris {line_no}: JSON tidak valid.") from exc
        if not isinstance(event, dict):
            raise ValueError(f"Ledger korup pada baris {line_no}: event harus berupa objek.")
        event.setdefault("record_type", "LEGACY_LOCK")
        events.append(event)
    _verify_events(events)
    return events


def _read_unlocked(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return _parse_and_verify_text(path.read_text(encoding="utf-8"))


def _verify_events(events: list[dict[str, Any]]) -> None:
    previous = GENESIS_HASH
    for line_no, event in enumerate(events, start=1):
        kind = event.get("record_type")
        if kind == "LEGACY_LOCK":
            # Legacy documents remain readable but cannot silently gain trust.
            previous = _record_hash(event)
            continue
        if kind not in ("PREDICTION_LOCK", "DRAW_RESOLUTION"):
            raise ValueError(f"Jenis event ledger tidak dikenal pada baris {line_no}: {kind!r}")
        if event.get("prev_hash") != previous:
            raise ValueError(f"Rantai hash putus pada baris {line_no}: prev_hash tidak cocok.")
        stored = event.get("entry_hash")
        if stored != _record_hash(event):
            raise ValueError(f"Integritas event berubah pada baris {line_no}: entry_hash tidak cocok.")
        previous = str(stored)


def _append_unlocked(path: Path, records: list[dict[str, Any]], previous_hash: str) -> None:
    if not records:
        return
    previous = previous_hash
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            for record in records:
                record["prev_hash"] = previous
                record["entry_hash"] = _record_hash(record)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                previous = str(record["entry_hash"])
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _materialize(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for event in events:
        kind = event["record_type"]
        if kind in ("PREDICTION_LOCK", "LEGACY_LOCK"):
            entry = copy.deepcopy(event)
            by_id[str(entry["id"])] = entry
            entries.append(entry)
            continue
        lock_id = str(event.get("lock_id"))
        if lock_id not in by_id:
            raise ValueError(f"Resolution merujuk lock yang tidak ada: {lock_id}")
        target = by_id[lock_id]
        if target.get("status") != "PENDING":
            raise ValueError(f"Lock diselesaikan lebih dari sekali: {lock_id}")
        target.update(copy.deepcopy(event["resolution"]))
        target["resolution_hash"] = event["entry_hash"]
    return entries


def verify_ledger_chain_detail(path: Path = DEFAULT_LEDGER_PATH) -> dict[str, Any]:
    """Verifikasi JSON, urutan prev_hash, dan hash setiap event tanpa menulis file apapun."""
    exists = path.exists()
    if not exists:
        return {"valid": True, "exists": False, "events": 0, "error": None}
    try:
        events = _read_shared(path)
        _materialize(events)
        return {"valid": True, "exists": True, "events": len(events), "error": None}
    except (OSError, ValueError, TimeoutError) as exc:
        return {"valid": False, "exists": True, "events": 0, "error": str(exc)}


def verify_ledger_chain(path: Path = DEFAULT_LEDGER_PATH) -> bool:
    """Verifikasi JSON, urutan prev_hash, dan hash setiap event tanpa mengubah file."""
    return bool(verify_ledger_chain_detail(path)["valid"])


def _public_entry(entry: dict[str, Any]) -> dict[str, Any]:
    return {key: copy.deepcopy(value) for key, value in entry.items() if key not in ("forecast_snapshot", "dataset_snapshot")}


def load_ledger(path: Path = DEFAULT_LEDGER_PATH) -> list[dict[str, Any]]:
    """Replay events into immutable locks plus their resolutions without creating side-effect files."""
    if not path.exists():
        return []
    return [_public_entry(entry) for entry in _materialize(_read_shared(path))]


def _lock_key(entry: dict[str, Any]) -> tuple[Any, str]:
    return entry.get("target_periode"), str(entry.get("forecast_hash", ""))


def lock_prediction(
    forecast: ForecastResult,
    data_path: Path = DEFAULT_DATA_PATH,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    model_mode: str = "bma",
    expert_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Atomically append one unique lock with full PMF and exact source snapshot."""
    if not data_path.exists():
        raise ValueError(f"Dataset untuk penguncian prediksi tidak ditemukan: {data_path}")
    data_bytes = data_path.read_bytes()
    data_hash = hashlib.sha256(data_bytes).hexdigest()
    snapshot = _pack(asdict(forecast))
    forecast_hash = hashlib.sha256(snapshot.encode("ascii")).hexdigest()
    now_local = datetime.now().astimezone().isoformat(timespec="microseconds")
    now_utc = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    entry: dict[str, Any] = {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "record_type": "PREDICTION_LOCK",
        "id": f"P{forecast.next_periode}-{uuid.uuid4().hex[:16]}",
        "created_at_local": now_local,
        "created_at_utc": now_utc,
        "target_periode": forecast.next_periode,
        "target_pasaran": f"GWIN - {forecast.next_periode}",
        "basis_n_records": forecast.n_train,
        "basis_last_periode": forecast.last_periode,
        "data_sha256": data_hash,
        "dataset_snapshot": _pack(data_bytes.decode("utf-8")),
        "forecast_snapshot": snapshot,
        "forecast_hash": forecast_hash,
        "model_mode": model_mode,
        "model_name": forecast.config.name,
        "entropy_bits": round(forecast.entropy_bits, 4),
        "effective_space": round(forecast.effective_space, 1),
        "expert_weights": {key: round(value, 4) for key, value in (expert_weights or {}).items()},
        "top_pos_3": [[digit for digit, _, _ in ranked[:3]] for ranked in forecast.ranked_digits_per_pos()],
        "top_2d_tail_10": [text for text, _, _ in forecast.top_2d("tail", 10)],
        "top_4d_all_10": [text for text, _, _, _ in forecast.top_4d(10)],
        "top_4d_abcd_10": [text for text, _, _, _ in forecast.top_4d(10, predicate=lambda a, b, c, d: len({a, b, c, d}) == 4)],
        "status": "PENDING",
        "actual_result": None,
        "resolved_at": None,
        "actual_rank_4d": None,
        "actual_surprise_bits": None,
        "delta_bits_vs_uniform": None,
        "hits_pos_top3": None,
        "hit_2d_tail_10": None,
    }
    with _exclusive(ledger_path):
        events = _read_unlocked(ledger_path)
        existing = _materialize(events)
        key = (forecast.next_periode, forecast_hash)
        if any(_lock_key(existing_entry) == key for existing_entry in existing):
            raise ValueError("Prediksi identik untuk target/model/dataset ini sudah dikunci; lock duplikat ditolak.")
        previous = str(events[-1].get("entry_hash") or _record_hash(events[-1])) if events else GENESIS_HASH
        _append_unlocked(ledger_path, [entry], previous)
        return _public_entry(entry)


def _decode_forecast(entry: dict[str, Any]) -> ForecastResult:
    schema_v = entry.get("schema_version")
    if schema_v is not None and (not isinstance(schema_v, int) or schema_v > LEDGER_SCHEMA_VERSION):
        raise ValueError(f"Versi skema ledger tidak didukung: {schema_v!r}")
    data = _unpack(str(entry["forecast_snapshot"]))
    data["config"] = ModelConfig(**data["config"])
    return ForecastResult(**data)


def _history_from_lock(entry: dict[str, Any], tempdir: str) -> list[Any]:
    dataset_hash = str(entry["data_sha256"])
    cache_key = str(Path(tempdir) / f"{dataset_hash}.md")
    if not Path(cache_key).exists():
        source = _unpack(str(entry["dataset_snapshot"]))
        Path(cache_key).write_text(source, encoding="utf-8")
    if file_sha256(Path(cache_key)) != dataset_hash:
        raise ValueError("Snapshot dataset lock gagal verifikasi SHA-256.")
    return load_records(Path(cache_key))


def resolve_ledger_for_target(
    target_periode: int,
    actual_result: str,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> int:
    """Append resolutions for pending locks targeting `target_periode`, scored against each lock's own PMF."""
    if not ledger_path.exists():
        return 0
    clean_result = validate_result(actual_result)
    resolution_events: list[dict[str, Any]] = []
    now_local = datetime.now().astimezone().isoformat(timespec="microseconds")
    now_utc = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    with _exclusive(ledger_path), TemporaryDirectory(prefix="algoritma-ledger-resolve-") as tempdir:
        events = _read_unlocked(ledger_path)
        entries = _materialize(events)
        history_cache: dict[str, list[Any]] = {}
        for entry in entries:
            if entry.get("status") != "PENDING" or entry.get("target_periode") != target_periode:
                continue
            if not entry.get("forecast_snapshot"):
                resolution_events.append({
                    "schema_version": LEDGER_SCHEMA_VERSION,
                    "record_type": "DRAW_RESOLUTION",
                    "id": f"R-{uuid.uuid4().hex}", "lock_id": entry["id"],
                    "resolved_at": now_local, "resolved_at_utc": now_utc,
                    "resolution": {
                        "status": "LEGACY_UNSCORABLE", "actual_result": clean_result,
                        "resolved_at": now_local,
                        "integrity_warning": "Lock lama tidak menyimpan PMF; tidak dinilai memakai forecast lain.",
                    },
                })
                continue
            data_hash = str(entry["data_sha256"])
            if data_hash not in history_cache:
                history_cache[data_hash] = _history_from_lock(entry, tempdir)
            locked_forecast = _decode_forecast(entry)
            ev = evaluate_draw_with_forecast(history_cache[data_hash], locked_forecast, clean_result)
            top_pos_3 = entry.get("top_pos_3") or []
            digits = [int(char) for char in clean_result]
            resolution_events.append({
                "schema_version": LEDGER_SCHEMA_VERSION,
                "record_type": "DRAW_RESOLUTION",
                "id": f"R-{uuid.uuid4().hex}",
                "lock_id": entry["id"],
                "resolved_at": now_local,
                "resolved_at_utc": now_utc,
                "resolution": {
                    "status": "RESOLVED",
                    "actual_result": clean_result,
                    "resolved_at": now_local,
                    "actual_rank_4d": ev.rank_4d,
                    "actual_surprise_bits": round(ev.surprise_bits, 4),
                    "delta_bits_vs_uniform": round(ev.delta_bits_vs_uniform, 4),
                    "hits_pos_top3": sum(1 for pos in range(4) if len(top_pos_3) == 4 and digits[pos] in top_pos_3[pos]),
                    "hit_2d_tail_10": clean_result[2:] in (entry.get("top_2d_tail_10") or []),
                },
            })
        previous = str(events[-1].get("entry_hash") or _record_hash(events[-1])) if events else GENESIS_HASH
        _append_unlocked(ledger_path, resolution_events, previous)
    return len(resolution_events)


def resolve_ledger_for_draw(
    evaluation: DrawEvaluation,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> int:
    """Append resolutions scored against each lock's own PMF, never the supplied model's PMF."""
    return resolve_ledger_for_target(evaluation.target_periode, evaluation.result, ledger_path=ledger_path)


def summarize_ledger(ledger_path: Path = DEFAULT_LEDGER_PATH) -> dict[str, Any]:
    """Summarize materialized events without exposing large embedded snapshots."""
    entries = load_ledger(ledger_path)
    resolved = [entry for entry in entries if entry.get("status") == "RESOLVED" and entry.get("delta_bits_vs_uniform") is not None]
    pending = [entry for entry in entries if entry.get("status") == "PENDING"]
    unscorable = [entry for entry in entries if entry.get("status") == "LEGACY_UNSCORABLE"]
    count = len(resolved)
    cumulative = sum(float(entry["delta_bits_vs_uniform"]) for entry in resolved)
    average = cumulative / count if count else 0.0
    wins = sum(1 for entry in resolved if float(entry["delta_bits_vs_uniform"]) > 0)
    return {
        "total_entries": len(entries),
        "pending_count": len(pending),
        "resolved_count": count,
        "legacy_unscorable_count": len(unscorable),
        "wins_vs_uniform": wins,
        "cumulative_gain_bits": round(cumulative, 4),
        "avg_gain_bits": round(average, 4),
        "uniform_bits": round(UNIFORM_BITS_4D, 4),
        "chain_valid": True,
        "ledger_error": None,
        "gain_scope": "per locked model prediction; not a per-unique-draw portfolio",
        "entries": list(reversed(entries)),
    }
