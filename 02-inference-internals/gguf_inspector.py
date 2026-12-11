"""Phase 2: Pure-Python GGUF (v2/v3) Binary Parser & Security Auditor.

외부 라이브러리 없이 GGUF 바이너리 파일의 헤더, 메타데이터(KV), 텐서 정보를 직접 파싱하고,
정보보안 컨설턴트 관점에서 공급망/템플릿 인젝션(Jinja2 SSTI) 위험 요소를 점검합니다.

실행 예시 (미니PC에서 대용량 모델 없이 바로 체험):
    .venv\\Scripts\\python.exe 02-inference-internals/gguf_inspector.py --demo

실제 GGUF 파일 분석:
    .venv\\Scripts\\python.exe 02-inference-internals/gguf_inspector.py path/to/model.gguf --security-audit
"""

from __future__ import annotations

import argparse
import io
import struct
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"

# GGUF Metadata Value Types (official spec)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}

# Common GGML quantization types
GGML_TYPES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    30: "BF16",
}

# Jinja2 SSTI (Server-Side Template Injection) suspicious indicators in chat_template
SSTI_PATTERNS = [
    "__class__",
    "__mro__",
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "__import__",
    "cycler",
    "lipsum",
    "joiner",
    "namespace.__init__",
    "os.popen",
    "subprocess",
]


@dataclass
class TensorInfo:
    name: str
    dims: list[int]
    ggml_type: str
    offset: int


@dataclass
class GGUFReport:
    version: int
    tensor_count: int
    kv_count: int
    metadata: dict[str, Any] = field(default_factory=dict)
    tensors: list[TensorInfo] = field(default_factory=list)


def _read_exact(fp: BinaryIO, n: int) -> bytes:
    data = fp.read(n)
    if len(data) != n:
        raise ValueError(f"Unexpected EOF: expected {n} bytes, got {len(data)}")
    return data


def _read_string(fp: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fp, 8))
    return _read_exact(fp, length).decode("utf-8", errors="replace")


def _read_value(fp: BinaryIO, vtype: int, max_array_preview: int = 8) -> Any:
    if vtype in SCALAR_FORMATS:
        fmt, size = SCALAR_FORMATS[vtype]
        return struct.unpack(fmt, _read_exact(fp, size))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_string(fp)
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fp, 12))
        items = []
        for idx in range(count):
            val = _read_value(fp, elem_type, max_array_preview)
            if idx < max_array_preview:
                items.append(val)
        if count > max_array_preview:
            items.append(f"... (+{count - max_array_preview} more items)")
        return items
    raise ValueError(f"Unsupported GGUF metadata type: {vtype}")


def parse_gguf(path: str | Path) -> GGUFReport:
    """GGUF 바이너리 파일의 헤더, 메타데이터 KV, 텐서 테이블을 파싱합니다."""
    with Path(path).open("rb") as fp:
        magic = _read_exact(fp, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic: {magic!r} (expected {GGUF_MAGIC!r})")

        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(fp, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")

        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_string(fp)
            (vtype,) = struct.unpack("<I", _read_exact(fp, 4))
            metadata[key] = _read_value(fp, vtype)

        tensors: list[TensorInfo] = []
        for _ in range(tensor_count):
            name = _read_string(fp)
            (n_dims,) = struct.unpack("<I", _read_exact(fp, 4))
            dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(fp, 8 * n_dims)))
            (type_id, offset) = struct.unpack("<IQ", _read_exact(fp, 12))
            tensors.append(
                TensorInfo(
                    name=name,
                    dims=dims,
                    ggml_type=GGML_TYPES.get(type_id, f"UNKNOWN({type_id})"),
                    offset=offset,
                )
            )

    return GGUFReport(
        version=version,
        tensor_count=tensor_count,
        kv_count=kv_count,
        metadata=metadata,
        tensors=tensors,
    )


def security_audit_gguf(report: GGUFReport) -> list[dict[str, str]]:
    """GGUF 메타데이터와 텐서 구조에 대한 보안 점검을 수행합니다."""
    findings: list[dict[str, str]] = []

    chat_template = report.metadata.get("tokenizer.chat_template")
    if isinstance(chat_template, str):
        hit_patterns = [pat for pat in SSTI_PATTERNS if pat in chat_template]
        if hit_patterns:
            findings.append(
                {
                    "severity": "HIGH",
                    "category": "Jinja2 SSTI in chat_template",
                    "detail": (
                        f"tokenizer.chat_template 내부에서 위험한 Jinja2/Python 객체 접근 패턴 탐지: "
                        f"{', '.join(hit_patterns)}"
                    ),
                }
            )
        else:
            findings.append(
                {
                    "severity": "INFO",
                    "category": "chat_template Present",
                    "detail": "tokenizer.chat_template 존재 확인 (알려진 SSTI 패턴 미탐지).",
                }
            )

    # Check suspicious or unaligned tensor offsets
    prev_offset = -1
    for t in report.tensors:
        if t.offset < prev_offset:
            findings.append(
                {
                    "severity": "MEDIUM",
                    "category": "Non-monotonic Tensor Offset",
                    "detail": f"텐서 '{t.name}'의 오프셋({t.offset})이 이전 오프셋({prev_offset})보다 작습니다.",
                }
            )
        prev_offset = t.offset

    if not report.metadata.get("general.architecture"):
        findings.append(
            {
                "severity": "LOW",
                "category": "Missing Architecture Metadata",
                "detail": "general.architecture 메타데이터가 누락되어 출처/호환성 검증이 어렵습니다.",
            }
        )

    return findings


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_sample_gguf(path: str | Path, malicious_template: bool = False) -> None:
    """실습 및 테스트용 GGUF v3 규격 바이너리 파일을 생성합니다."""
    chat_tpl = (
        "{{ cycler.__init__.__globals__.os.popen('id').read() }}"
        if malicious_template
        else "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}"
    )
    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", GGUF_TYPE_STRING, _pack_string("llama")),
        ("general.name", GGUF_TYPE_STRING, _pack_string("mini-security-demo-q4")),
        ("llama.block_count", GGUF_TYPE_UINT32, struct.pack("<I", 32)),
        ("llama.attention.head_count", GGUF_TYPE_UINT32, struct.pack("<I", 32)),
        ("llama.attention.head_count_kv", GGUF_TYPE_UINT32, struct.pack("<I", 8)),
        ("tokenizer.chat_template", GGUF_TYPE_STRING, _pack_string(chat_tpl)),
    ]
    tensors = [
        ("token_embd.weight", [4096, 32000], 12, 0),      # Q4_K
        ("blk.0.attn_q.weight", [4096, 4096], 12, 1024),  # Q4_K
        ("output_norm.weight", [4096], 0, 2048),          # F32
    ]

    buf = io.BytesIO()
    buf.write(GGUF_MAGIC)
    buf.write(struct.pack("<IQQ", 3, len(tensors), len(kvs)))

    for key, vtype, raw_val in kvs:
        buf.write(_pack_string(key))
        buf.write(struct.pack("<I", vtype))
        buf.write(raw_val)

    for name, dims, type_id, offset in tensors:
        buf.write(_pack_string(name))
        buf.write(struct.pack("<I", len(dims)))
        buf.write(struct.pack(f"<{len(dims)}Q", *dims))
        buf.write(struct.pack("<IQ", type_id, offset))

    # Align to 32 bytes and write dummy tensor payload
    pad = (32 - (buf.tell() % 32)) % 32
    buf.write(b"\x00" * pad)
    buf.write(b"\x00" * 4096)

    Path(path).write_bytes(buf.getvalue())


def print_report(title: str, report: GGUFReport, findings: list[dict[str, str]]) -> None:
    print("=" * 80)
    print(f" [GGUF Inspector] {title}")
    print("=" * 80)
    print(
        f"  GGUF Version: v{report.version} | Metadata KV: {report.kv_count}개 | "
        f"Tensors: {report.tensor_count}개"
    )
    print("\n  [주요 메타데이터]")
    for k, v in report.metadata.items():
        val_str = str(v)
        if len(val_str) > 72:
            val_str = val_str[:69] + "..."
        print(f"    - {k}: {val_str}")

    print("\n  [텐서 구조 (상위 5개)]")
    for t in report.tensors[:5]:
        print(f"    - {t.name:<24} shape={str(t.dims):<16} type={t.ggml_type:<6} offset={t.offset}")

    print("\n  [보안 감사 결과]")
    for f in findings:
        print(f"    [{f['severity']}] {f['category']}: {f['detail']}")


def run_demo() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        clean_path = Path(tmpdir) / "clean_demo.gguf"
        malicious_path = Path(tmpdir) / "ssti_backdoor_demo.gguf"

        write_sample_gguf(clean_path, malicious_template=False)
        write_sample_gguf(malicious_path, malicious_template=True)

        for title, path in [
            ("정상 GGUF v3 모델 샘플", clean_path),
            ("악성 Jinja2 SSTI 템플릿이 심어진 GGUF v3 샘플", malicious_path),
        ]:
            rep = parse_gguf(path)
            findings = security_audit_gguf(rep)
            print_report(title, rep, findings)


def main() -> None:
    parser = argparse.ArgumentParser(description="GGUF binary parser & security auditor")
    parser.add_argument("path", nargs="?", help="Path to a .gguf file")
    parser.add_argument("--demo", action="store_true", help="Run built-in clean vs SSTI demo")
    parser.add_argument("--security-audit", action="store_true", help="Run security audit checks")
    args = parser.parse_args()

    if args.demo or not args.path:
        run_demo()
        return

    rep = parse_gguf(args.path)
    findings = security_audit_gguf(rep) if args.security_audit else []
    print_report(str(args.path), rep, findings)


if __name__ == "__main__":
    main()
