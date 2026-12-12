"""Build a publication-grade, mobile-friendly eBook PDF from course/*.md.

Usage:
    .venv\\Scripts\\python.exe course/build_ebook_pdf.py

Requires:
    - Python `markdown` package (installed in .venv)
    - Google Chrome or Microsoft Edge (headless PDF rendering)
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import markdown

COURSE_DIR = Path(__file__).resolve().parent
TIMESTAMP = datetime.now().strftime("%y%m%d_%H%M")
OUTPUT_PDF = COURSE_DIR / f"로컬LLM_내부해부와_모의해킹_실전가이드_{TIMESTAMP}.pdf"

CHAPTER_FILES = [
    ("01_llm_pipeline_and_tokenizer.md", "Chapter 1", "'현재 시간 알려줘'를 입력했을 때 벌어지는 일과 토크나이저"),
    ("02_transformer_and_sampling.md", "Chapter 2", "Transformer 내부 동작과 프롬프트 인젝션 · Temperature"),
    ("03_gguf_and_kv_cache_security.md", "Chapter 3", "16GB GPU 위의 GGUF 모델 파일과 KV Cache 메모리 고갈"),
    ("04_qlora_poisoning_and_logit_audit.md", "Chapter 4", "QLoRA 파인튜닝 백도어와 로짓 엔트로피 기반 진단"),
    ("05_pentest_playbook_and_checklist.md", "Chapter 5", "실무 로컬 LLM 모의해킹 체크리스트와 보고서 작성 예시"),
]

# Crisp offline vector SVG diagrams replacing mermaid blocks in each chapter
MERMAID_SVGS = [
    # Ch 1: 5-step pipeline
    """<div class="diagram-box"><svg viewBox="0 0 760 155" xmlns="http://www.w3.org/2000/svg" width="100%">
  <defs><marker id="arr1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/></marker></defs>
  <rect x="6" y="20" width="124" height="72" rx="10" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.8"/>
  <text x="68" y="47" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e3a8a">사용자 입력</text>
  <text x="68" y="66" text-anchor="middle" font-size="10.5" fill="#334155">"현재 시간 알려줘"</text>
  <line x1="130" y1="56" x2="154" y2="56" stroke="#2563eb" stroke-width="2" marker-end="url(#arr1)"/>

  <rect x="158" y="20" width="132" height="72" rx="10" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.8"/>
  <text x="224" y="44" text-anchor="middle" font-size="11.5" font-weight="700" fill="#14532d">1. 토크나이저</text>
  <text x="224" y="62" text-anchor="middle" font-size="10" fill="#334155">숫자 배열 변환</text>
  <text x="224" y="78" text-anchor="middle" font-size="9.5" fill="#15803d">[264, 512, 881]</text>
  <line x1="290" y1="56" x2="314" y2="56" stroke="#2563eb" stroke-width="2" marker-end="url(#arr1)"/>

  <rect x="318" y="20" width="136" height="72" rx="10" fill="#fef3c7" stroke="#d97706" stroke-width="1.8"/>
  <text x="386" y="44" text-anchor="middle" font-size="11.5" font-weight="700" fill="#78350f">2. Transformer</text>
  <text x="386" y="62" text-anchor="middle" font-size="10" fill="#334155">문맥 계산 &amp; 다음 단어</text>
  <text x="386" y="78" text-anchor="middle" font-size="9.5" fill="#b45309">점수표(Logit) 출력</text>
  <line x1="454" y1="56" x2="478" y2="56" stroke="#2563eb" stroke-width="2" marker-end="url(#arr1)"/>

  <rect x="482" y="20" width="124" height="72" rx="10" fill="#fae8ff" stroke="#a21caf" stroke-width="1.8"/>
  <text x="544" y="44" text-anchor="middle" font-size="11.5" font-weight="700" fill="#701a75">3. 샘플링</text>
  <text x="544" y="62" text-anchor="middle" font-size="10" fill="#334155">확률 기반 1개 선택</text>
  <text x="544" y="78" text-anchor="middle" font-size="9.5" fill="#86198f">(Temperature)</text>
  <line x1="606" y1="56" x2="630" y2="56" stroke="#2563eb" stroke-width="2" marker-end="url(#arr1)"/>

  <rect x="634" y="20" width="120" height="72" rx="10" fill="#fee2e2" stroke="#dc2626" stroke-width="1.8"/>
  <text x="694" y="44" text-anchor="middle" font-size="11.5" font-weight="700" fill="#7f1d1d">4. 출력 &amp; 반복</text>
  <text x="694" y="62" text-anchor="middle" font-size="10" fill="#334155">한 토큰씩 이어붙여</text>
  <text x="694" y="78" text-anchor="middle" font-size="9.5" fill="#b91c1c">최종 답변 완성</text>

  <path d="M 694 92 L 694 128 L 386 128 L 386 96" fill="none" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5,4" marker-end="url(#arr1)"/>
  <text x="540" y="144" text-anchor="middle" font-size="10" fill="#475569">종료 토큰(EOS)이 나올 때까지 Autoregressive 반복</text>
</svg></div>""",
    # Ch 2: Transformer tensor flow
    """<div class="diagram-box"><svg viewBox="0 0 720 265" xmlns="http://www.w3.org/2000/svg" width="100%">
  <defs><marker id="arr2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#3b82f6"/></marker></defs>
  <rect x="110" y="8" width="500" height="36" rx="8" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.6"/>
  <text x="360" y="30" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e3a8a">[1] 입력 토큰 ID  |  Shape: (1, 13)  (숫자 13개)</text>
  <line x1="360" y1="44" x2="360" y2="62" stroke="#3b82f6" stroke-width="2" marker-end="url(#arr2)"/>

  <rect x="110" y="65" width="500" height="36" rx="8" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.6"/>
  <text x="360" y="87" text-anchor="middle" font-size="11.5" font-weight="700" fill="#14532d">[2] Token Embedding  |  Shape: (1, 13, 64)  (64차원 의미 벡터)</text>
  <line x1="360" y1="101" x2="360" y2="119" stroke="#3b82f6" stroke-width="2" marker-end="url(#arr2)"/>

  <rect x="110" y="122" width="500" height="44" rx="8" fill="#fef3c7" stroke="#d97706" stroke-width="1.8"/>
  <text x="360" y="141" text-anchor="middle" font-size="11.5" font-weight="700" fill="#78350f">[3] Transformer Block x N  (Shape 유지: (1, 13, 64))</text>
  <text x="360" y="157" text-anchor="middle" font-size="10.5" fill="#92400e">RMSNorm  ->  GQA (RoPE + Causal Mask)  ->  SwiGLU</text>
  <line x1="360" y1="166" x2="360" y2="184" stroke="#3b82f6" stroke-width="2" marker-end="url(#arr2)"/>

  <rect x="110" y="187" width="500" height="36" rx="8" fill="#fae8ff" stroke="#a21caf" stroke-width="1.6"/>
  <text x="360" y="209" text-anchor="middle" font-size="11.5" font-weight="700" fill="#701a75">[4] LM Head  |  Shape: (1, 13, 340)  (어휘 340개별 점수표 Logit)</text>
  <line x1="360" y1="223" x2="360" y2="236" stroke="#3b82f6" stroke-width="2" marker-end="url(#arr2)"/>

  <text x="360" y="255" text-anchor="middle" font-size="11" font-weight="700" fill="#dc2626">[5] Softmax + Temperature 적용 -> 다음 토큰 1개 확률 선택</text>
</svg></div>""",
    # Ch 3: GGUF binary layout
    """<div class="diagram-box"><svg viewBox="0 0 760 110" xmlns="http://www.w3.org/2000/svg" width="100%">
  <defs><marker id="arr3" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/></marker></defs>
  <rect x="8" y="16" width="155" height="76" rx="9" fill="#eff6ff" stroke="#2563eb" stroke-width="1.8"/>
  <text x="85" y="40" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e3a8a">1. Header (24B)</text>
  <text x="85" y="58" text-anchor="middle" font-size="10" fill="#334155">Magic: "GGUF"</text>
  <text x="85" y="74" text-anchor="middle" font-size="10" fill="#334155">Version / Counts</text>
  <line x1="163" y1="54" x2="188" y2="54" stroke="#475569" stroke-width="2" marker-end="url(#arr3)"/>

  <rect x="192" y="16" width="185" height="76" rx="9" fill="#fef2f2" stroke="#dc2626" stroke-width="2.2"/>
  <text x="284" y="40" text-anchor="middle" font-size="11.5" font-weight="700" fill="#991b1b">2. Metadata KV Pairs</text>
  <text x="284" y="58" text-anchor="middle" font-size="10" fill="#334155">아키텍처 / 토크나이저</text>
  <text x="284" y="74" text-anchor="middle" font-size="10" font-weight="700" fill="#dc2626">chat_template (Jinja2 SSTI)</text>
  <line x1="377" y1="54" x2="402" y2="54" stroke="#475569" stroke-width="2" marker-end="url(#arr3)"/>

  <rect x="406" y="16" width="165" height="76" rx="9" fill="#fefce8" stroke="#ca8a04" stroke-width="1.8"/>
  <text x="488" y="40" text-anchor="middle" font-size="11.5" font-weight="700" fill="#854d0e">3. Tensor Info Table</text>
  <text x="488" y="58" text-anchor="middle" font-size="10" fill="#334155">이름, Shape, Offset</text>
  <text x="488" y="74" text-anchor="middle" font-size="10" fill="#334155">양자화 타입 (Q4_K 등)</text>
  <line x1="571" y1="54" x2="596" y2="54" stroke="#475569" stroke-width="2" marker-end="url(#arr3)"/>

  <rect x="600" y="16" width="152" height="76" rx="9" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.8"/>
  <text x="676" y="44" text-anchor="middle" font-size="11.5" font-weight="700" fill="#14532d">4. Tensor Data</text>
  <text x="676" y="64" text-anchor="middle" font-size="10" fill="#334155">실제 압축된</text>
  <text x="676" y="79" text-anchor="middle" font-size="10" fill="#334155">가중치 바이너리</text>
</svg></div>""",
    # Ch 4: QLoRA architecture
    """<div class="diagram-box"><svg viewBox="0 0 740 148" xmlns="http://www.w3.org/2000/svg" width="100%">
  <defs><marker id="arr4" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/></marker></defs>
  <rect x="10" y="50" width="90" height="48" rx="8" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.8"/>
  <text x="55" y="78" text-anchor="middle" font-size="12" font-weight="700" fill="#1e3a8a">입력 x</text>

  <path d="M 100 66 L 148 38" fill="none" stroke="#2563eb" stroke-width="1.8" marker-end="url(#arr4)"/>
  <path d="M 100 82 L 148 108" fill="none" stroke="#2563eb" stroke-width="1.8" marker-end="url(#arr4)"/>

  <rect x="152" y="12" width="320" height="50" rx="8" fill="#f1f5f9" stroke="#64748b" stroke-width="1.8"/>
  <text x="312" y="34" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">본체 가중치 W (4-bit NF4 압축 &amp; 동결)</text>
  <text x="312" y="51" text-anchor="middle" font-size="10" fill="#475569">학습하지 않음 -> VRAM 극소화</text>

  <rect x="152" y="86" width="145" height="48" rx="8" fill="#fef3c7" stroke="#d97706" stroke-width="1.8"/>
  <text x="224" y="107" text-anchor="middle" font-size="11" font-weight="700" fill="#92400e">LoRA A (dim -> 16)</text>
  <text x="224" y="123" text-anchor="middle" font-size="9.5" fill="#b45309">학습 대상 (0.5%)</text>
  <line x1="297" y1="110" x2="323" y2="110" stroke="#d97706" stroke-width="1.8" marker-end="url(#arr4)"/>

  <rect x="327" y="86" width="145" height="48" rx="8" fill="#fef3c7" stroke="#d97706" stroke-width="1.8"/>
  <text x="399" y="107" text-anchor="middle" font-size="11" font-weight="700" fill="#92400e">LoRA B (16 -> dim)</text>
  <text x="399" y="123" text-anchor="middle" font-size="9.5" fill="#b45309">학습 대상 (0.5%)</text>

  <path d="M 472 38 L 526 66" fill="none" stroke="#2563eb" stroke-width="1.8" marker-end="url(#arr4)"/>
  <path d="M 472 110 L 526 82" fill="none" stroke="#2563eb" stroke-width="1.8" marker-end="url(#arr4)"/>

  <circle cx="545" cy="74" r="18" fill="#dbeafe" stroke="#2563eb" stroke-width="1.8"/>
  <text x="545" y="79" text-anchor="middle" font-size="16" font-weight="700" fill="#1e3a8a">+</text>
  <line x1="563" y1="74" x2="588" y2="74" stroke="#2563eb" stroke-width="1.8" marker-end="url(#arr4)"/>

  <rect x="592" y="42" width="138" height="64" rx="8" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.8"/>
  <text x="661" y="66" text-anchor="middle" font-size="11.5" font-weight="700" fill="#14532d">출력 y</text>
  <text x="661" y="83" text-anchor="middle" font-size="9.5" fill="#166534">학습 후 하나로 병합</text>
  <text x="661" y="96" text-anchor="middle" font-size="9" fill="#166534">(추론 지연 0ms)</text>
</svg></div>""",
]


def find_browser() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    raise RuntimeError("Chrome or Edge executable not found for headless PDF rendering.")


def preprocess_markdown(md_text: str, svg_iter: list[str]) -> str:
    """Convert Mermaid blocks, GFM alerts, math blocks, and footer nav links for clean PDF."""
    # Remove bottom navigation links like `[<- 이전 장](...) | [목차](...)`
    md_text = re.sub(r"\n---\n+\[←.*$", "", md_text, flags=re.DOTALL)

    # Replace ```mermaid ... ``` blocks with crisp inline SVG
    def _replace_mermaid(_match: re.Match[str]) -> str:
        if svg_iter:
            return "\n" + svg_iter.pop(0) + "\n"
        return ""

    md_text = re.sub(r"```mermaid\s*\n.*?\n```", _replace_mermaid, md_text, flags=re.DOTALL)

    # Replace display LaTeX formula with styled formula block
    md_text = re.sub(
        r"\$\$(.*?)\$\$",
        lambda m: (
            '\n<div class="formula-box">'
            "<strong>KV Cache Bytes</strong> = 2 &times; n<sub>layers</sub> &times; "
            "n<sub>kv_heads</sub> &times; d<sub>head</sub> &times; L<sub>ctx</sub> &times; "
            "B &times; bytes_per_elem</div>\n"
        ),
        md_text,
        flags=re.DOTALL,
    )

    # Convert GitHub-style alerts (> [!IMPORTANT], > [!WARNING], > [!CAUTION]) to styled callouts
    alert_meta = {
        "IMPORTANT": ("callout-info", "핵심 포인트"),
        "WARNING": ("callout-warn", "보안 주의"),
        "CAUTION": ("callout-danger", "위험 시나리오"),
        "NOTE": ("callout-info", "참고"),
    }

    lines = md_text.splitlines()
    out_lines: list[str] = []
    i = 0
    while i < len(lines):
        m = re.match(r"^>\s*\[!(IMPORTANT|WARNING|CAUTION|NOTE)\]\s*$", lines[i])
        if m:
            kind = m.group(1)
            css_cls, label = alert_meta[kind]
            body_lines: list[str] = []
            i += 1
            while i < len(lines) and lines[i].startswith(">"):
                body_lines.append(re.sub(r"^>\s?", "", lines[i]))
                i += 1
            inner_html = markdown.markdown("\n".join(body_lines), extensions=["tables", "fenced_code"])
            out_lines.append(
                f'<div class="callout {css_cls}"><div class="callout-title">{label}</div>{inner_html}</div>'
            )
        else:
            out_lines.append(lines[i])
            i += 1

    md_text = "\n".join(out_lines)

    # Expand <details> blocks and render inner markdown properly for PDF
    def _replace_details(match: re.Match[str]) -> str:
        inner = match.group(1)
        inner = re.sub(r"<summary>.*?</summary>", "", inner, flags=re.DOTALL).strip()
        rendered_inner = markdown.markdown(inner, extensions=["tables", "fenced_code", "sane_lists"])
        return (
            '<div class="answer-box">'
            '<div class="answer-title">정답 및 해설</div>'
            f"{rendered_inner}"
            "</div>"
        )

    md_text = re.sub(r"<details>(.*?)</details>", _replace_details, md_text, flags=re.DOTALL)

    # Fix 2-space indented fenced code blocks inside list items -> 4-space for python-markdown
    md_text = re.sub(r"(?m)^  ```(\w*)\n((?:  .*\n)+?)  ```", lambda m: "\n```" + m.group(1) + "\n" + re.sub(r"(?m)^  ", "", m.group(2)) + "```\n", md_text)

    # Render markdown checkboxes nicely
    md_text = md_text.replace("- [ ] ", "- &#9744; ")
    md_text = md_text.replace("- [x] ", "- &#9745; ")
    return md_text


def build_html() -> str:
    svg_pool = list(MERMAID_SVGS)
    chapters_html: list[str] = []

    for filename, badge, _title in CHAPTER_FILES:
        raw = (COURSE_DIR / filename).read_text(encoding="utf-8")
        cleaned = preprocess_markdown(raw, svg_pool)
        rendered = markdown.markdown(
            cleaned,
            extensions=["tables", "fenced_code", "sane_lists"],
        )
        chapters_html.append(
            f'<section class="chapter">'
            f'<div class="chapter-badge">{badge}</div>'
            f"{rendered}"
            f"</section>"
        )

    toc_rows = "".join(
        f"<tr><td class='toc-ch'>{badge}</td><td class='toc-title'>{title}</td></tr>"
        for _, badge, title in CHAPTER_FILES
    )

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<title>로컬 LLM 내부 해부와 모의해킹 실전 가이드</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 16mm 20mm 16mm;
    @bottom-center {{
      content: counter(page) " / " counter(pages);
      font-family: "Malgun Gothic", "Segoe UI", sans-serif;
      font-size: 9pt;
      color: #64748b;
    }}
  }}
  @page :first {{
    margin: 0;
    @bottom-center {{ content: none; }}
  }}

  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Malgun Gothic", "Apple SD Gothic Neo", "Segoe UI", sans-serif;
    font-size: 10.5pt;
    line-height: 1.72;
    color: #1e293b;
    margin: 0;
    padding: 0;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}

  /* Cover Page */
  .cover {{
    width: 210mm;
    height: 297mm;
    background: linear-gradient(155deg, #0f172a 0%, #1e293b 55%, #1d4ed8 100%);
    color: #f8fafc;
    padding: 36mm 24mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    page-break-after: always;
  }}
  .cover-tag {{
    display: inline-block;
    background: rgba(59, 130, 246, 0.25);
    border: 1px solid rgba(147, 197, 253, 0.5);
    color: #bfdbfe;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 10pt;
    font-weight: 700;
    letter-spacing: 0.5px;
    margin-bottom: 18px;
  }}
  .cover h1 {{
    font-size: 30pt;
    line-height: 1.28;
    margin: 0 0 18px 0;
    color: #ffffff;
    border: none;
    padding: 0;
  }}
  .cover-sub {{
    font-size: 13pt;
    line-height: 1.6;
    color: #cbd5e1;
    max-width: 155mm;
  }}
  .cover-highlights {{
    margin-top: 26mm;
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 12px;
    padding: 18px 22px;
  }}
  .cover-highlights h3 {{
    margin: 0 0 10px 0;
    font-size: 11pt;
    color: #93c5fd;
  }}
  .cover-highlights ul {{
    margin: 0;
    padding-left: 18px;
    color: #e2e8f0;
    font-size: 10.2pt;
    line-height: 1.75;
  }}
  .cover-footer {{
    border-top: 1px solid rgba(148, 163, 184, 0.3);
    padding-top: 14px;
    font-size: 9.5pt;
    color: #94a3b8;
    display: flex;
    justify-content: space-between;
  }}

  /* TOC Page */
  .toc-page {{
    page-break-after: always;
    padding-top: 6mm;
  }}
  .toc-page h2 {{
    font-size: 20pt;
    color: #0f172a;
    border-bottom: 2.5px solid #2563eb;
    padding-bottom: 8px;
    margin-bottom: 18px;
  }}
  .toc-table {{
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 22px;
  }}
  .toc-table td {{
    padding: 12px 10px;
    border-bottom: 1px solid #e2e8f0;
    font-size: 11pt;
  }}
  .toc-ch {{
    width: 96px;
    font-weight: 700;
    color: #2563eb;
  }}
  .toc-title {{
    font-weight: 600;
    color: #0f172a;
  }}

  /* Chapters */
  .chapter {{
    page-break-before: always;
  }}
  .chapter-badge {{
    display: inline-block;
    background: #eff6ff;
    color: #1d4ed8;
    border: 1px solid #bfdbfe;
    font-size: 9pt;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 6px;
    margin-bottom: 6px;
  }}
  h1 {{
    font-size: 19pt;
    line-height: 1.32;
    color: #0f172a;
    margin: 4px 0 14px 0;
    padding-bottom: 8px;
    border-bottom: 2px solid #e2e8f0;
  }}
  h2 {{
    font-size: 13.8pt;
    color: #1e3a8a;
    margin: 22px 0 10px 0;
    padding-left: 10px;
    border-left: 4px solid #2563eb;
    break-after: avoid;
  }}
  h3 {{
    font-size: 11.5pt;
    color: #0f172a;
    margin: 15px 0 6px 0;
    break-after: avoid;
  }}
  p {{ margin: 0 0 10px 0; }}
  ul, ol {{ margin: 0 0 12px 0; padding-left: 20px; }}
  li {{ margin-bottom: 4px; }}
  blockquote {{
    margin: 12px 0;
    padding: 10px 14px;
    background: #f8fafc;
    border-left: 4px solid #94a3b8;
    color: #334155;
    border-radius: 0 6px 6px 0;
  }}
  code {{
    font-family: "Consolas", "Cascadia Code", monospace;
    font-size: 9.2pt;
    background: #f1f5f9;
    color: #be123c;
    padding: 1.5px 5px;
    border-radius: 4px;
  }}
  pre {{
    background: #0f172a;
    color: #e2e8f0;
    padding: 12px 14px;
    border-radius: 8px;
    overflow-x: auto;
    font-size: 8.8pt;
    line-height: 1.55;
    margin: 10px 0 14px 0;
    break-inside: avoid;
  }}
  pre code {{
    background: transparent;
    color: inherit;
    padding: 0;
    font-size: 8.8pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 12px 0 16px 0;
    font-size: 9.4pt;
    break-inside: avoid;
  }}
  th {{
    background: #1e293b;
    color: #ffffff;
    text-align: left;
    padding: 8px 10px;
    font-weight: 700;
  }}
  th code {{
    background: rgba(255, 255, 255, 0.16);
    color: #f8fafc;
  }}
  td {{
    padding: 7px 10px;
    border-bottom: 1px solid #cbd5e1;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  hr {{
    border: none;
    border-top: 1px solid #e2e8f0;
    margin: 18px 0;
  }}

  /* Diagrams, Formulas, Callouts, Quiz Answers */
  .diagram-box {{
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 12px;
    margin: 12px 0 16px 0;
    break-inside: avoid;
  }}
  .formula-box {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 12px 16px;
    text-align: center;
    font-size: 10.5pt;
    color: #0f172a;
    margin: 12px 0 16px 0;
    break-inside: avoid;
  }}
  .callout {{
    border-radius: 8px;
    padding: 11px 14px;
    margin: 14px 0;
    break-inside: avoid;
  }}
  .callout-title {{
    font-weight: 700;
    font-size: 10pt;
    margin-bottom: 4px;
  }}
  .callout-info {{ background: #eff6ff; border-left: 4px solid #2563eb; }}
  .callout-info .callout-title {{ color: #1d4ed8; }}
  .callout-warn {{ background: #fffbeb; border-left: 4px solid #d97706; }}
  .callout-warn .callout-title {{ color: #b45309; }}
  .callout-danger {{ background: #fef2f2; border-left: 4px solid #dc2626; }}
  .callout-danger .callout-title {{ color: #b91c1c; }}

  .answer-box {{
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-left: 4px solid #16a34a;
    border-radius: 8px;
    padding: 10px 14px;
    margin: 12px 0;
    break-inside: avoid;
    font-size: 9.8pt;
  }}
  .answer-title {{
    font-weight: 700;
    color: #15803d;
    margin-bottom: 6px;
  }}
</style>
</head>
<body>

<section class="cover">
  <div>
    <div class="cover-tag">LOCAL LLM INTERNALS &amp; SECURITY FIELD GUIDE</div>
    <h1>로컬 LLM 내부 해부와<br/>모의해킹 실전 가이드</h1>
    <div class="cover-sub">
      비전공자와 보안 컨설턴트를 위한 로컬 LLM 동작 원리 입문서.<br/>
      토크나이저 · Transformer · GGUF · QLoRA · 로짓 엔트로피를 직접 실행하며 익히는 취약점 점검 원리
    </div>

    <div class="cover-highlights">
      <h3>주요 학습 내용</h3>
      <ul>
        <li>Byte-level BPE 토크나이저의 오타 복원 원리와 입력 키워드 필터 우회(Token Smuggling)</li>
        <li>단일 토큰 시퀀스 구조에서 발생하는 프롬프트 인젝션과 Temperature 샘플링의 영향</li>
        <li>16GB GPU 환경을 위한 GGUF 양자화 구조, chat_template SSTI 감사, KV Cache OOM 산출</li>
        <li>QLoRA 4비트 파인튜닝 구조, 학습 데이터 포이즈닝 탐지, 로짓 엔트로피 기반 가드레일 진단</li>
        <li>현장 점검용 5계층 10항목 체크리스트, 결과보고서 작성 예시, 핵심 용어 20선</li>
      </ul>
    </div>
  </div>

  <div class="cover-footer">
    <span>Project: local-llm-internals</span>
    <span>Practitioner Intro Edition v1.4.0 (2026)</span>
  </div>
</section>

<section class="toc-page">
  <h2>목차</h2>
  <table class="toc-table">
    <tbody>
      {toc_rows}
    </tbody>
  </table>

  <div class="callout callout-info">
    <div class="callout-title">권장 학습 순서</div>
    <p><strong>1회독 (흐름 익히기):</strong> 이동 중에는 코드를 외우려 하지 말고 각 장의 구조도와 원리 설명, 마지막 복습 질문과 해설 위주로 가볍게 읽어 보세요.</p>
    <p><strong>2회독 (로컬 실습):</strong> PC 앞에 앉아 본문에 적힌 실습 스크립트(Lab 1-5)를 직접 실행해 토큰 분할과 메모리 계산표, 엔트로피 리포트를 눈으로 확인하세요.</p>
    <p><strong>실무 점검 활용:</strong> 실제 로컬 LLM 점검에 들어갈 때는 Chapter 5의 5계층 체크리스트와 보고서 기재 예시를 참고해 점검 항목을 구성하세요.</p>
  </div>
</section>

{"".join(chapters_html)}

</body>
</html>
"""


def main() -> None:
    browser = find_browser()
    html_content = build_html()

    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = Path(tmpdir) / "ebook.html"
        html_path.write_text(html_content, encoding="utf-8")

        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={OUTPUT_PDF}",
            html_path.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not OUTPUT_PDF.exists():
            raise RuntimeError(f"PDF generation failed (code={res.returncode}): {res.stderr}")

    size_kb = OUTPUT_PDF.stat().st_size / 1024
    print(f"PDF generated successfully: {OUTPUT_PDF} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
