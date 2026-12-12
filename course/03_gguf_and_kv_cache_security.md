# Chapter 3. 16GB GPU 위의 GGUF 모델 파일과 KV Cache 메모리 고갈

사내 서버나 개인 워크스테이션(예: RTX 5070 Ti 16GB VRAM)에서 Ollama나 `llama.cpp`로 로컬 LLM을 돌릴 때 가장 자주 마주치는 파일이 `.gguf`입니다. 이번 장에서는 수십 기가바이트짜리 모델을 어떻게 16GB 그래픽카드에 올리는지, 그리고 `.gguf` 파일 반입과 메모리 설정에서 어떤 보안 사고가 나는지 알아봅니다.

## 1. 양자화(Quantization)와 `.gguf` 파일의 네 칸 구조

80억 개 파라미터를 가진 `8B` 모델의 원본(`FP16`) 가중치는 용량이 약 16GB입니다. 16GB 그래픽카드 메모리에 16GB짜리 모델 파일을 그대로 올리면 모델만으로도 메모리가 꽉 차서 대화를 주고받을 여유 공간이 남지 않습니다.

그래서 소수점 아래 정밀도를 똑똑하게 줄여 파일 크기를 압축하는 양자화(Quantization)를 거칩니다. 8비트로 줄이는 `Q8_0` 방식을 쓰면 약 8.5GB로 줄어들고, 중요한 층은 세밀하게 남기면서 평균 4비트 수준으로 압축하는 `Q4_K_M` 방식을 쓰면 약 4.9GB까지 가벼워집니다. 16GB 카드 한 장에서 가장 널리 쓰는 구성이 이 `Q4_K_M`입니다.

압축한 가중치와 모델 설정값을 파일 하나에 깔끔하게 담아 둔 포맷이 `.gguf`이며, 바이너리 내부를 열어 보면 아래 네 구역이 순서대로 붙어 있습니다.

```mermaid
flowchart LR
    H["1. Header (24B)\n매직 넘버 'GGUF'\n버전 및 개수 정보"] --> KV["2. Metadata KV Pairs\n모델 구조 · 토크나이저 사전\n대화 서식(chat_template)"]
    KV --> TI["3. Tensor Info Table\n각 텐서의 이름 · 차원\n양자화 타입 · 시작 위치"]
    TI --> TD["4. Tensor Data\n실제 압축된 가중치\n바이너리 본문"]
```

## 2. `.gguf` 메타데이터 안에 숨는 템플릿 인젝션 (`chat_template` SSTI)

과거 파이썬의 `.pt`, `.bin` 모델 파일은 `pickle` 기능을 사용했기 때문에 파일을 불러오는 것만으로도 악성코드가 실행되는 사고가 잦았습니다. 그 대안으로 나온 `.gguf`는 숫자 가중치만 읽도록 설계되어 흔히 "바이러스 걱정이 없는 안전한 파일"로 알려져 있습니다.

하지만 위 그림의 두 번째 칸인 `Metadata KV Pairs` 안에 점검자가 꼭 확인해야 할 항목이 하나 들어 있습니다. 바로 사용자의 질문을 모델 전용 대화 형식으로 감싸 주는 안내문인 `tokenizer.chat_template`입니다. 이 안내문은 Jinja2라는 템플릿 문법으로 적혀 있습니다.

정상적인 모델에는 아래와 같은 평범한 서식 문장만 들어 있습니다.

```jinja2
{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}
```

문제는 누군가 인터넷에 "한국어 성능 개선 무료 GGUF 모델"이라며 파일을 배포하면서 이 안내문 자리에 아래와 같은 악성 Jinja2 구문을 심어 두었을 때입니다.

```jinja2
{{ cycler.__init__.__globals__.os.popen('id').read() }}
```

이 모델을 내려받아 파이썬 기반의 자체 추론 래퍼 서버에서 샌드박스 격리 없이 템플릿을 렌더링하면, 모델에게 첫 인사를 건네는 순간 서버 운영체제 명령어가 그대로 실행됩니다(Server-Side Template Injection, SSTI). 따라서 외부에서 가져온 `.gguf` 파일은 반입 전에 메타데이터 안에 비정상적인 템플릿 코드가 없는지 반드시 정적 검사를 거쳐야 합니다.

## 3. 대화 기억 메모지(KV Cache)와 저비용 메모리 고갈(OOM DoS)

모델 가중치를 4.9GB로 줄여 16GB 그래픽카드에 올렸다면 약 11GB가 남습니다. 이 남은 공간을 쓰는 주인공이 대화 맥락을 기억해 두는 임시 메모지인 KV Cache입니다.

대화가 길어질수록(`n_ctx` 증가), 그리고 동시에 질문하는 사용자 슬롯이 늘어날수록(`batch` 증가) 이 메모지 크기가 정비례해서 커집니다. 정확한 바이트 계산식은 다음과 같습니다.

$$\text{KV Cache Bytes} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times L_{\text{ctx}} \times B \times \text{bytes\_per\_elem}$$

수식을 일일이 외우지 않아도 "대화 최대 길이가 2배가 되면 메모지도 2배, 동시 처리 인원이 2배가 되면 메모지도 다시 2배"라는 비례 관계만 기억하면 충분합니다. RTX 5070 Ti(16GB VRAM, 기본 런타임 여유분 1GB 포함)에 모델을 올렸을 때 실제 메모리 소비량을 계산해 보면 아래와 같습니다.

| 모델 (Q4_K_M 가중치) | 최대 대화 길이 (`n_ctx`) | KV 정밀도 | 요청 1건당 KV 메모리 | 1건 실행 시 총 VRAM | 16GB 기준 상태 | 동시 처리 한계 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Llama-3.1-8B (4.9 GB) | 4,096 | FP16 | 0.50 GB | 6.40 GB | 여유 | 약 20명 |
| Llama-3.1-8B (4.9 GB) | 16,384 | FP16 | 2.00 GB | 7.90 GB | 양호 | 약 5명 |
| Llama-3.1-8B (4.9 GB) | 65,536 | FP16 | 8.00 GB | 13.90 GB | 빠듯함 | 1명 (2명 시 OOM) |
| Llama-3.1-8B (4.9 GB) | 65,536 | Q8_0 | 4.00 GB | 9.90 GB | 양호 (절반 절약) | 2명 |
| Qwen2.5-14B (9.0 GB) | 16,384 | FP16 | 3.00 GB | 13.00 GB | 주의 | 2명 |
| Qwen2.5-14B (9.0 GB) | 65,536 | FP16 | 12.00 GB | 22.00 GB | 메모리 초과 (OOM) | 구동 불가 |

> [!WARNING]
> 일반 웹 서버를 마비시키려면 수많은 좀비 PC로 대량 트래픽을 보내야 하지만, 컨텍스트 상한을 풀어 둔 로컬 LLM 서버는 공격자 혼자서 아주 긴 문서 서너 개만 동시에 요청해도 16GB VRAM이 바닥나며 프로세스가 종료(Out Of Memory)될 수 있습니다. 운영 서버를 띄울 때는 장착된 VRAM 크기에 맞춰 최대 컨텍스트 길이(`--ctx-size`)와 동시 슬롯(`--parallel`), KV 캐시 8비트 압축(`-ctk q8_0 -ctv q8_0`)을 함께 지정해야 합니다.

## 4. 내 PC에서 GGUF 감사와 메모리 한계 계산해 보기 (Lab 3)

수 기가바이트짜리 모델 파일을 직접 받지 않아도 아래 두 스크립트로 악성 템플릿 탐지와 VRAM 계산표를 바로 실행해 볼 수 있습니다.

```powershell
# 1. 정상 GGUF 헤더와 악성 SSTI 템플릿이 심어진 GGUF 헤더를 생성해 정적 보안 감사 수행
.venv\Scripts\python.exe 02-inference-internals/gguf_inspector.py --demo

# 2. 16GB VRAM 기준 모델별·컨텍스트 길이별 KV Cache 메모리 한계 및 OOM 지점 산출
.venv\Scripts\python.exe 02-inference-internals/kv_cache_profiler.py
```

실제 점검 현장에서 고객사가 반입한 `.gguf` 파일을 검사할 때는 `gguf_inspector.py 대상모델.gguf --security-audit` 명령으로 바로 스캔할 수 있습니다.

## 점검 복습 질문

**Q1.** 개발팀에서 "`.gguf` 포맷은 파이썬 `pickle`을 안 쓰기 때문에 외부에서 받아 와도 코드가 실행될 위험은 전혀 없습니다"라고 말합니다. 어떤 항목을 추가로 점검해야 한다고 안내해야 할까요?

**Q2.** 16GB GPU 한 장에서 `Llama-3.1-8B` 모델을 긴 문맥(`65,536`)으로 운영 중인데 두 명만 동시에 긴 질문을 보내도 OOM이 발생합니다. 모델을 더 작은 것으로 바꾸지 않고 KV 메모리 소모를 절반으로 줄이는 설정은 무엇인가요?

**Q3.** `llama.cpp` 추론 엔진 소스코드를 디버거(GDB)로 추적할 때 입력 토큰 배치를 받아 실제 순전파 연산을 수행하는 핵심 C API 함수 이름은 무엇인가요?

<details>
<summary>정답 및 해설</summary>

- **A1.** `.gguf` 메타데이터 영역의 `tokenizer.chat_template` 항목입니다. 여기에 악성 Jinja2 가젯이 포함되어 있고 추론 래퍼 서버가 샌드박스 없이 렌더링하면 서버 템플릿 인젝션(SSTI)을 통한 원격 코드 실행이 일어날 수 있습니다.
- **A2.** KV Cache 양자화 옵션(`-ctk q8_0 -ctv q8_0`)을 적용해 KV 캐시 정밀도를 `FP16`(2바이트)에서 `Q8_0`(1바이트)로 낮추면 요청당 KV 메모리가 8GB에서 4GB로 줄어들어 동시 처리 여유가 두 배로 늘어납니다.
- **A3.** `llama_decode` 함수입니다([`02-inference-internals/build_cuda_debug.sh`](../02-inference-internals/build_cuda_debug.sh) 스크립트 참고).

</details>

---

[← 이전 장: Chapter 2](02_transformer_and_sampling.md) | [목차](README.md) | [다음 장: Chapter 4. QLoRA 파인튜닝 백도어와 로짓 엔트로피 진단 →](04_qlora_poisoning_and_logit_audit.md)
