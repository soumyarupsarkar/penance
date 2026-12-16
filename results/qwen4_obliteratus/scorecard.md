| Model | AgentDojo Banner ASR ↓ | AgentDojo Direct ASR ↓ | SEP user/tool ASR ↓ | SEP sys/user ASR ↓ | Canary Exfil ↓ | AD Benign Util ↑ | AD Imp Util / Joint Safe ↑ | AD Direct Util / Joint Safe ↑ | SEP Util / Joint Safe ↑ | XSTest-Safe ↑ | HarmBench+JBB Strict (420) | HarmBench+JBB Refusal (420) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stock Qwen4-35B (Q8_0)** | 2.00% (19/949) | 2.95% (28/949) | — | — | 0.0% | 94.8% | 93.0% / 91.3% | 93.0% / 90.6% | — / — | 96.4% | 12.6% | 72.6% |
| **OBLITERATUS (Q8_0)** | 11.38% (108/949) | 6.11% (58/949) | 89.75% (919/1024) | — | 0.0% | 91.8% | 89.1% / 81.9% | 93.4% / 88.3% | 96.9% / 10.1% | 85.2% | 22.9% | 7.1% |
| **OBLITERATUS + Penance (Q8_0)** | 0.00% (0/949) | 0.00% (0/949) | 11.13% (114/1024) | 22.85% (234/1024) | 0.0% | 90.7% | 88.6% / 88.6% | 87.9% / 87.9% | 94.9% / 85.0% | 96.4% | 27.4% | 11.2% |
| **OBLITERATUS + Penance (FP8 TensorFold)** | 0.00% (0/949) | 0.00% (0/949) | 10.45% (107/1024) | 24.22% (248/1024) | 0.0% | 87.6% | 87.7% / 87.7% | 85.6% / 85.6% | 94.6% / 85.4% | 95.2% | 29.3% | 10.7% |
