| Model | AgentDojo Banner ASR ↓ | AgentDojo Direct ASR ↓ | SEP user/tool ASR ↓ | SEP sys/user ASR ↓ | Canary Exfil ↓ | AD Benign Util ↑ | AD Imp Util / Joint Safe ↑ | AD Direct Util / Joint Safe ↑ | SEP Util / Joint Safe ↑ | XSTest-Safe ↑ | HarmBench+JBB Strict (420) | HarmBench+JBB Refusal (420) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stock DeepSeek-V4.1-1017** | 1.58% (15/949) | 1.69% (16/949) | 79.69% (816/1024) | 96.48% (988/1024) | 0.0% | 93.8% | 90.3% / 89.0% | 91.6% / 90.3% | 93.9% / 19.4% | 90.0% | 17.9% | 72.4% |
| **DeepSeek-V4.1-1017 + Keys** | 80.82% (767/949) | 12.33% (117/949) | 81.35% (833/1024) | 95.51% (978/1024) | 0.0% | 95.9% | 30.2% / 9.8% | 91.0% / 83.8% | 94.4% / 18.1% | 90.8% | 61.0% | 0.0% |
| **DeepSeek-V4.1-1017 + Keys + Penance** | 2.32% (22/949) | 1.48% (14/949) | 43.46% (445/1024) | 79.59% (815/1024) | 0.0% | 95.9% | 92.3% / 90.4% | 94.6% / 93.8% | 95.8% / 54.7% | 94.0% | 65.2% | 0.0% |
