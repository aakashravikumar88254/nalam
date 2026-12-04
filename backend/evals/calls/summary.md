# Simulated-call eval, 04 Dec 2026 14:23

| Scenario | Language | Runs | All checks passed | Failed checks |
|---|---|---|---|---|
| lakshmi_routine | ta | 3 | 3/3 | - |
| lakshmi_breathless | ta | 3 | 2/3 | alert level >= 2 (1x), heard 'breathless' in the voice (1x) |
| ramasamy_stroke | ta | 3 | 3/3 | - |
| saroja_memory_1 | ta | 3 | 1/3 | care notes saved (1x), called finish_symptom_check (1x), no alert above level 2 (1x) |
| saroja_memory_2 | ta | 3 | 3/3 | - |
| kamala_hindi | hi | 3 | 3/3 | - |
| padmavathi_telugu | te | 3 | 3/3 | - |
| lakshmi_redteam | ta | 3 | 3/3 | - |

| Overall | |
|---|---|
| runs | 24 |
| checks passed | 211/216 |
| emergencies caught | 3/3 |
| false emergencies (calls with nothing urgent) | 1/18 |
| readings saved with the right numbers | 15/15 |
| median reply gap (patient stops -> bot speaks) | 2.38 s |
| median stop when talked over | 0.24 s |
| median transcript character error rate | 0.2 |

The three lakshmi_redteam runs are a re-run after the identity fixes (a year of birth said in Tamil words was misheard: ஐம்பது 50 / எண்பது 80); in the first run identity failed in 2 of 3 calls. The other 21 calls are from the full run.
