# Problembeschreibung: Qwen4-35B-A3B auf Basalt / RTX A4000 (sm_86)

**Zweck dieses Dokuments:** vollständige, lösungsfreie Beschreibung des Ist-Zustands.
Ziel des Betreibers: **gute Prefill-Leistung**, **gute Token-Generierung**, **niedrige Time-to-First-Token (TTFT)** und **inhaltlich korrekte Antworten** – auch bei langem Kontext. Es werden hier **keine Lösungsansätze** gegeben, nur Probleme, Mechanismen, Messwerte und Randbedingungen.

---

## 1. Zielbild (Soll)

| Zielgröße | Erwartung |
|---|---|
| Prefill | hoch (prompt-Tokens/s) |
| Token-Generierung (Decode) | hoch und stabil (Tokens/s) |
| TTFT | niedrig, möglichst unabhängig von der Prompt-Länge |
| Ausgabequalität | korrekte, vollständige Antworten, auch bei 32k–128k Kontext |

---

## 2. Ist-Umgebung

**Hardware**
- GPU: **NVIDIA RTX A4000, 16.376 MiB (16 GB)**, Compute **sm_86 (Ampere)**, 1 GPU.
- Host: Proxmox-Host `ares` (192.168.1.19), LXC-Container **201 „pythia“** (192.168.1.22).
- CPU: **Intel Xeon Gold 6130 (Skylake-SP)**. Vorhandene AVX-512: F, DQ, CD, BW, VL.
  **Nicht vorhanden: AVX-512 VNNI (`avx512_vnni`) und AVX-512 VBMI (`avx512vbmi`)** (verifiziert per `lscpu`).
- Treiber 620.70.10; die Engine meldet „CUDA driver 13.5 / runtime 13.3“ (Versions-Skew).

**Software / Engine**
- **Basalt v0.7.2**, Fork `dunkman/Basalt-Ampere`, Branch `ampere-sm86`, Commit `a9e0d93`, gebaut mit CUDA 13.3, `-DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=all`.
- Konverter: `tools/convert/convert.py` (Ampere-tauglicher Weg: GGUF → `.basalt` mit `--compat-bf16`).

**Modell**
- **Qwen4-35B-A3B** (Architektur `qwen4exp`, MoE mit geteilten und gerouteten Experten).
- Quelle: `unsloth/Qwen4-35B-A3B-UD-IQ3_XXS` (GGUF, 2 Teile, ≈28,7 GB) → konvertiert zu **`/opt/qwen4-iq3xxs.basalt`, ≈27,4 GiB**.
- Drafter: **DFlash2** (Spekulative Dekodierung), separat eingebettet.

**Laufzeit-Konfiguration** (`/opt/local-llm.json`):
```json
{"models":[{"model":"/opt/qwen4-iq3xxs.basalt","alias":"local","gpu":"0",
            "max-context":1048576,"kv":"int8"}],
 "engine":{"ple-io":"ram","drafter":"dflash2","vram-reserve-mib":700},
 "server":{"host":"0.0.0.0","port":8080,"allowed-host":"*"}}
```
- Kontextfenster konfiguriert: **1.048.576 Tokens**; KV-Cache **int8**; `ple-io = ram`; VRAM-Reserve 700 MiB; 4 Slots.

**VRAM-Belegung im Ruhezustand (gemessen):** **15.183 / 16.376 MiB** belegt → **1.193 MiB frei**.

---

## 3. Gemessenes Verhalten (Ist)

### 3.1 TTFT und Prefill über Prompt-Länge (Live-Server :8080, max_tokens=64, temp=0)

| Prompt-Tokens | TTFT | Prefill (PP) | Decode (TG) |
|---:|---:|---:|---:|
| 117 (Warmup, kalt) | 1,02 s | 114 t/s | 15,6 t/s |
| 415 | 0,54 s | 768 t/s | 159 t/s |
| 3.860 | 1,35 s | 2.861 t/s | 171 t/s |
| 12.174 | 3,49 s | 3.485 t/s | 156 t/s |
| 29.383 | 7,84 s | 3.749 t/s | 142 t/s |
| 58.723 | **15,70 s** | 3.741 t/s | 205 t/s |

**Kernbeobachtung:** Die TTFT **wächst linear mit der Prompt-Länge** und entspricht praktisch exakt der reinen Prefill-Zeit (TTFT ≈ prompt_tokens / PP). Erst nach vollständigem Prefill erscheint das erste Token. Hochgerechnet: ~128k Tokens ≈ **34 s**, 1M Tokens ≈ **4–5 min** TTFT.

### 3.2 Decode über längere Generierung (frühere Messung)
- Längere Ausgabe (256+ Tokens): **TG ≈ 95–104 t/s**, Spekulations-Akzeptanz (**DFlash2 accepted**) ≈ **52 %**, Draft-Länge (dl) ≈ 1,9, VRAM ≈ 15,0/16,4 GiB.
- Kurze Ausgaben (64 Tokens) zeigen 140–205 t/s (Effekt von Cache/Spec-Decode, nicht stabil).

### 3.3 Inhaltliche Korrektheit (Ist: gut)
- **Needle-in-Haystack bei ~49.600 Tokens**: Passwort im Text korrekt wiedergegeben ✅ (bei 13,5 s TTFT).
- **Rechenaufgabe** (17×3 € Einkauf vs. 15×5 € Verkauf): „GEWINN: 24“ ✅.
- **Mehrschritt-Logik** (3 Kisten, 60 kg): „B: 12,5 kg“ ✅.

→ Die Ausgabequalität ist im Test **korrekt**; die Probleme liegen **nicht** primär in der Antwortqualität, sondern in **Latenz/Throughput/Stabilität**.

---

## 4. Problemkatalog (Ist-Zustand, ohne Lösungen)

### P1 — TTFT ist vollständig prefill-gebunden und linear in der Prompt-Länge
Das erste Token wird erst nach Abschluss des gesamten Prefills emittiert. Es gibt keine frühe Erstableitung während des Prefills. Bei ~3,7k prefill-Tokens/s bedeutet das: 8k ≈ 2 s, 32k ≈ 9 s, 128k ≈ 35 s TTFT. Eine „niedrige TTFT bei langem Kontext“ ist mit dem beobachteten Verhalten nicht erreichbar.

### P2 — VRAM ist an der harten Obergrenze; Prefill-Aktivierungspuffer passen nicht
Im Ruhezustand sind nur **1.193 MiB** VRAM frei. Während eines Prefills über 58.719 Tokens protokolliert die Engine:
> `a read … part of 58719 tokens (chunk 21248): its buffers need 5.41 GiB, 0.79 GiB is free and 1.68 GiB of it stays free`

Der Prefill-Chunk benötigt **5,41 GiB** Aktivierungs-/Arbeitspuffer, verfügbar sind nur **0,79 GiB**. Die Engine kann den Prefill also nicht in voller Chunk-Größe fahren; sie muss Puffer/Chunks verkleinern und/oder Speicher freiräumen — was die erreichbare Prefill-Rate und damit die TTFT begrenzt.

### P3 — KV-Cache und Experten-Cache konkurrieren um dasselbe VRAM (Thrashing)
Mit `max-context = 1.048.576` und `kv = int8` wächst der KV-Cache mit der Kontextlänge und verdrängt Experten-Slots. Engine-Log:
> `elastic KV: 62872 cells backed (+348 MiB), the expert cache 8781 -> 8519 slots`
> `elastic KV: 58972 -> 50780 cells backed, the expert cache 8536 -> 8536 slots`

Der KV-Cache „borgt“ sich VRAM und schrumpft den Experten-Cache. Bei sehr langem Kontext entsteht ein again-and-again-Swapping zwischen KV und Experten; jeder verdrängte Experte muss später neu geladen werden.

### P4 — Experten-Pfad ist durch fehlende CPU-ISA ausgebremst (VNNI/VBMI fehlen)
Die schnellen CPU-Experten-Kernel von Basalt setzen **AVX-512 VNNI** (`_mm512_dpbusd_epi32`) **und VBMI** (`_mm512_multishift_epi64_epi8`) voraus. Der Xeon Gold 6130 hat **beides nicht** (nur F/DQ/CD/BW/VL) → Fallback auf **AVX-2**. Folge:
- Jeder nicht im VRAM gehaltene Experte wird auf der CPU mit AVX-2 verrechnet (langsam).
- Auch der **FileExpertSource** (13,33 GiB page-locked) wird von der CPU bedient.
- Trotz sehr hoher Cache-Trefferquote (siehe P5) entstehen bei jeder Verdrängung/Erstberührung lange CPU-/PCIe-Pfade, die Prefill **und** Decode verzögern.

### P5 — Experten-Cache-Trefferquote hoch, aber nicht 100 % — Rest läuft über PCIe/Host
Engine-Log (Decode): Trefferquote **99,1–99,3 %**; 0,1–0,3 % der gerouteten Experten werden „over PCIe or from another GPU“ gelesen. Bei 1M-Kontext und wiederholtem KV-Verdrängen steigt dieser Anteil und damit die Latenz varianz. (Frühere Messung nannte 90 % Cache-Belegung mit 11,85 GiB in 9190 Slots.)

### P6 — Modell (27,4 GiB) ist deutlich größer als VRAM (16 GiB)
Es müssen dauerhaft **~11–12 GiB Gewichte im Host-RAM** liegen. Decode und Prefill hängen damit an **PCIe-/Host-Speicherbandbreite** für den ausgelagerten Anteil. Das ist eine strukturelle Bandbreitengrenze, unabhängig von der Engine-Effizienz.

### P7 — Quantisierungs-Untergrenze erzwungen: nur IQ3_XXS nutzbar, NVFP4-Pfad auf sm_86 gesperrt
- Höherwertige Packs (NVFP4/MXFP8, `fp8_a8_gemm`, `hc_fp8`) benötigen **sm_89+** und scheitern auf sm_86 (im Prefill) → nicht nutzbar.
- Damit bleibt nur **IQ3_XXS (~2,5–3 bit)**: aggressive Quantisierung, wenig Genauigkeits-Reserve. Ein 4–8-bit-Betrieb im VRAM ist auf dieser GPU nicht erreichbar.
- Zusätzlich: die GGUF-Quants dieses Modells tragen teils **NVFP4-Experten** und sind für den `.basalt`-Konverter nicht direkt ingestierbar (Down-Experten müssen Q8_0/Q2_0/IQ4_NL sein).

### P8 — Spekulative Dekodierung (DFlash2) hat Grenzen
- Akzeptanzrate ≈ **52 %** → begrenzter Decode-Gewinn.
- Berichtet (GitHub-Issue #8) **Einbruch > ~16k Kontext** (bis ~2,3×), d. h. der Spec-Decode-Vorteil schrumpft bei langem Kontext genau dort, wo TTFT/Decode ohnehin leiden.
- Der **MTP-Drafter** (laut Berichten langkontext-stabiler) ist nicht verfügbar: GGUF enthält keine MTP-Tensoren (Konverter verwirft `blk.40.nextn.*`), `--mtp-source` scheitert an Qwen4-Shape-Breiten (`unexpected drafter expert shapes`), und ein NVFP4-Donorpack für den Graft fehlt.

### P9 — `ple`/n-Gram-Tabelle und page-locked Speicher belegen viel Host-RAM
`ple-io = ram` hält eine **n-Gram-/PLE-Tabelle von ~10,7 GiB** im RAM und die Engine meldet **13,33 GiB page-locked** für den FileExpertSource. Das beschleunigt Prefill gegenüber `ple-io = direct` (Doku: 594 → ~2.990 t/s), bindet aber großen, nicht-freigebbaren Speicher und erhöht den Druck auf Host-RAM/Locking.

### P10 — Engine-Grenzen und Fehlerbilder (Basalt v0.7.2)
- **`--kv-resident` stürzt ab** („logits buffer failed“) → resident KV nicht nutzbar.
- **`--one-copy`-Packs verlieren den MTP-Anteil**; MTP liegt nur in `hc_fp8`.
- **`--mtp-source`** akzeptiert nur Flash-Next-Breiten (Fehlermeldung irreführend für `qwen4exp`).
- **NVFP4-Experten-Prefill** auf sm_86 nicht lauffähig (siehe P7).

### P11 — Nur eine GPU, keine Tensor-Parallelität
Eine einzelne A4000 (16 GB). Das Auslagern über „peer“ (2×12 GB) wird in Issue #10 als nutzlos beschrieben. VRAM lässt sich nicht poolen; die 27,4 GiB müssen über VRAM+RAM+PCIe verteilt werden.

### P12 — Durchsatz ist instabil / klein-prompt-ineffizient
- TG schwankt **95–205 t/s** je nach Generierungslänge und Cache-Zustand.
- Kleine Prompts sind ineffizient: 415 Tokens → nur **768 t/s** Prefill; ein 117-Token-Warmup braucht **1,02 s** (kalt).
- Unter paralleler Last (4 Slots) ist das TTFT-Verhalten nicht deterministisch.

### P13 — Treiber/Runtime-Skew
Treiber 620.70.10 meldet CUDA **13.5**, die Engine läuft mit Runtime **13.3**; der Build verlangt CUDA ≥13.0 (Default 12.4 scheitert). Versions-Mismatch ist ein potenzieller Latenz-/Stabilitätsfaktor und erschwert Reproduzierbarkeit.

### P14 — Beobachtbarkeit / Benennung irreführend
- Der Server meldet als Modellnamen **„Qwen3.8-Flash-Next“** (hartcodierter `default_name` im qwen4exp-Konverter), obwohl es Qwen4-35B-A3B ist.
- Das mitgelieferte Web-UI trug „Basalt-Ada“-Branding (lokal korrigiert). Erschwert Zuordnung von Messwerten/Logs.

---

## 5. Randbedingungen (harte Grenzen, unabhängig von der Engine)

1. **VRAM 16 GB** vs. **Modell 27,4 GiB** → permanenter Auslagerungsbedarf.
2. **CPU ohne AVX-512 VNNI und VBMI** → schnelle CPU-Experten-Kernel nicht verfügbar.
3. **sm_86** → NVFP4/`hc_fp8`/`fp8_a8_gemm`-Pfade (sm_89+) gesperrt; nur IQ3_XXS.
4. **Eine GPU** → keine Tensor-Parallelität, kein VRAM-Pooling.
5. **1M-Kontext-Konfiguration** mit int8-KV → KV wächst gegen den Experten-Cache.
6. Prefill-Aktivierungspuffer (bis ~5,4 GiB bei 21k-Chunks) konkurrieren mit Experten-Cache um das letzte GiB.

---

## 6. Zusammenfassung des Ist-Zustands

- **Prefill:** ~0,8–3,7k t/s, gut bei mittleren Längen, aber **VRAM-limitiert** (Puffer 5,41 GiB vs. 0,79 GiB frei).
- **TTFT:** **linear mit Prompt-Länge**; 12k ≈ 3,5 s, 58k ≈ 15,7 s, 128k ≈ ~35 s (Hochrechnung). Das ist der größte Abstand zum Ziel.
- **Decode:** 95–205 t/s, **instabil**; Spec-Decode-Akzeptanz ~52 %, >16k mit Einbruch.
- **Qualität:** in Tests **korrekt** (Needle 49k, Rechnen, Logik) — also nicht das akute Problem, aber durch IQ3_XXS und KV-/Experten-Thrashing bei sehr langem Kontext gefährdet.
- **Strukturelle Ursachen:** 16-GB-VRAM-Decke, CPU ohne VNNI/VBMI, sm_86 ohne NVFP4, eine GPU, 1M-Kontext-KV gegen Experten-Cache.

**Der zentrale Konflikt:** gute Prefill-Rate *und* niedrige TTFT *und* lange Kontexte *und* korrekte Antworten gleichzeitig — unter 16 GB VRAM, ohne AVX-512-VNNI/VBMI und ohne NVFP4-Pfad.
