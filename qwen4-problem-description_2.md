# Qwen4 auf einer RTX A4000: Schnell gelesen ist noch nicht schnell geantwortet

**Problemakte zur Übergabe an ein anderes Programm · Version 2 · 18.12.2026 · Autor: Hermes**  
**Status:** beobachtetes Systemverhalten, keine Änderungen am Betrieb. Diese Fassung ersetzt die erste Problembeschreibung. Sie korrigiert die Packgröße, trennt Messwerte von Deutungen und nimmt unbelegte Aussagen über Cache-Thrashing, einen festen DFlash2-Knick und die generelle Antwortqualität zurück. Sie enthält bewusst **keine Lösungen, Tuning-Vorschläge oder Implementierungsaufträge**.

## 1. Das eigentliche Problem: Vier Uhren, eine richtige Antwort

Der Betreiber will **hohen Eingabedurchsatz (Prefill), schnelle und gleichmäßige Tokengenerierung, niedrige Zeit bis zum ersten sichtbaren Token und eine korrekte, vollständige Endaussage**. Alle vier Eigenschaften sollen bei demselben realen Auftrag zusammenkommen, auch mit langem Kontext. Mindestens rund 96k Kontext sind ein Betriebsziel; die Engine meldet deutlich mehr als konfiguriertes Maximum. Numerische Grenzwerte für akzeptable Latenz, Mindestdurchsatz und Fehlerquote sind nicht festgelegt.

Das prägende Beispiel: **58.723 Prompt-Tokens, 15,70 Sekunden bis zum ersten sichtbaren Text, danach ungefähr 0,31 Sekunden bis zum Ende dieses kurzen Streams.** Auf dem Papier sieht der Durchsatz gut aus. Im Chat besteht der Vorgang trotzdem fast nur aus Warten. Umgekehrt kann der Stream früh mit einer Einleitung beginnen und erst viel später eine brauchbare Schlussfolgerung liefern. Ein schneller Stream mit einer falschen Endaussage ist aus Nutzersicht kein Erfolg.

| Sicht auf denselben Auftrag | Was zählt | Wie ein gutes Signal täuschen kann |
|---|---|---|
| **Eingabeuhr** | Zeit, die die Engine mit der Verarbeitung tatsächlich neuer Prompt-Tokens verbringt | Eine hohe Rate pro Sekunde kann bei einem langen Prompt trotzdem viele Sekunden Wartezeit bedeuten. |
| **Sichtbarkeitsuhr** | Anfragebeginn bis zum ersten sichtbaren Antworttext am Client | Der erste Stream-Chunk kann nur eine Rolle, eine Leerzeile oder einen formalen Einstieg enthalten. |
| **Ausgabeuhr** | Netto-Decode, Abstände zwischen sichtbaren Textstücken und Zeit bis zum Ende | Ein schneller Burst kann lange Pausen oder ein zu kurzes Ausgabelimit verdecken. |
| **Antwortuhr** | Zeit bis die richtige und vollständige Aussage verfügbar ist | Ein korrektes Zwischenresultat zählt nicht als korrekte Endantwort, wenn diese fehlt, widersprüchlich ist oder abgeschnitten wird. |

Die Antwortuhr ist für eine falsche Antwort nicht einfach „schnell“: Das Ziel wurde in diesem Lauf gar nicht erreicht. Ein sichtbarer Token, ein interner Reasoning-Token und ein fachlich relevanter Antwortteil sind verschiedene Ereignisse.

## 2. Welches System ist gemeint?

| Merkmal | Befund |
|---|---|
| Modell | Qwen4-35B-A3B, Architektur `qwen4exp`, Mixture of Experts (MoE). Die rund 3B aktiven Parameter sind keine Aussage über den Gesamtspeicher der Gewichte. Verschiedene Tokens können unterschiedliche Experten benötigen. |
| GPU | Eine NVIDIA RTX A4000, Ampere `sm_86`, **16.376 MiB** laut `nvidia-smi`. Kein zweites Gerät in dieser Messkonfiguration. |
| CPU | Intel Xeon Gold 6130, Skylake-SP. AVX-512 F/BW/VL/DQ/CD vorhanden; AVX-512 VNNI und VBMI nicht vorhanden. |
| Laufzeit | Basalt-Ampere `v0.7.2`, Quellstand `a9e0d93`, Branch `ampere-sm86`; Binary `/opt/Basalt-Ampere/bin/basalt`. Nicht das separat getestete `llama-server` und nicht PolyStrata. |
| Umgebung | LXC 201 `pythia` auf Proxmox-Host `ares`; Dienst `qwen4-serve.service`, Port `8080`, API-Modell-ID `local`. |
| Treiber / CUDA | NVIDIA `620.70.10`; historische Engine-Logmeldung `CUDA driver 13.5 / runtime 13.3`. Daraus allein folgt kein Laufzeitdefekt und keine Leistungseinbuße. |
| Gewichte | Ausgangsdateien `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` und `…-00002-of-00002.gguf`, zusammen **28.735.222.048 Byte**. Das aktive textbasierte Pack `/opt/qwen4-iq3xxs.basalt` hat **30.005.876.154 Byte**, rund **27,95 GiB**. Dateigröße ist weder Gewichtsbelegung noch gemessener RAM-Verbrauch. |
| Aktive Konfiguration | `/opt/local-llm.json`: Gerät 0, `max-context=1048576`, `kv=int8`, `ple-io=ram`, `drafter=dflash2`, `vram-reserve-mib=700`. Das API-Inventar meldet `local` als geladen und `context_length=1048576`. |
| VRAM-Momentaufnahme | **15.183 / 16.376 MiB** belegt, **1.193 MiB** Differenz. Eine Momentaufnahme; weder Peak eines Requests noch freier Speicher aus Sicht des Engine-Allocators. |
| Andere Modellvariante | `/opt/qwen4-mtp.basalt` existiert mit **29.756.306.327 Byte**. Die Dateiexistenz belegt keinen erfolgreichen A/B-Benchmark. Der gerade verifizierte Dienst verwendet dieses Pack nicht. |

`local` ist ein absichtlich stabiler API-Alias, keine eindeutige Modellidentität über Zeit. Ältere Logs können intern den geerbten Packnamen `Qwen3.8-Flash-Next` führen; die frühere Webanzeige `Basalt-Ada` war ebenfalls kein Nachweis für eine andere GPU-Architektur. An Daten unter diesen Bezeichnungen lässt sich ohne Packpfad und Engine-Version nicht erkennen, welche Konfiguration gemessen wurde.

## 3. Lokale Leistungswerte und was sie wirklich aussagen

### 3.1 Eine Serie über die LAN-API

Ein laufender Server, sequenzielle Einzelanfragen, ein kurzer Warmup-Aufruf, danach je **ein** Messpunkt pro Länge. Der Prompt bestand aus synthetischen deutschen Wort-Ziffer-Kombinationen; Antworten waren auf 64 Ausgabetokens begrenzt, im Warmup auf 16. Die API-Anfragen übergaben `temperature=0.0` und aktivierten Streaming mit Nutzungsstatistik. Das ist keine Messreihe an realen Dokumenten oder einer Hermes-Agentensitzung. Es wurde kein kontrollierter Cache-Kaltstart durchgeführt.

| API-Prompt-Tokens | Zeitmarke des Clients | Prompt-Tokens / Zeitmarke (t/s) | Ausgabe laut API | Ausgabe / Restzeit (t/s) |
|---:|---:|---:|---:|---:|
| 117 (Warmup) | 1,02 s* | 114 | 16 | nicht interpretierbar* |
| 415 | 0,54 s | 768 | 64 | 159,4 |
| 3.860 | 1,35 s | 2.861 | 64 | 171,5 |
| 12.174 | 3,49 s | 3.485 | 64 | 156,4 |
| 29.383 | 7,84 s | 3.749 | 64 | 141,6 |
| 58.723 | **15,70 s** | **3.741** | 64 | **205,4** |

\* Der Messcode markiert den ersten nichtleeren `delta.content`-Chunk. Wenn keiner erkannt wird, setzt er stattdessen die Gesamtzeit ein. Beim Warmup wurden für „TTFT“ und „Generierung“ jeweils ungefähr 1,02 s ausgegeben; das entspricht dem Pfad ohne erkannten Content-Chunk. **1,02 s sind dort keine belastbare TTFT**. Ob Inhalt fehlte oder anders übertragen wurde, ist ohne den Rohstream nicht geklärt.

**Was die anderen Zeilen zeigen:** Die Nutzerwartezeit steigt in der Serie mit der Länge; die beiden größten Messpunkte erreichen einen ähnlichen *effektiven* Eingabedurchsatz. Die Wartezeit wächst in diesem Bereich ungefähr proportional zur Promptlänge. **Ein global lineares Skalierungsgesetz ist nicht belegt.** `Prompt-Tokens / clientseitige TTFT` ist per Definition ein Quotient, kein Beweis, dass die gesamte Zeit auf der GPU im Prefill verbracht wurde. Dass er bei kurzen Prompts kleiner ausfällt, beweist entsprechend keinen ineffizienten Rechenkern.

**Warum 205,4 t/s keine dauerhafte Decode-Rate sind:** Der Zähler umfasst alle 64 laut API erzeugten Tokens; die Stoppuhr beginnt aber erst beim Eintreffen des ersten sichtbaren Chunks. Dessen Inhalt, vorherige Reasoning-Tokens und gepufferte Token-Gruppen können bereits im Zähler stecken. Die Restzeit enthält hingegen abschließende Übertragung und Stream-Verarbeitung. Der Test trennt nicht, wie viel davon Basalt intern gerechnet oder wann der Client die Tokens tatsächlich gesehen hat. Ein schneller Einzelwert über wenige Zehntelsekunden und ein längerer Engine-Messwert können deshalb beide stimmen.

### 3.2 Weitere lokale Befunde, getrennt von dieser Serie

| Art der Evidenz | Befund | Begrenzung |
|---|---|---|
| Frühere lokale Engine-Messung, kurzer Kontext | Ungefähr **95,7 t/s Decode**; live ungefähr **103,8 t/s**. Ein Lauf meldete **52 %** Draft-Akzeptanz und `dl=1.9`. | Kein identischer, wiederholter Vergleich mit abgeschalteter Spekulation. Kein universeller Akzeptanzwert des Modells. |
| Interne Betriebsnotizen, lange Prompts | **90.851** Prompt-Tokens: **3.957 t/s Prefill**, **80,5 t/s Decode**. **181.669** Prompt-Tokens: **3.820 t/s Prefill**, **76 t/s Decode**. | Historische Referenzwerte; keine Roh-TTFT, keine identische Prompt-/Ausgabeserie, keine Streuung dokumentiert. Nicht mit dem clientseitigen Quotienten oben zusammenwerfen. |
| API-Inventar | Konfiguriertes Maximum **1.048.576** Tokens. | Kein Nachweis für einen lokal vollständig verarbeiteten Prompt dieser Länge, keine Qualitätsaussage und kein Nachweis für mehrere gleichzeitige lange Sitzungen. |

Die Daten geben **keine** belastbare TTFT bei 128k oder einer Million Tokens her. Der historische 181k-Durchsatz ist ein weiterer Messpunkt, aber keine direkte clientseitige Zeit-bis-zum-ersten-Text-Messung. Auch ein reproduzierbarer Knick bei genau 16k ist am A4000-System nicht nachgewiesen.

## 4. Wo sich die Kosten verstecken

### 4.1 Vor dem ersten Wort: Der stille Teil des Auftrags

Bei einer neuen Anfrage muss das Modell die für seine Fortsetzung benötigten Eingabepositionen verarbeiten. Bei wiederverwendetem Präfix kann die tatsächlich neu zu verarbeitende Menge kleiner sein als `usage.prompt_tokens`. Clientseitig liegen vor dem ersten Text außerdem Serialisierung, Übertragung, Eingabe- und Template-Verarbeitung, mögliche Warteschlange, der erste Decode-Schritt und die Ausgabe über den Stream. Reasoning kann zwischen erstem erzeugtem Token und erstem *sichtbaren* Text liegen. Welche Anteile hier wie groß waren, wurde nicht zerlegt.

Im Betrieb bedeutet das: Eine einzelne kurze Frage nach einer langen Unterhaltung ist nicht zwingend eine kurze Anfrage; Systemprompt, Tool-Schemata, Historie und Tool-Ergebnisse können im Request dominieren. Zwei Requests mit gleicher ausgewiesener Tokenzahl müssen nicht gleich teuer sein, wenn sie sich in wiederverwendetem Präfix, Inhalt, Ausgabebudget oder aktuellem Cache-Zustand unterscheiden. Für Hermes liegen aus dieser Serie keine getrennten Werte für Komprimierung, Wiederholungen, zusätzliche Modellaufrufe und Provider-Fallback vor. Historische LAN-Probleme sind ein möglicher Störfaktor, aber ihr Anteil an diesen konkreten Messpunkten ist nicht gemessen.

### 4.2 VRAM ist ein gemeinsames Budget, keine Pack-Schublade

Dass die Packdatei größer ist als der gesamte GPU-Speicher, erklärt, warum Dateigröße nicht mit vollständiger GPU-Residenz gleichgesetzt werden kann. Gleichzeitig folgt aus der bloßen Größendifferenz **nicht**, wie viele GiB Gewichte dauerhaft im Host liegen: Die Datei enthält unterschiedliche Sektionen; zur Laufzeit gibt es u. a. KV-Cache, Experten-Cache, Drafter, Arbeitsflächen und Reserven.

Die Engine protokolliert für einen Lauf mit 58.719 von ihr ausgewiesenen Prompt-Positionen:

> `a read lends cache slots for a part of 58719 tokens (chunk 21248): its buffers need 5.41 GiB, 0.79 GiB is free and 1.68 GiB of it stays free`

Das belegt **geliehene Cache-Slots für Arbeitsflächen** und den gemeldeten Chunk. Es belegt nicht, dass der Chunk scheiterte, dass genau 5,41 GiB ungeplant fehlten oder dass eine konkrete Quote der TTFT durch Speicher verursacht wurde. Der Request wurde beendet. Die kleine Differenz aus `nvidia-smi` und das freie Budget in diesem Log sind unterschiedliche Zähler zu unterschiedlichen Zeitpunkten.

Bei elastischer KV-Belegung findet sich außerdem:

> `elastic KV: 62872 cells backed (+348 MiB), the expert cache 8781 -> 8519 slots`

Eine weitere Zeile meldet `62872 -> 58972` KV-Zellen, während der ausgewiesene Experten-Cache `8519 -> 8519` Slots behält. Damit ist eine **Konkurrenz um Speicher** belegt, aber kein dauerhaftes Hin-und-her-Verdrängen. Wiederholte Cache-Miss-Kaskaden, VRAM-Spitzen und Auswirkungen auf andere Anfragen bei dieser Speicherbewegung wurden nicht quantifiziert. Für den Langkontext zählt nicht nur, ob Speicher im Leerlauf frei ist, sondern welche Belegung während Prefill, Decode und parallel aktiven Sitzungen zusammenfällt.

### 4.3 Experten: Viele Treffer sind nicht dasselbe wie wenig Wartezeit

In den betreffenden Decode-Logs lagen Trefferquoten überwiegend zwischen **98,9 und 99,4 %**. Für **0,1–0,3 %** der gerouteten Experten nennt das Log Zugriffe über PCIe oder von einer anderen GPU; hier war nur eine GPU im Einsatz. Die Trefferquote ist eine Quote von Zugriffen, keine Aufteilung der Wandzeit. Wenige Zugriffe können auf dem kritischen Pfad liegen, oder sie können sich mit anderer Arbeit überlappen. Aus den Logzeilen lässt sich nicht ableiten, dass alle Misses auf der CPU gerechnet wurden, oder dass die CPU im gemessenen Prefill der dominante Engpass war.

Der Xeon besitzt AVX-512-Grundfunktionen, aber weder VNNI noch VBMI. Bestimmte schnelle CPU-Expertenpfade dieses Builds sind damit nicht verfügbar; das ist eine Einschränkung für Arbeit, die tatsächlich auf diese Pfade fällt. Ein früheres Log meldete außerdem **13,33 GiB** fixierten Hauptspeicher für `FileExpertSource`; die PLE-/n-Gram-Tabelle lief im RAM-Modus und wurde mit rund **10,7 GiB** beschrieben. Daraus folgen Speicheranforderungen, nicht automatisch ein nachgewiesener RAM-, SSD- oder PCIe-Stau. Diese Größen sind keine vollständige oder addierbare Speicherbilanz.

### 4.4 Spekulatives Decode hat ein eigenes Kostenprofil

Der DFlash2-Drafter schlägt Fortsetzungen vor, das Zielmodell prüft sie. Akzeptanzquote, Anzahl übernommener Tokens pro Prüfschritt, Kosten des Draftings und Kosten der Prüfung sind unterschiedliche Größen. Eine Einzelmessung mit 52 % Akzeptanz erklärt nicht, ob bei einer anderen Aufgabe mehr oder weniger Netto-Ausgabe pro Sekunde ankommt. Spekulationsvorteile nach dem Prefill beseitigen auch nicht die vorgelagerte Wartezeit bis zur ersten sichtbaren Ausgabe. Für die Kombination aus kurzen und langen Prompts, realer Antwort, Reasoning und unterschiedlicher Ausgabelänge fehlen zusammenhängende Daten, die Draft-Kosten, Akzeptanz und Timing pro Fall zuordnen.

### 4.5 Repertoire und Konverter begrenzen, was mit „Qwen4“ verglichen werden kann

- **Pack lädt ≠ Anfrage ist rechenbar.** Bei getesteten Packs führte ein konkreter FP8-Pfad (`fp8_a8_gemm requires sm_89 or higher`) auf `sm_86` zum Inferenzabbruch. Das ist ein Befund zu diesem Pack und Kernelpfad, kein Nachweis, dass jedes NVFP4-Format auf Ampere grundsätzlich unmöglich oder IQ3_XXS die einzig lauffähige Qwen4-Quantisierung ist.
- **Andere Pack-Repräsentation ≠ gleichwertiger Vergleich.** Quantisierung der Gewichte, einzelne Tensorformate, Konvertierung, `int8`-KV und Drafter können sich gleichzeitig unterscheiden. Ohne Vergleich auf identischen Aufgaben lässt sich ein Qualitäts- oder Geschwindigkeitsunterschied keinem davon zuordnen. Das Inkling-spezifische Problem mit erlaubten Down-Expertentypen ist **kein belegter Qwen4-Befund**.
- **Historischer MTP-Konverterfehler.** Im Qwen4-Pfad wurde `unexpected drafter expert shapes [256, 1024, 2048] [256, 2048, 512]` beobachtet. Ein Community-Bericht beschreibt dafür im damaligen Konverter fest erwartete Flash-Next-Dimensionen und für einen separaten `--one-copy`-Fall fehlende kopierbare MTP-Hyper-Connection-Tensoren.[2] Daraus folgt nicht, dass heute kein MTP-Pack vorliegt: Die Datei existiert. Für das aktive DFlash2-Setup belegt sie jedoch keinen Leistungsvergleich.
- **Gemeinschaftsmessungen sind Kontext, keine lokale Referenzkurve.** Issue #8 nennt IQ4_XS auf einer RTX 3060 12 GB mit rund 3,1k Eingabe-Tokens/s und etwa 69 Decode-Tokens/s.[1] Issue #10 betrifft zwei RTX 3060; der dortige Fehler `the logits buffer failed` trat bei `kv-resident` **in Verbindung mit GPU-Split** auf.[2] Weder dessen Fehlerbild noch sein berichtetes Kontextlimit lässt sich als Ergebnis für die einzelne A4000 ausgeben.

## 5. Die Antwort muss stimmen: Was bisher tatsächlich geprüft wurde

| Aufgabe | Beobachtung | Reichweite der Aussage |
|---|---|---|
| Ein einzelner künstlicher Marker in **49.609 Prompt-Tokens** | Exakt und ohne Zusatz wiedergegeben; **13,5 s für den gesamten nicht-streamenden Request**. | Belegt Wiederfinden in genau diesem Text. Keine TTFT und kein Nachweis für Synthese, widersprüchliche Quellen oder mehrere Positionen im Dokument. |
| Einkauf und Teilverkauf von Äpfeln | Endwert **24 €**, wenn alle Einkaufsausgaben den bisherigen Einnahmen gegenübergestellt werden. | Korrekt für die gemeinte Lesart. „Gewinn auf die verkaufte Ware“ wäre eine andere Frage; verbliebener Bestand illustriert, warum der Prüfschlüssel die Lesart benennen muss. |
| Drei Kisten und drei Gewichtsbedingungen | **12,5 kg** für Kiste B, mit einer stimmigen Probe. | Eine kurze algebraische Aufgabe. Keine Aussage über die allgemeine Genauigkeit oder über Logik bei langem Kontext. |

Diese drei Fälle zeigen **keinen reproduzierten Qualitätsdefekt**, aber genauso wenig beweisen sie gute allgemeine Antwortqualität. Die ursprünglichen Prüfer waren teils einfache Zeichenketten-Suchen; ein falsches Endresultat mit der richtigen Zahl an anderer Stelle hätte damit als Treffer zählen können. Die konkreten Antworten wurden separat betrachtet. Ein Abgleich mit höherer Gewichtspräzision, anderen KV-Formaten oder identischen Requests ohne Drafter fehlt. Ein Qualitätsverlust durch Quantisierung oder Langkontext ist folglich **offen**, nicht bewiesen.

### Was „richtig“ in diesem Projekt heißen kann

Die folgenden Beispiele grenzen das Problem ein; **sie sind Szenarien, keine auf diesem System beobachteten Fehler**.

| Szenario | Sichtbarer Erfolg | Stiller Misserfolg, den eine Tempozahl nicht erkennt |
|---|---|---|
| Langes Änderungsprotokoll | Die Endaussage verwendet den zuletzt gültigen Wert und den passenden Geltungsbereich. | Das Modell erinnert sich korrekt an einen früheren Wert und verkauft ihn als aktuell. |
| Fachfrage mit verstreuten Belegen | Ergebnis, Zahlen, Einheiten und notwendige Einschränkungen ergeben sich zusammen aus dem Text. | Jede Einzelangabe klingt plausibel, ist aber dem falschen Zeitraum, Gerät oder Dokument zugeordnet. |
| Fehlerdiagnose aus Logs | Die Schlussaussage unterscheidet beobachteten Fehler, wahrscheinliche Ursache und fehlenden Beleg. | Ein Treffer auf eine bekannte Fehlermeldung wird zur sicheren, aber falschen Diagnose erklärt. |
| Auftrag mit engem Ausgabebudget | Der Stream enthält am Ende die vollständige geforderte Antwort im richtigen Format. | Zeit bis zum ersten Text ist niedrig, aber das Budget endet im Reasoning oder vor dem Ergebnis. |
| Widerspruch oder fehlende Information | Die Antwort benennt den Widerspruch oder grenzt klar ein, was nicht ableitbar ist. | Das Modell erfindet eine eindeutige Antwort, die ein oberflächlicher Formatprüfer akzeptiert. |

## 6. Offene Abgrenzungen für die Weitergabe

| Frage an den Befund | Derzeitiger Stand |
|---|---|
| Wie viel der Wartezeit ist tatsächliches GPU-Prefill? | Nicht getrennt gemessen. Der größte klientseitige Einzelwert war 15,70 s bis zum Content-Chunk. |
| Was sieht der Nutzer unter Parallelbetrieb? | Keine vergleichbaren Serien für Warteschlange, Ausreißer, Abbruchquote oder Konflikt zwischen langer Eingabe und kurzer interaktiver Anfrage. Kein belastbares p50/p95. |
| Ist das langsame Ende ein Speicher-, CPU-, GPU- oder Streamproblem? | Cache-Speicherbewegung ist belegt; der Anteil der jeweiligen Ursache an der Wandzeit nicht. |
| Ist ein langer Prompt tatsächlich vollständig und nützlich verarbeitet? | Einzelner Abruf bei knapp 50k korrekt; separate Laufzeitreferenzen bei rund 91k und 182k. Geladenes 1M-API-Limit allein beweist weder nutzbare Länge noch vollständige Verarbeitung bis zur Endaussage. |
| Ist die Ausgabe schnell, vollständig und richtig im **selben** Test? | Noch keine repräsentative gemeinsame Messung. Die Längenserie prüfte Geschwindigkeit, die Qualitätsbeispiele prüften jeweils enge Einzelaspekte. |
| Sind kurze und lange Decode-Zahlen fair vergleichbar? | Nein. Unterschiedliche Nenner, Ausgabemengen, Prompts und Messpunkte; die bisherige Spanne ist keine nachgewiesene Instabilität innerhalb eines kontrollierten Workloads. |
| Wie groß ist das nutzbare Fenster im echten Client? | Früher aus Hermes-Konfiguration ausgelesenes Budget: 92.160 Tokens. Nicht als aktuell wirksam verifiziert; Serverlimit und effektive Clientgrenze sind verschiedene Werte. |

**Problembeschreibung in einem Satz:** Qwen4 auf Basalt kann auf der einzelnen A4000 lange Eingaben mit hohem Durchsatz verarbeiten, lässt den Nutzer in der vorhandenen Messung aber bei knapp 59k Prompt-Tokens fast 16 Sekunden auf den ersten sichtbaren Text warten; offen ist, wie sich diese Zeit zusammensetzt und ob bei realistischen langen, mehrstufigen Aufgaben zugleich schnelle sichtbare Ausgabe, stabile Laufzeit und eine richtige, vollständige Schlussaussage erreicht werden.

**Lokale Primärbelege:** Bench-Skripte `qwen4_bench.py` und `qwen4_quality.py` aus dem Messlauf; Engine-Log `/root/.cache/basalt/31c550067a4ac4bd/engine.log`; Laufzeitabfrage von Dienst, Config, `/v1/models`, Dateigrößen und `nvidia-smi`. Die oben enthaltenen Auszüge und Zahlen sind so aufgeführt, dass der Bericht auch ohne Zugang zu diesen Pfaden verständlich bleibt. Die beiden historischen langen Durchsatzwerte sind ausdrücklich interne Betriebsnotizen, nicht Teil der wiedergegebenen LAN-Serie.

## Sources

[1] https://github.com/dunkman/Basalt-Ampere/issues/8 — Basalt-Ampere #8: Qwen4 auf einer RTX 3060
[2] https://github.com/dunkman/Basalt-Ampere/issues/10 — Basalt-Ampere #10: Qwen4 auf zwei RTX 3060
