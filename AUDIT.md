# Qualyxus MVP: full audit, 2026-11-24

Commit `0d06b82`. Nothing was changed during this audit. Stage 1 (marked fixed) was done on 2026-11-25; its tests are in `tests/test_safe_verdicts.py`.
Stage 2 (also marked fixed) was done on 2026-11-25; its tests are in `tests/test_true_numbers.py`.
Stage 4 (marked fixed or partly) was done on 2026-11-25; its tests are in `tests/test_platform.py`. The audit's probe script was replaced by the four test files and removed.
Stage 3 (also marked fixed) was done on 2026-11-25; its tests are in `tests/test_real_camera.py`. A11 also needs the plant's PLC program to copy the sequence register to the acknowledge register.
Stage 6 (C9 to C12, C16, and follow-ups to C3, C8, F1, F2) was done on 2026-11-30 and 2026-12-01: everything that can be done without hardware or a plant. Tests in `tests/test_products.py`, `test_reports.py`, `test_part_code.py`, `test_checks.py`, `test_verification.py` and `test_station.py`.
Stage 5 (C2 to C4, C8, C14, C15) was done on 2026-11-30; results in `reports/benchmark_stage5.md`, tests in `tests/test_learning.py` and `tests/test_vision_and_platform.py`.

**Evidence labels**
- **P**: proven by running it (a probe failed, or it was measured)
- **C**: confirmed by reading the code
- **J**: engineering judgement

**Effort:** S = under half a day, M = 1 to 2 days, L = 3 days or more. **HW** = needs hardware or real parts.

**How it was done:** all 140 source files mapped for use; ruff, bandit, vulture, radon and pip-audit on everything; full tests with coverage; the live runtime, inspection, process, PLC, logging, dashboard, console and registry code read; smaller and unused modules covered by the scanners and skimmed, not read line by line. 36 attack probes (29 by behaviour, 7 by inspecting the code), scaling measurements, and 18 imaging conditions plus 9 altered parts on the real model, all on simulated parts.

**Baseline:** 26,263 source lines; 186 tests pass; 53% coverage (32% for the main camera file); about 6,000 lines not used by the runtime, console, dashboard or healthcheck (some are offline tools that are needed).

---

## A. Critical: can give a plant a wrong or missing verdict

| # | Fault | Evidence | Where | Effort |
|---|---|---|---|---|
| ~~A1~~ fixed | **Part detection only works on a plain background.** An empty station with ordinary uneven light counts as "part present", so parts never separate: 0 of 10 detected. No hardware trigger input exists either. | P | `camera_manager.is_part_present` | M |
| ~~A2~~ fixed | **Repeated part number to the PLC.** When one part has no machine cycle, the next number repeats (1,2,3,4,**4**,5). The PLC contract says it changes every time, so a reject can go unnoticed. | P | `_publish_part_verdict` | S |
| ~~A3~~ fixed | **Cameras overwrite each other's verdict.** Without `required_view`, one camera's pass replaces another's reject for the same part. The shipped `config.yaml` has 5 cameras and none marked required. | P | `PartVerdictFuser`, `config.yaml` | S |
| ~~A4~~ fixed | **Old verdicts are sent late.** With the PLC unreachable, each write blocks 3 s; verdicts queue without limit and have no expiry, so a 60 s old verdict is still written, for a part long gone. | P | `_deliver_verdict`, `plc_adapter` | S |
| ~~A5~~ fixed | **Retraining breaks the false-reject guarantee.** It calibrates only on parts scoring under 0.8, so the new limit is too tight: 8.9% of good parts rejected in simulation of the method, while reporting 1% "guaranteed". | P | `good_pool`, `model_registry._retrain` | M |
| ~~A6~~ fixed | **Retraining ignores the number of views,** so six-view false rejects return. It also drops part alignment unless asked. | C | `model_registry._retrain` | S |
| ~~A7~~ fixed | **Unknown product is judged with the default product's model.** A missing recipe should be "not inspected". | P | `StackProvider._build` | S |
| ~~A8~~ fixed | **Two views of one part can link to two cycles.** 0.2 s apart on a 3 s cycle gave m-1 and m-2, so neither part completes. Each view should not link on its own. | P | `alignment.CycleAligner` | M |
| ~~A9~~ fixed | **Parts waiting at shutdown get no verdict.** The PLC thread stops first, then queued inspections are cancelled. | C | `_sync_stop` | S |
| ~~A10~~ fixed | **A typo in config silently removes a safety rule.** `requred_view` loads without complaint, so that view is no longer needed for a pass. Duplicate camera ids load too. | P | `config.py` | M |
| ~~A11~~ fixed | **No verdict handshake.** One register pair, no acknowledgement or sequence buffer: two verdicts within one PLC scan lose the first. Nothing is read back. | C | `plc_adapter` | M |
| ~~A12~~ fixed | **A real camera can be replaced by a fake feed** if `fallback_to_synthetic_on_failure` or an environment variable is set. Off in shipped configs, but the code should not exist in a production runtime. | C | `_capture_loop` | S |
| ~~A13~~ fixed | **A reject that arrives after the timeout is ignored.** The part is already "not inspected", never a pass, but the reject is lost from the verdict. | P | `PartVerdictFuser.add` | S |

## B. High: wrong numbers, lost data, or fails at real scale

| # | Fault | Evidence | Where | Effort |
|---|---|---|---|---|
| ~~B1~~ fixed | **Dashboard counts camera views as parts.** 10 parts with 1 reject shows as 60 parts, 1.7% scrap (true: 10%). Affects the old dashboard, not the new console. Early-warning lead times are inflated the same way on multi-view stations. | P | `process/kpis.py` | S |
| ~~B2~~ fixed | Parts that could not be inspected count as good in the scrap rate. | P | `kpis.py` | S |
| ~~B3~~ fixed | A part with an uninspected view trains the risk model as "good". | P | `store.labelled_dataset` | S |
| ~~B4~~ fixed | Each six-view part counts as 6 labels: retrains every 42 parts, not 250. | P | `service.record_inspection` | S |
| ~~B5~~ fixed | Retraining reloads all history every time: about 147 s of preparation after 30 days, repeated every 13 minutes. | P | `service.retrain` | M |
| ~~B6~~ fixed | **Lost machine cycles leave no record.** A counter jump of 5 gives 1 cycle. | P | `CycleAssembler.feed` | S |
| ~~B7~~ fixed | **A network outage is merged into one cycle:** a 59 s gap became a 61 s "cycle" that feeds health and training. | P | `CycleAssembler` | S |
| ~~B8~~ fixed | Health baseline is the first 100 cycles ever, for life. Maintenance, a new mould or material never resets it. | C | `machine_health`, `console/data` | M |
| ~~B9~~ fixed | Health mixes all machines, and the runtime supports one machine source only. | C | `store.cycle_features`, `main.py` | M |
| ~~B10~~ fixed | **Lighting faults are treated as bad parts.** Uneven light, shadow, reflection, JPEG compression, textured belt and half-in-frame each rejected 20 of 20 good parts. Half-covered, glare, darker and brighter frames pass the image check. No exposure or framing check. | P | `image_quality.py` | M |
| ~~B11~~ fixed | **Model-blind drift raises no alarm.** Scores falling to a tenth of normal pass silently; only upward drift alerts. | P | `monitoring.py` | S |
| ~~B12~~ fixed | **Second rollback returns to the bad model** (v3, then v2, then v3 again). | P | `model_registry.rollback` | S |
| ~~B13~~ fixed | Model file digest is recorded but never checked at load (vision models; joblib ones are signed). | C | `inspection_stack` | S |
| ~~B14~~ fixed | **4.6 GB RAM per 12 MP camera** for the frame buffer, 28 GB for six. | P | `_POOL_SLOTS` | S |
| ~~B15~~ fixed | **5 fps limit at 12 MP** from presence, sharpness and copying on full frames. | P | `part_inspection`, `camera_manager` | M |
| ~~B16~~ fixed | Storage at 12 MP: up to 69 GB per recipe (good pool) and 115 GB per camera (review). Neither obeys the disk monitor. | P | `good_pool`, `monitoring` | S |
| ~~B17~~ fixed | No retention for cycles, inspections, events or audit: about 82 MB a day in `process.db` per line. | P | `store.py` | M |
| ~~B18~~ fixed | Audit check reads the whole log every 10 s: 11 s long after 30 days, 129 s after a year. Needs checkpoints. | P | `console`, `audit_log` | M |
| ~~B19~~ fixed | **Event writer dies on one database error** ("database is locked"), and tracking events in that batch are lost. It restarts only on the next event. | P | `event_logger` | S |
| ~~B20~~ fixed | Events already taken from the queue are lost at shutdown. | P | `event_logger` | S |
| ~~B21~~ fixed | **Random telemetry is written into event records** in default mode: made-up temperature, vibration, lot and shift, then hashed as evidence. | P | `plc_adapter.read_context` | S |
| ~~B22~~ fixed | **Language-model errors are saved as the defect's root cause.** It is on by default and sends every defect to a local server that may not exist. | P | `vlm_gateway` | S |
| ~~B23~~ fixed | One 95 °C reading latches EMERGENCY: all cameras stop until restart. No confirmation, no recovery. | P | `resource_monitor` | S |
| ~~B24~~ fixed | Corrections advise raising hold pressure when the alarm says the check ring is worn, which hides the wear. Old suggestions stay open and contradict newer ones. | C | `prescriptions.py` | M |
| ~~B25~~ fixed | Modbus reads one signal per request (10 round trips per sample); 20 Hz needs under 5 ms each. Use block reads. One failed register drops the whole sample and reconnects. | C | `ModbusCycleSource` | M |
| B26 partly | **Docker image cannot run on a Jetson:** x86 CUDA wheels on an x86-style base. The image has never been built to completion. | C | `Dockerfile`, `requirements.txt` | L |
| ~~B27~~ fixed | Python 3.10 reached end of life in October 2026. 48 advisories in pillow (42), tornado (4) and filelock (2); this scan could not check the CUDA builds of torch, where about 20 were found earlier. | P | `requirements.txt` | L |
| ~~B28~~ fixed | OPC UA has no security policy, certificates or login wiring; bad-quality values are not handled. | C | `sources.py` | M |
| ~~B29~~ fixed | RTSP open and read have no timeout, so a hung stream can hold a thread and the camera. | C | `_open_camera` | S |
| ~~B30~~ fixed | All six views are inspected one after another on one thread, not batched: about 170 ms per part before audit writes. | C | `inspection_executor` | M |

## C. Product and claim gaps

| # | Gap | Evidence | Effort |
|---|---|---|---|
| ~~C1~~ fixed | **The "six faces" in the demo are the same face** (0.90 to 0.94 alike). One model is shared by all views; real faces differ and each needs its own. | P | M |
| ~~C2~~ fixed | Full VisA is 4 of 12 categories. MVTec AD, AD 2 and LOCO not run. *All 12 VisA and all 15 MVTec AD categories now run, 6 for development and 21 held out; AD 2 and LOCO still not.* | C | L |
| C3 partly | Catch rate at the real limit is 35 to 90%, the main AI weakness. *Now measured on 21 held-out categories: mean 0.85, median 0.95, with 2.1% of good parts rejected against a 1% target (see below).* | P | L |
| C4 partly | Early warning is weak: 16 of 60 episodes, median lead zero. *Measured against its ceiling; a look-ahead model failed in the closed loop and is not used.* | P | L |
| C5 | No industrial camera support: GigE Vision, USB3 Vision, GenICam, hardware trigger, strobe, exposure control. | C | L, HW |
| C6 | No FOCAS, MTConnect, Siemens S7, EtherNet/IP or PROFINET; no accelerometer; 20 Hz only. | C | L, HW |
| C7 | Never run on a real PLC, Jetson, camera or line. No run longer than minutes. | C | HW |
| C8 partly | Several hundred good parts needed, plus 600 or more to calibrate six views. Competitors claim 20 to 30. *Measured: about 100 for the false-reject target, several hundred for the full catch rate; PatchCore now trains and calibrates on all of them.* | P | L |
| C9 partly | No operator screens for changeover, training, calibration, review or approving a model; all command line. `set_recipe` has no caller. *Products tab: changeover, collecting good parts per view, training on the station, promoting; approved retraining now runs by itself. Recalibration on the line's own parts is a console job too; taught images that look unlike the rest are flagged for a person to check.* | C | L |
| ~~C10~~ fixed | No part-code reading (barcode, DataMatrix), so part identity is inferred from time. *A camera with `read_code` reads DataMatrix, QR, Code 128 and others (zxing-cpp) from the inspected image; the code goes with the verdict into the audit trail, exports and MES, a part is found by its code, and a missing, invalid or repeated code can reject the part. Tested on generated codes on rendered parts, not on real marked parts.* | C | M |
| C11 partly | No measurement or gauging, and no logical checks (count, presence, position). *Rule checks per product and view: presence, count, position, caliper measurement and template match, with areas that follow the part; any failure rejects the part by name; every value is kept, summarised with Cpk and exported. Lengths are in mm only once a scale is set (C13); no OCR.* | J | L |
| ~~C12~~ fixed | No gauge study (MSA), limit samples or daily check-part routine, which IATF 16949 plants expect. *Check-part runs of good parts and limit samples (critical alarm when a limit sample passes, warning when due) and an attribute gauge study (repeatability, effectiveness, miss and false-alarm rates, kappa, AIAG limits, printable), run from the console and recorded in the audit trail. Not yet tried with real parts and appraisers.* | J | M |
| C13 | Pixel sizes are not calibrated to mm, so "smallest defect" cannot be stated. | C | M, HW |
| ~~C14~~ fixed | Defect naming is unused: everything shows as "Anomaly". | C | M |
| ~~C15~~ fixed | Reviewed parts are not fed back automatically; a command must be run. | C | M |
| C16 partly | No SPC export, shift report, MES or ERP link. Compliance reports exist but nothing calls them and they are untested. *Shift report (printable, kept for every finished shift), parts and machine-cycle CSV, every part's result pushed to an MES (signed, none lost while it is down) or pulled by token. Not yet: Q-DAS DFQ, OPC UA or MQTT results for MES.* | C | M |
| C17 | No Jetson or TensorRT build, and no benchmark. | C | L, HW |
| C18 | Mechanical design not reviewed: no CAD in the repo. | C | HW |

## D. Security

| # | Fault | Evidence | Effort |
|---|---|---|---|
| ~~D1~~ fixed | No HTTPS on the dashboard, console or API. | C | M |
| ~~D2~~ fixed | Console token accepted in the URL (history, logs); cookie not marked secure; one shared token, no per-person login. | C | S |
| ~~D3~~ fixed | A removed or demoted user keeps their role for up to 8 hours. | C | S |
| ~~D4~~ fixed | Anyone can lock an account by failing 5 times; lockout resets on restart. | C | S |
| ~~D5~~ fixed | Model promote, rollback and approve take any name as `--by`, and approvals are not in the audit chain. | C | M |
| ~~D6~~ fixed | The same person can approve and close an action; no reason needed. | C | S |
| ~~D7~~ fixed | MQTT is on by default, unencrypted on port 1883, with no login; the buffer is lost on restart. | C | S |
| D8 partly | Audit key defaults to the same disk as the log. | C | S |
| ~~D9~~ fixed | Model downloads are not pinned to a revision; no hashes in requirements. | P | S |
| ~~D10~~ fixed | No backup or restore for databases, keys, models or audit. | C | M |
| D11 partly | No protection for data at rest; images may be sensitive for defence customers. | J | M |

## E. Reliability and operations

| # | Fault | Evidence | Effort |
|---|---|---|---|
| ~~E1~~ fixed | No soak test ever finished. | C | S |
| ~~E2~~ fixed | No systemd service or install path except Docker. | C | S |
| ~~E3~~ fixed | Healthcheck passes if any one camera works; Docker checks only the API port. | C | S |
| ~~E4~~ fixed | Two capture threads can briefly run for one camera after a restart, and the old part visit carries over. | C | S |
| ~~E5~~ fixed | The camera "sync" does not synchronise anything; it can only delay frames 50 ms. Remove it. | C | S |
| ~~E6~~ fixed | Two MQTT stacks and two event paths. One event stream endpoint never sends data. | C | M |
| ~~E7~~ fixed | CSV files pile up per camera session: 100+ in `data/events` already. | P | S |
| ~~E8~~ fixed | Full-disk image writes fail silently (`cv2.imwrite` result ignored) in the review queue and good pool. | C | S |
| ~~E9~~ fixed | Review queue and good pool list their folders on every add, slowing inspection as they grow. | C | S |
| E10 partly | Shared singletons (`FactoryManager`, `EventLogger`, `ConfigVault`) make tests leak state. | C | L |
| ~~E11~~ fixed | Time handling: mixed naive UTC, local and monotonic; events and telemetry still use the system clock. | C | M |
| ~~E12~~ fixed | No structured logs, metrics endpoint or alert delivery (email, SMS, andon). | C | M |
| ~~E13~~ fixed | Simulator cycle ids repeat after a restart, mixing old and new data. | C | S |
| E14 | WSL crashes under heavy GPU training; the laptop clock steps back 0.65 s every 32 s (handled). | P | Environment |

## F. Code quality

| # | Fault | Evidence | Effort |
|---|---|---|---|
| F1 partly | 53% coverage (71% after stage 6, with a test that runs the whole station); 32% on `camera_manager`, 17% on `event_logger`, 14% on `disk_monitor` and `mqtt_bridge`, 0% on `healthcheck` and `bundle`. | P | L |
| F2 partly | `camera_manager.py` is over 1,800 lines; `_inspect_part` has complexity 61, `_render_operations` 82. | P | L |
| ~~F3~~ fixed | 41 places ignore errors silently. | P | M |
| ~~F4~~ fixed | Unused code: old YOLO tools, RCA and compliance generators, `infer_live`, `tracker`, `action_verifier`, `outcome_evaluator`, federated learning, Triton kernels. Delete or finish. | P | M |
| ~~F5~~ fixed | 11 of 18 scripts are unmaintained stress scripts, outside the test run. | J | S |
| ~~F6~~ fixed | Root clutter: `deep_check.py`, `find_imports.py`, `strip_bom.py`, `actual_installed.txt`, empty `qualyxus.db` and `codebase_analysis.txt`. | C | S |
| ~~F7~~ fixed | `docs/` describes the old YOLOv8 product and 10-line scaling that does not exist. Misleading if shared. | C | S |
| ~~F8~~ fixed | No LICENSE file. | P | S |
| ~~F9~~ fixed | Unused imports (19), unused variables (5), zip without strict (15), naive dates (9). | P | S |
| F10 partly | No type checking; GitHub CI result unknown; tests need downloaded models. | C | M |
| ~~F11~~ fixed | Misleading names and claims in comments ("Guarantees 100% transaction compliance", "opcua_compatible: True" from a placeholder). | C | S |
| ~~F12~~ fixed | Two dashboards overlap; the old one has the wrong KPIs (B1). Move approvals into the console and retire it. | J | L |

## Found while fixing stage 2

- **Setting corrections alone can raise scrap.** With B24 fixed for single settings only and repair requests ignored, simulated scrap rose on 2 of 3 seeds (12.4% to 19.8%, 5.2% to 15.4%). Now no correction is suggested while any component is drifting; with requests ignored, scrap then equals the untouched machine.
- **The earlier simulated scrap reduction (79% to 93% on the same 3 seeds) came mostly from settings that hid wear.** With repairs done 50 cycles after a request: 68%, 75% and 49%. Repairs do most of it. Simulation only, ideal vision (`--vision oracle`); rerun: `python scripts/simulate_closed_loop.py --vision oracle --seed 11`. With rendered camera images and PatchCore, as in the README: 50%, 63% and 52% (seeds 11, 23, 37), and early warning in 32 of 244 episodes.
- A baseline assumes the first 100 cycles after a reset are healthy. After a repair someone must reset it (`python -m src.process.baseline`), or the repair request comes back.
- A Modbus or OPC UA source that stays down produces no cycle, so its lost cycles are recorded only when it returns.

## Limits that remain after stage 3

- **A shadow or reflection lying only on the part** cannot be told from a defect: it is still rejected (B10). Every other lighting condition of the audit is now a camera fault.
- **The PLC trigger is polled** (tens of milliseconds), so it suits parts at rest. Camera-level triggering needs C5 and hardware.
- **Without a reference image**, a part that reaches the edge of the frame, or a patterned belt, is not handled by part detection: learn the empty station or use the trigger.
- **Batching six views saves about 18%** on the laptop GPU (148 ms against 180 ms), less than hoped: the models, not the batching, are the cost.
- **12 MP is measured on enlarged simulated frames**, not on a 12 MP camera: presence under 10 ms, inspection checks under 0.2 s a view without the neural network.
- **OPC UA encryption** is wired and checked for configuration errors, but has not been run against a secured server.
- Views are grouped by time (`process.view_spread_s`): on a line where parts arrive closer together than the cameras' spread, use the trigger or part ids.
- A model calibrated before stage 3 keeps only the old focus and noise checks until it is recalibrated.

## Limits that remain after stage 4

- **D8, D11:** the software warns when the audit key is on the log's disk, and creates files for its own account only. Separate storage and disk encryption are for whoever installs the box.
- **B26:** the PC image builds (12 GB) and runs the six-view station on its CPU: healthy, 24 parts judged correctly, audit trail intact, clean stop in 2 s, files private to the service account. Its GPU was not tried, because this laptop's Docker has no NVIDIA Container Toolkit. `Dockerfile.jetson` is written but has never been built or run on a Jetson.
- **B27:** Python 3.12, all requirements pinned with hashes; pip-audit finds no known vulnerabilities (torch and torchvision cannot be checked against PyPI).
- **E10:** shared services are reset between tests, but are still process-wide.
- **E1:** 90 minutes on the laptop GPU, simulated: 879 parts, every machine cycle but the one in progress got one verdict, none not inspected, no demo defect passed, audit intact, no errors. Memory rose 33 MB an hour after warm-up (1.92 to 1.93 GB over the last 50 minutes); threads and files constant. It also showed 1.8 GB an hour of saved images: raw frames are now off by default and evidence images have a 20 GB limit. A run of days has not been done.
- **E14:** a property of the development laptop.
- **F1:** coverage rose but not to a target; capture from a real camera is still only exercised by the long runs.
- **F2:** the camera code is now six files and `_inspect_part` is split up. `_capture_loop` and the event logger are still long.
- **F10:** types are checked for the process, telemetry, console, operations, system and audit code, without strict handling of missing values. Tests still need downloaded backbones. The CI result on GitHub has not been looked at.
- **F8:** the licence file says all rights reserved, under the founder's name. Change it if a company is to hold the rights.
- **Removed:** the Streamlit dashboard, RCA, ESG, compliance-report, federated-learning and old YOLO tools (about 14,000 lines). They are in git history before this stage.
- The console's sign-ins are kept in memory: restarting it signs everyone out.

## Limits that remain after stage 5

- **C3, the 1% promise:** over the 21 held-out categories, 19 of 918 good parts were rejected (2.1%), within 1% on 12 of 21. Most of it is MVTec, where the good test images score higher than the training ones (carpet, leather, grid, wood, zipper: the level moved, the ranking did not, AUROC 0.99 to 1.00). On a line that is drift: the score monitor must watch it and the model be recalibrated on the line's own parts.
- **C3, Dinomaly on small products:** it calibrates on a fifth of the good images, 10 to 63 on MVTec, too few for 1%. Carpet: every defect separated from every good part, yet 4 of 28 good parts rejected. Validation still picks it in 19 of 21 categories, because it ranks best.
- **C3, choice by validation** missed once: on screw it picked PatchCore (0.18 caught) over Dinomaly (0.87).
- **C3, hardest products:** macaroni (0.31 held out, 0.04 in development) and screw. Tiles with leave-one-out were not tested: they need about 9 GB of RAM at peak, more than the laptop has. Ensembles not run.
- **C8, flagging unusual images:** training now lists taught images that look unlike the rest. Taking them out is no cure for too few: on pcb1, 25 images caught 0% with them and 80% without, but then rejected 20% of good parts (50 images: 4% and 0% against 72% and 13%). They are flagged so a person checks each was a good part.
- **C8:** 10 to 25 good parts is not usable (31% good parts rejected on candle, or nothing caught when one unusual good image sets the threshold). Below 99 images 1% cannot be promised. "20 to 30 parts" must not be claimed. An unusual training image should be flagged for a person to check.
- **C4:** on the simulator, one cycle ahead: 33 of 125 defect episodes flagged by the product, 53 by a 10-cycle look-ahead model, 68 by the simulator's own defect probability (the ceiling), at 5% of quiet cycles flagged. The look-ahead model gave no gain in the closed loop and broke its alarm budget, so it is not used. Simulation only.
- **F1, F2 (stage 6):** a station test runs capture threads, the simulated machine, part detection, real models, PLC heartbeat, audit chain, teaching and a clean stop together. The console's routes are split by area (create_app complexity 80 to 26). Still over 20: the capture loop (24), the event logger's transaction (34), the dataset tool and the resource monitor's policy.
- **C14, C15:** reviews are taken up every 10 minutes: each becomes an audit for the process model, a named defect becomes an example for its product, and with 5 examples each of two types a naming model is trained and offered as a shadow for a person to promote. Escapes raise a critical alarm. Retraining the pass/fail model still needs a person's approval. Not yet used by a real operator.

## What held up

- Across 18 imaging conditions the model passed **no defective part** (0 of 360): it failed by rejecting good parts.
- Rotation to 90° and 180°, 60 px shift and ±20% brightness: no false rejects. 30° rotation and 30% darker: a few parts flagged as camera faults.
- 9 altered parts (missing hole, missing rib, 1 px scratch, wrong part): 20 of 20 rejected each. These are easy, clean simulated images, so expect much less on real parts.
- Audit tamper detection, heartbeat logic, model signing and offline running all passed their tests.

## Recommended order

1. **Stage 1: safe verdicts** (A2 to A7, A9 to A13): about a week.
2. **Stage 2: true numbers and data** (B1 to B9, B11 to B13, B18 to B24): about a week and a half.
3. **Stage 3: ready for a real camera** (A1, A8, B10, B14 to B17, B25, B28 to B30, C1): about two weeks.
4. **Stage 4: platform** (B26, B27, D, E, F): about two weeks.
5. **Stage 5: AI strength** (C2 to C4, C8, C14, C15): done 2026-11-30; C3, C4 and C8 improved and measured, not solved.
6. **Stage 6: what the software can do without hardware** (C9 to C12, C16): done 2026-12-01.
7. **With funding or hardware** (C5 to C7, C13, C17, C18).

No audit finds everything. These are the faults found with the methods above; real hardware will reveal more.
