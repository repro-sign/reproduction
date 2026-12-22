# Thakuria et al. 2025, ISL recognition with YOLOv5: reproduction

**Paper ID:** `fdc4a4e919cffb944cbf7d61ffb614f42897092c`

**Citation:** B. Thakuria, S. Roy, and B. Ganguly, "Deep Learning Aided Vision Based Indian Sign Language Recognition for Human-Robot Interaction," in 2025 IEEE 4th Conference on Applied Signal Processing (ASPCON), 2025, pp. 284-288, doi: 10.1109/ASPCON66877.2025.11389708.

**Paper:** https://doi.org/10.1109/ASPCON66877.2025.11389708 · **Code/artifacts:** none released by the authors (search below); the attempt runs the framework the paper names, [ultralytics/yolov5](https://github.com/ultralytics/yolov5) at `725b922eb16cddd396471b5a0148297b29143962`.

**Preference level:** 3

The authors released no code (see the source search below). The attempt runs the public framework the paper names, ultralytics/yolov5 at the pinned commit `725b922`, unpatched, through its own `train.py` and `val.py`, with this attempt's own container (`Dockerfile`), `data.sh`, `run.py`, `top1.py` and `modal_app.py` around it. Every setting the paper does not state is a recorded guess. The assignee decided level 3 on 2026-12-21.

**Pipeline status:** `complete` — all five in-scope targets were produced by the seed-0 run `train-s0-001`.

**Numerical agreement:** `does_not_agree` — none of the five in-scope values equals the published value at the paper's printed precision (see Results).

Basis, declared on 2026-12-18 before any score was seen: a produced value agrees when it equals the published value after rounding to the paper's printed precision (Precision, Recall, mAP50: 3 decimals; mAP50-95: 2 decimals; Table I accuracy: 2 decimals in percent), over the five in-scope targets. Copied literature rows are not rerun, so Table I's ranking cannot be assessed. The test split used has 507 images and 176 classes, not the paper's 505 and 196 (deviation `dataset-count-mismatch`, accepted at the data gate before any run that used the data). This is a numerical comparison only; a reviewer decides its scientific meaning. On 2026-12-20 the assignee decided not to recompute an exact accuracy from the saved predictions.

**Comparability note** (a note, not a verdict): Pairs are produced on the data actually available (Roboflow v1 as exported). The setup differs from the paper's stated one as listed in the deviation entries (+2 train and +2 test images, 195 vs 196 classes, 176 classes present in the test labels). Comparability is not judged from the values; the differences are recorded for Team C. This note was written on 20 Dec after the seed-0 values were known; the data deviations it cites were recorded on 18-19 Dec, before any run that used the data.

**Attempt date:** 2026-12-18 to 2026-12-21.

## Reproduction agents

| Agent ID | Model and version | Agent application | Contribution | Attribution evidence / unknowns |
| --- | --- | --- | --- | --- |
| `reproduction-agent` | Opus 5.5 (`claude-opus-5-5`) | Claude Code 2.1.352 (18 Dec), 2.1.353 (from 19 Dec) | Ingestion, targets, source search, data and ethics gating, container, data, training and evaluation entry points, execution of every run (build-001 to train-s2-001), result collection, report | Session system context names the model; `claude --version` printed 2.1.352. A transcript check on 2026-12-21 found one session acting on this folder, every message from `claude-opus-5-5`; its harness metadata reads 2.1.352 on 18 Dec and 2.1.353 from 19 Dec. |

## Scope and target contract

The queue asks for "Table 1, plus the numbers in the first paragraph of III. RESULTS AND DISCUSSION". The assignee fixed the scope at exactly eight targets before any run (gate `target-scope-assigned`).

| Target ID | Paper location | System | Split | Metric | Published | In scope |
| --- | --- | --- | --- | --- | ---: | --- |
| `table1-sarma-yolov3-accuracy` | Table I | Sharma et al. [20], YOLO-v3 | cited study | cited accuracy | 93.00 % | no (copied) |
| `table1-raj-yolov5-accuracy` | Table I | Raj et al. [27], YOLO-v5 | cited study | cited accuracy | 94.76 % | no (copied) |
| `table1-dias-mediapipe-accuracy` | Table I | Dias et al. [9], Mediapipe | cited study | cited accuracy | 85.00 % | no (copied) |
| `table1-proposed-accuracy` | Table I; abstract; §III-B | Proposed YOLOv5x | test (505 images, 196 classes) | YOLOv5 val.py recall × 100 (guess `accuracy-as-recall`) | 96.70 % | yes |
| `s3-precision` | §III ¶1 | Proposed YOLOv5x | test | val.py P | 0.927 | yes |
| `s3-recall` | §III ¶1 | Proposed YOLOv5x | test | val.py R | 0.967 | yes |
| `s3-map50` | §III ¶1; abstract | Proposed YOLOv5x | test | val.py mAP@0.5 | 0.985 | yes |
| `s3-map50-95` | §III ¶1 | Proposed YOLOv5x | test | val.py mAP@0.5:0.95 | 0.64 | yes |

val.py reports P and R at the confidence that maximises the class-mean F1, averaged over classes present in the split; mAP uses 101-point interpolation. Not targets: 2.13 FPS (abstract), about 10 ms / 99 FPS (§IV), the 76.2 % real-time webcam accuracy (it would need new participants), and the Fig. 4 IoU histogram and confusion matrix.

Table I's accuracy is never defined. It equals the published recall at the printed digit, and the abstract calls 0.967 "classification accuracy", so the target uses val.py recall (gate `target-accuracy-identity`, decided before any run). Per-image top-1 accuracy (highest-confidence detection after val.py's NMS against the single label; no detection counts as wrong) is logged as extra evidence only.

**Copied baselines.** The three literature rows are not rerun. Table I's caption says all rows were tested on ISL dataset [24], which is dated Aug 2024. From the cited papers' abstracts (all closed access, read 2026-12-18 via OpenAlex): [20] is by Sarma et al. (2021), on 16 webcam-captured static signs and 7 video signs, with 95.7 % static and 93.1 % dynamic accuracy; [27] (January 2023) reports 95.66 % for a YOLO group (no version named) and 94.76 % for a CNN group; [9] (January 2025) reports 92.69 % for alphabets and 85 % for numerals 1-10.

## Source provenance

| Artifact | Canonical source | Pinned revision / SHA-256 | Role |
| --- | --- | --- | --- |
| Paper PDF | https://doi.org/10.1109/ASPCON66877.2025.11389708 | `b3a2c1533dc4648268baedce94d4d6c72b16f0cfb4cc6ea83ef9a5c4a4517c80` | Targets and protocol (platform PDF, not committed) |
| YOLOv5 framework | https://github.com/ultralytics/yolov5 | `725b922eb16cddd396471b5a0148297b29143962` (2025-09-21) | Train and evaluation code |
| ultralytics package | https://pypi.org/project/ultralytics/8.3.203/ | `ultralytics==8.3.203` (uploaded 2025-09-22) | Dependency of that commit |
| COCO-pretrained weights | https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5x.pt | `9f27a794fa0308e2606f90565164571d6f0a0ba18a3ce2e5e5d323b71c157859` | Initialisation |
| Base image | ghcr.io/sign-language-processing/reproduction | `sha256:305b6165d306192996358ca312d9a751fa409f43063a76dc7758880a8f905291` | Container |
| Dataset [24] | https://universe.roboflow.com/mukes/isl-p4m49 | version 1; hashes recorded at population | Data |
| Precedent | https://github.com/repro-sign/reproduction/pull/50 | `e9811e299134f0b327153de04fbc6cd2e96001e0` | Approach only (not merged) |

**Search for author code (2026-12-18).** None found. Details are in `reproduction.json.source_search`:
- The PDF has no code, supplement or data statement.
- IEEE Xplore blocks automated fetching; Crossref, OpenAlex and Semantic Scholar list no code or supplement.
- GitHub user and repository searches, general web search, Zenodo and Hugging Face found nothing by the authors.
- The third author's faculty page has no code links.
- The group's earlier YOLOv5 paper [7] is closed access, with no code.
- [10] is from a different group; its open PDF has no code link, and its settings belong to another dataset and model.

**Pins.** The commit is the last master commit on or before 2025-09-22, the access date cited for [24]; the package is its last release on or before that date.

## Results

All in-scope values come from `train-s0-001` (seed 0, 100 epochs, `best.pt` from epoch 66 by fitness on valid), evaluated with `val.py --task test` (conf 0.001, NMS IoU 0.6, 640 px, FP32) on the v1 test split: 507 images, 176 classes present. The raw output is the `all` row in `train-s0-001-console` (`all 507 507 0.905 0.986 0.989 0.679`). val.py prints 3 significant digits, so the accuracy is known only to 98.55–98.65 %, an interval that excludes 96.70 %.

| Target ID | Paper location | System | Dataset/split | Metric + version | Original | Reproduced | Difference | Terminal reason / evidence |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `table1-sarma-yolov3-accuracy` | Table I | [20] | cited study | cited accuracy | 93.00 | not produced | | `copied_baseline` |
| `table1-raj-yolov5-accuracy` | Table I | [27] | cited study | cited accuracy | 94.76 | not produced | | `copied_baseline` |
| `table1-dias-mediapipe-accuracy` | Table I | [9] | cited study | cited accuracy | 85.00 | not produced | | `copied_baseline` |
| `table1-proposed-accuracy` | Table I | YOLOv5x | v1 test | recall × 100, yolov5@725b922 | 96.70 | 98.6 | +1.9 | `train-s0-001`; does not agree at 2 decimals |
| `s3-precision` | §III | YOLOv5x | v1 test | P, yolov5@725b922 | 0.927 | 0.905 | −0.022 | `train-s0-001`; does not agree |
| `s3-recall` | §III | YOLOv5x | v1 test | R, yolov5@725b922 | 0.967 | 0.986 | +0.019 | `train-s0-001`; does not agree |
| `s3-map50` | §III | YOLOv5x | v1 test | mAP@0.5, yolov5@725b922 | 0.985 | 0.989 | +0.004 | `train-s0-001`; does not agree |
| `s3-map50-95` | §III | YOLOv5x | v1 test | mAP@0.5:0.95, yolov5@725b922 | 0.64 | 0.679 (0.68 at 2 decimals) | +0.039 | `train-s0-001`; does not agree |

Extra evidence from the same run, declared before any score and never used as a target result:
- **Valid split** (505 images, 183 classes, standalone val.py): P 0.917, R 0.975, mAP50 0.986, mAP50-95 0.674.
- **Per-image top-1 accuracy:** 507/507 on test and 505/505 on valid (every image had at least one detection).
- **Variance** (variance evidence only; seed 0 alone forms the pairs and no run is chosen by its score). Seeds 1 and 2 use the identical recipe, each approved separately with its own ceilings:

| Run | Seed | Test P | Test R | Test mAP50 | Test mAP50-95 | Valid P / R / mAP50 / mAP50-95 | Top-1 test / valid |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `train-s0-001` (primary) | 0 | 0.905 | 0.986 | 0.989 | 0.679 | 0.917 / 0.975 / 0.986 / 0.674 | 507/507 / 505/505 |
| `train-s1-001` | 1 | 0.920 | 0.981 | 0.988 | 0.677 | 0.929 / 0.973 / 0.985 / 0.675 | 507/507 / 504/505 |
| `train-s2-001` | 2 | 0.917 | 0.975 | 0.985 | 0.676 | 0.900 / 0.980 / 0.983 / 0.673 | 506/507 / 504/505 |

## How to repeat this

All Modal commands go through the wrapper from the repository root, in the `repro-sign` workspace. The scripts evolved during the attempt: each run in `reproduction.json` lists the SHA-256 of the scripts and Dockerfile it used (`sources_sha256`, `dockerfile_sha256`), and the committed files are the final versions, identical to those the three full runs used.

```bash
W=.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh
APP=papers/thakuria-2025-isl-yolov5/scripts/modal_app.py
# 1. Build the image and check the environment (CPU, no data).
$W run --detach $APP::build_check --run-id build-001
# 2. Upload the Roboflow v1 "YOLOv5 PyTorch" export (needs a Roboflow sign-in to download);
#    ZIP is the downloaded file, ARCHIVE_SHA256 its sha256. The recorded archive had
#    9bb67458d5fb10dacac0ff9d86e6c4360a5653f1972bf91c08a2ea37c6916911; a new download may differ.
$W volume put datasets "$ZIP" roboflow-mukes-isl-p4m49/archive/isl-p4m49-v1-yolov5pytorch.zip
# 3. Populate /datasets/roboflow-mukes-isl-p4m49/v1 (idempotent; verifies the archive hash).
$W run --detach $APP::populate --run-id populate-001 --archive-sha256 "$ARCHIVE_SHA256"
# 4. Data check (CPU, dataset read-only).
$W run --detach $APP::data_check --run-id data-check-001
# 5. Preflight on one L40S: 2 epochs with a simulated crash and resume, then evaluation.
$W run --detach $APP::preflight --run-id preflight-001 --wall-seconds 5100
# 6. Full seed-0 run on one L40S: 100 epochs, then val.py on test and valid with top-1.
$W run --detach $APP::train --run-id train-s0-001 --seed 0 --wall-seconds 24900
# 7. Variance evidence only: seeds 1 and 2 with the identical recipe.
$W run --detach $APP::train --run-id train-s1-001 --seed 1 --wall-seconds 24900
$W run --detach $APP::train --run-id train-s2-001 --seed 2 --wall-seconds 24900
# If a run is lost, resume it from its last.pt under a new run ID (evaluates best.pt afterwards):
# $W run --detach $APP::resume --run-id RUN_ID --last /outputs/train-s0-001/train/weights/last.pt --wall-seconds SECONDS
```

`run.py` holds the training, resume and evaluation steps, and `top1.py` the per-image accuracy. Each function writes `started.json`, `execution.json`, `pip-freeze.txt` and `console.log` to a directory named after the run ID on Volume `thakuria-2025-isl-yolov5-results`, and refuses to reuse a run ID.

## Data provenance and permissions

| Dataset | Version/subset/splits | Source and access date | License/permission and cloud-use basis | Path in Volume `datasets` | Counts / manifest / checksum | Deviations |
| --- | --- | --- | --- | --- | --- | --- |
| ISL dataset (Roboflow Universe mukes/isl-p4m49) | v1 (generated 2024-08-29), YOLOv5 PyTorch export as exported; auto-orient, stretch to 640x640; train augmentation: 3 outputs per example, rotation ±15°, brightness ±20 %, no other steps (the export's `README.roboflow.txt` lists exactly these) | https://universe.roboflow.com/mukes/isl-p4m49, page read in a browser on 2026-12-18 | CC BY 4.0 (project page); Roboflow Terms §8 allow training and evaluation as the licence permits. Private copy in the `repro-sign` workspace; aggregate metrics only. | `roboflow-mukes-isl-p4m49/v1`, populated by populate-001: 26,595 files, `MANIFEST.sha256` `5bd275abda26d94814f71f1ec54e0a037b594ffba9886f785219c5b1ca6b1acb`; files 12,284 / 505 / 507 images, each with a label file; `data.yaml` nc 195 | Archive `ISL.v1i.yolov5pytorch.zip`, 388,252,462 bytes, SHA-256 `9bb67458d5fb10dacac0ff9d86e6c4360a5653f1972bf91c08a2ea37c6916911`. Page: 13,296 = 12,284 / 505 / 507, 195 classes. Per-file `MANIFEST.sha256` and `provenance.json` written at population. | `dataset-count-mismatch` |

The Roboflow pages block automated fetching (Cloudflare), and Roboflow's terms prohibit automated access, so the facts above were read in a browser by the assignee. The project page has no description and no statement about collection or consent.

On 2026-12-19 the assignee downloaded the export once, manually, through the site's own Download Dataset button, signed in with a single account. The file was `ISL.v1i.yolov5pytorch.zip`, 388,252,462 bytes, SHA-256 `9bb67458d5fb10dacac0ff9d86e6c4360a5653f1972bf91c08a2ea37c6916911`, and `unzip -tq` reported no errors. At download time the project page showed CC BY 4.0 and the download dialog's format was YOLOv5 PyTorch. Roboflow zips may not be byte-identical between downloads, so a repeat download may have a different archive hash; the per-file `MANIFEST.sha256` written at population is the content record.

**Data check (data-check-001, `datasets` mounted read-only):**
- **Manifest:** 26,595 entries verified on Modal, with 0 mismatched or missing.
- **Counts:** 12,284 / 505 / 507 images, each with one YOLO label file holding exactly one box; no class id is out of range.
- **YOLOv5's loader:** `verify_image_label` and `LoadImagesAndLabels` keep 12,284 / 505 / 507 images and drop none. The hypothesis that the loader yields the paper's 12,282 and 505 is not supported.
- **Decoding:** every image decodes fully.
- **Classes:** `data.yaml` lists 195 classes. Train covers all 195, valid 183 and test 176; 19 classes have no test image. val.py averages over the classes present in the test labels.
- **Duplicates:** no exact-duplicate image crosses splits. Train has 9 duplicate pairs, each one source image appearing twice, so it holds 12,275 distinct images. In 4 pairs the label files differ: the 8 label files were read (no images), and in each pair the class is the same and only the box height differs, by half a pixel at 640 px.
- **Source images:** distinct names before `.rf.` are 4,095 in train (4,094 with 3 augmented copies, one with 2), 505 in valid and 507 in test; no name occurs in two splits. 4,094 × 3 = 12,282, the paper's train count.
- **Cache warning:** YOLOv5 warned that it cannot write `labels.cache.npy` to the read-only mount; this drops nothing.

**Evaluation splits (declared 2026-12-19T16:51:21Z, before any training or evaluation run):** the primary evaluation split is test, as in the accuracy decision. Valid-split metrics are reported only as extra evidence.

Dataset attribution, in the format Roboflow Universe gives:

```bibtex
@misc{ isl-p4m49_dataset,
    title = { ISL Dataset },
    type = { Open Source Dataset },
    author = { Mukes },
    howpublished = { \url{ https://universe.roboflow.com/mukes/isl-p4m49 } },
    url = { https://universe.roboflow.com/mukes/isl-p4m49 },
    journal = { Roboflow Universe },
    publisher = { Roboflow },
    year = { 2024 },
    month = { aug },
    note = { visited on 2026-12-18 },
}
```

No images, samples or derived imagery are committed, shown here, or published.

## Environment and patches

`Dockerfile` starts from the study base image pinned by digest, then:
- clones yolov5 at `725b922`;
- installs that commit's `requirements.txt` with `ultralytics==8.3.203`, holding the image's torch and torchvision fixed through its own `/tmp/image-versions.txt` constraint file;
- writes `/opt/pip-freeze.txt`;
- downloads `yolov5x.pt` and checks its SHA-256;
- uninstalls wandb, comet_ml and clearml (absent anyway in build-001's freeze), so YOLOv5's logger integrations stay off;
- sets `YOLO_AUTOINSTALL=False` and `YOLOv5_AUTOINSTALL=False`. YOLOv5 at this commit checks requirements through the ultralytics package, which installs missing packages only when `YOLO_AUTOINSTALL` is true; YOLOv5's own flag is unused at this commit and is set for completeness.

The final Dockerfile (SHA-256 `d2441efacf3794332e595f6bff66e75aa459483694ff990510eeca56a052454e`) was built by build-002. Its check confirmed both variables read `False` and none of the three loggers is importable. build-001 built the earlier version (`208848dab7854e2744cf54ed7b1e139c145ff3bf8098059f71dba1e8331cae39`), without the last two changes. Every other environment field is identical between the two builds.

**Resolved environment (build-001):** Python 3.12.3; torch 2.11.0a0+eb65b36914.nv26.02 (CUDA build 13.1) and torchvision 0.25.0a0 from the base image; numpy 2.1.0; OpenCV 5.1.0; ultralytics 8.3.203; GitPython 3.2.1; Pillow 12.1.1. The full freeze is artifact `build-001-pip-freeze`.

**Runtime network access.** Read from the pinned code and checked against the preflight-001 log. Observed: train.py's version check fetched from GitHub ("out of date by 164 commits"; the checkout is unchanged); Arial.ttf was downloaded twice, by yolov5 from `github.com/ultralytics/assets` and by ultralytics from `ultralytics.com/assets` (plots only); the AMP check passed on `bus.jpg`, so `yolov5n.pt` was not downloaded; no weights or data were downloaded. The code paths:
- Fonts: ultralytics `check_font` downloads Arial.ttf (Arial.Unicode.ttf for non-ASCII names) from `github.com/ultralytics/assets/releases/download/v0.0.0/` into `/tmp/Ultralytics` (`/root/.config` is not writeable). Called by `check_dataset` in train.py and val.py and by plotting; it affects plots only.
- AMP check (train.py, CUDA only): compares FP32 and AMP outputs on the repository's own `data/images/bus.jpg`. Only if that fails does it download `yolov5n.pt` from the yolov5 GitHub releases for a second comparison. It decides whether training uses AMP.
- Connectivity tests: YOLOv5's `check_online` (1.1.1.1:443) is reached only if `bus.jpg` were missing; the font download uses ultralytics' own check.
- Initial weights: no download, because `--weights` points to the baked, hash-checked file.
- `check_git_status` (train.py): `git fetch` from GitHub to print an out-of-date notice; the worktree is unchanged.
- `check_requirements`: only logs, with auto-install off.
- Dataset auto-download: none; the runtime data YAML has no download key.
- `utils/general.py` would run `pip install -U ultralytics` at import if ultralytics were missing. It is installed.
- Importing ultralytics resolves `one.one.one.one` and `dns.google` by DNS to set its online flag; no data is sent.

**Usage analytics.** None are sent when train.py or val.py run, so no setting was changed (traced in ultralytics 8.3.203 and yolov5 725b922 on 2026-12-18):
- Ultralytics' Google Analytics call is made only from callbacks that ultralytics attaches to its own Trainer, Validator, Predictor, Exporter and Tuner. yolov5's scripts use their own callbacks and import only `torch_load`, `check_requirements` and the plotting `Annotator` from ultralytics. build-002 shows the gate itself is open (`sync=True`, `events.enabled=True`), but nothing on this path calls it.
- Sentry error reporting needs the program name `yolo`, and `sentry_sdk` is not installed.
- The supported switch, if it were ever needed, is the Ultralytics setting `sync=False` in a persistent `YOLO_CONFIG_DIR`.

Modal functions mount `huggingface-cache` at `/cache/huggingface` with `HF_HOME=/cache/huggingface` and `HF_HUB_CACHE=/cache/huggingface/hub`. No Hugging Face artifacts are used.

| Patch | Demonstrated failure | Hypothesis | Why necessary | Behavioral effect | Evidence |
| --- | --- | --- | --- | --- | --- |
| None | | | | | |

## Execution evidence

| Run ID / agent IDs | Attempt / max | Kind / targets | Platform / hardware | Seed/config | Start/end | Exit / terminal state / reason | Failure class | Stop ceilings | Logs/artifacts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `build-001` / `reproduction-agent` | 1 / 4 | image build and environment check / none | Modal `repro-sign`, CPU 2 cores, 8 GiB; app `ap-RVeFtyhHFFf47wQSzB0DHh`, call `fc-01MA4F549NHR74MG7GQ0RMFKHQ`; images `im-AstYz1eRg39XRmMeGrXvmk`, `im-i8TxIpsWtYydPMKRZdqbYk` | none | 2026-12-18T11:32:16Z to 11:39:24Z (image build 350 s, check 13 s) | 0 / succeeded / `completed` | | 3600 s wall, no GPU, USD 2.00; used USD 0.0038 (billed, no GPU) | `build-001-console`, `build-001-execution`, `build-001-started`, `build-001-pip-freeze` on `thakuria-2025-isl-yolov5-results` |
| `build-002` / `reproduction-agent` | 1 / 2 (group `image-rebuild`) | image rebuild with auto-install off and loggers uninstalled, environment check / none | Modal `repro-sign`, CPU 2 cores, 8 GiB; app `ap-Psp1uLMn4zikM87K6UvXbA`, call `fc-01MA4G731QP0KF17TDQTBJWDT4`; images `im-nZTELeRek63kLNDWZFqlgg`, `im-oP06W4WBRRO9iSZxi2z5Lj` | none | 2026-12-18T11:53:07Z to 11:57:47Z (image build 222 s, check 13 s) | 0 / succeeded / `completed` | | 1800 s wall, no GPU, USD 1.00; used USD 0.0024 (billed, no GPU) | `build-002-console`, `build-002-execution`, `build-002-started`, `build-002-pip-freeze` |
| `populate-001` / `reproduction-agent` | 1 / 2 (group `populate`) | archive hash check and unpack into `datasets` / none | Modal `repro-sign`, CPU 2 cores, 4 GiB; app `ap-gSDni2HL6r7z1cLPsziaYd`, call `fc-01MA7JKRVFQYRSVQW13GDHTVWB`; image from cache | archive SHA-256 `9bb67458d5fb10dacac0ff9d86e6c4360a5653f1972bf91c08a2ea37c6916911` | 2026-12-19T16:36:52Z to 16:38:12Z (data.sh 54 s) | 0 / succeeded / `completed` | | 1800 s wall, no GPU, USD 1.00; used USD 0.0024 (billed, no GPU) | `populate-001-console`, `populate-001-execution`, `populate-001-started`, `populate-001-pip-freeze` on the results volume; `dataset-v1-manifest`, `dataset-v1-provenance` in `datasets` |
| `data-check-001` / `reproduction-agent` | 1 / 2 (group `data-check`) | data check / none | Modal `repro-sign`, CPU 8 cores, 16 GiB; app `ap-YAfozoGN5y7EaWLq0YpXx0`, call `fc-01MA7JTX54Z4HZH9AMAR6BENJ6`; image from cache | none | 2026-12-19T16:40:44Z to 16:43:47Z (check 139 s) | 0 / succeeded / `completed` | | 3600 s wall, no GPU, USD 1.00; used USD 0.0241 (billed, no GPU) | `data-check-001-console`, `data-check-001-execution`, `data-check-001-started`, `data-check-001-pip-freeze`, `data-check-001-report` |
| `preflight-001` / `reproduction-agent` | 1 / 2 (group `preflight`) | preflight: 2 epochs with a simulated crash and resume, test and valid evaluation with top-1 / none (preflight evidence only) | Modal `repro-sign`, 1× NVIDIA L40S (driver 620.70.10), 8 CPU, 32 GiB; app `ap-Z2rro8CdbDxPSdraRnxoOf`, call `fc-01MA7KSRNH4STGGS9HGKYMN8RC` | seed 0, 2 epochs, batch 16, 640 px, SGD, hyp.scratch-low | 2026-12-19T16:57:35Z to 17:05:34Z (run.py 454 s) | 0 / succeeded / `completed` | | 5400 s wall, 1.5 GPU-h, USD 6.00; used 0.129 GPU-h, USD 0.339 (billed) | `preflight-001-*` (console, execution, started, preflight, gpu, results-csv, opt, weights-sha256sums, top1-test, top1-val, data-yaml); checkpoints `best.pt` `1dc5795c…`, `last.pt` `3a834466…` on the results volume |
| `train-s0-001` / `reproduction-agent` | 1 / 2 (group `train-seed0`; attempt 2 only as a resume, not used) | full run, seed 0, then evaluation / all five in-scope targets | Modal `repro-sign`, 1× NVIDIA L40S (driver 620.70.10), 8 CPU, 32 GiB; app `ap-vLqIWEr5L0HoIrKk4RAUvn`, call `fc-01MA7MN8RHRJBC0Z7Y90QCPEYB` | seed 0, 100 epochs, batch 16, 640 px, SGD, hyp.scratch-low; best.pt (epoch 66) | 2026-12-19T17:12:36Z to 21:37:16Z (run.py 15,849 s; training 4.384 h) | 0 / succeeded / `completed` | | 25200 s wall, 7 GPU-h, USD 20.00 for the group; used 4.41 GPU-h, USD 11.56 (billed) | `train-s0-001-*` (console, execution, started, gpu, data-yaml, results-csv, opt, hyp, weights-sha256sums, top1-test, top1-val, pip-freeze); checkpoints `best.pt` `f22e8244…`, `last.pt` `ae989bf4…` on the results volume, not published |
| `train-s1-001` / `reproduction-agent` | 1 / 2 (group `train-seed1`; attempt 2 only as a resume, not used) | full run, seed 1, then evaluation / none (variance evidence only) | Modal `repro-sign`, 1× NVIDIA L40S (driver 620.70.10), 8 CPU, 32 GiB; app `ap-PMqYfxJiEvUs4H8AMqyxEW`, call `fc-01MA8AE6YGN7FSD9VK7PBHQKBQ` | seed 1, otherwise as seed 0; best.pt (epoch 98) | 2026-12-19T23:33:11Z (launch) to 2026-12-20T04:01:56Z (run.py end; run.py 16,108 s; training 4.457 h) | 0 / succeeded / `completed` | | 25200 s wall, 7 GPU-h, USD 20.00 for the group; used 4.49 GPU-h, USD 11.78 (billed) | `train-s1-001-*` (same 12 files as seed 0); checkpoints `best.pt` `674f03da…`, `last.pt` `39d68244…` on the results volume, not published |
| `train-s2-001` / `reproduction-agent` | 1 / 2 (group `train-seed2`; attempt 2 only as a resume, not used) | full run, seed 2, then evaluation / none (variance evidence only) | Modal `repro-sign`, 1× NVIDIA L40S (driver 620.70.10), 8 CPU, 32 GiB; app `ap-0msJAVgFqniFzye1sgu615`, call `fc-01MAAP1RM971K7AKSJSNVRSGXV` | seed 2, otherwise as seed 0; best.pt (epoch 62) | 2026-12-20T21:34:40Z (launch) to 2026-12-21T01:57:25Z (run.py end; run.py 15,756 s; training 4.360 h) | 0 / succeeded / `completed` | | 25200 s wall, 7 GPU-h, USD 20.00 for the group; used 4.41 GPU-h, USD 11.56 (billed) | `train-s2-001-*` (same 12 files as seed 0); checkpoints `best.pt` `746b173c…`, `last.pt` `5028eb53…` on the results volume, not published |

Three full runs in total: 13.30 GPU-hours and USD 34.91 billed.

train-s0-001: peak GPU memory 16,872 MiB; about 158 s per epoch including validation; no resume needed; no traceback. The only change since the preflight is that `run.py train` evaluates `best.pt` in the same container. Network access was the same as in the preflight.

train-s1-001: the local launch client was cut off when the agent session ended, so its log has no exit line. The detached run was unaffected; completion is taken from `execution.json` (exit code 0) and the results volume. Peak GPU memory 16,872 MiB; no resume; no traceback; same network access and warnings as seed 0.

train-s2-001: declared at 2026-12-20T21:33:45Z and launched before seed 1's metrics were opened. Peak GPU memory 16,920 MiB; no resume; no traceback. The version check's `git fetch` saw one new upstream commit ("out of date by 165 commits"); it only updates a remote reference in the throwaway container, and the checkout stayed at `725b922`. The local launch client exited about 6 h after the run ended, still waiting for the log stream; the run was unaffected.

data-check-001: the ceilings were declared in the record at 16:40:44.765Z, 49 ms before the launch command started (both print 16:40:44Z); the two commands were issued together and ran in order.

preflight-001 checks:
- **Hardware and speed:** NVIDIA L40S. Training ran at 4.85 it/s (768 steps, 2 min 38 s per epoch), about 162 s per epoch including the in-training validation. Each val.py evaluation took about 25 s with model load and top-1. Peak GPU memory was 16,058 MiB.
- **Determinism:** `init_seeds(deterministic=True)` sets `torch.use_deterministic_algorithms(True)`, and no operation raised. Bitwise repeatability was not tested.
- **Workers:** 8 DataLoader workers ran without errors.
- **Resume:** the job was killed after epoch 1's checkpoints were written; `--resume` restarted from epoch 1 with 745/745 tensors, and `results.csv` ended with 2 rows.
- **Patches:** none were needed.
- **Preflight metrics:** kept in `reproduction.json` as preflight evidence only, never as results.

build-002 was approved as group `build` with at most 2 attempts. It is recorded as group `image-rebuild`, because a group's later attempts must be retries of a failed predecessor, and build-001 succeeded under a declared maximum of 4.

## Guesses and deviations

| ID | Kind | Description | Paper says | This attempt used | Basis | Effect | Scope | Status | Evidence | Related IDs | Affects | Dataset IDs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `accuracy-as-recall` | guess | Table I accuracy computed as val.py recall × 100 | 96.70 % undefined; abstract "classification accuracy of 0.967"; Recall 0.967 | val.py recall; top-1 as extra evidence | Identity with published recall; gate decision before any run | Different quantity if the authors meant otherwise | | adopted before any run | | | evaluate | |
| `yolov5-commit` | guess | Original ultralytics/yolov5 at last master commit on or before 2025-09-22 | No version | `725b922` | Dataset access date; alternatives: v7.0 tag, a commit nearer 2025-10-19, YOLOv5u | Diff of v7.0 against `725b922` (8 files, docstrings and formatting removed): YOLOv5x layer classes, Detect head, loss and the hyp and model YAML values unchanged. On this path, batch order now depends on `--seed` (generator seed equal to v7.0's at seed 0), resizing rounds up (only for images not already 640 px; Roboflow states 640x640), segment handling in `random_perspective` changed (polygon labels only), and weights load through ultralytics' `torch_load`. `utils/general.py` (NMS, seeding), `utils/torch_utils.py`, `models/experimental.py` and other files not reviewed; effect on metrics not measured | | adopted before any run | read-only diff, 2026-12-22 | | build, train, evaluate | |
| `ultralytics-pin` | guess | ultralytics dependency pinned | | 8.3.203 (uploaded on the cutoff day) | Last release on or before 2025-09-22; alternative 8.3.202 | Helper functions only | | adopted before any run | | | build | |
| `init-coco-yolov5x` | guess | COCO-pretrained initialisation | Silent | v7.0 `yolov5x.pt` | Framework's fine-tuning path; alternatives: from scratch, v6.x | Large effect on accuracy | | adopted before any run | | | train | |
| `fig2-architecture` | paper_internal_conflict | Fig. 2 shows EfficientNet + BiFPN captioned as YOLO-v5 | §II-A CSP/PANet; §III-B YOLOv5X; Table I YOLOv5 | Standard YOLOv5x | Three textual statements against one figure | | | adopted before any run | | | train | |
| `table1-model-name` | paper_internal_conflict | Table I "YOLOvX" vs §III-B "YOLOv5X" | | YOLOv5x | Typo reading | | | adopted before any run | | | train | |
| `imgsz-640` | guess | Image size 640 | Silent | `--imgsz 640` | cited framework defaults, not the authors' configs | | | adopted before any run | `train.py:575`, `val.py:521` at `725b922`; train and val calls from `scripts/run.py` (lines 40-43, 67-69); `train-s0-001-opt` | | train, evaluate | |
| `epochs-100` | guess | 100 epochs (patience 100) | Silent | `--epochs 100` | cited framework defaults, not the authors' configs | | | adopted before any run | `train.py:573` (epochs), `train.py:602` (patience) at `725b922`; train call built by `scripts/run.py` lines 40-43; `train-s0-001-opt` | | train | |
| `batch-16` | guess | Batch 16, one GPU | Silent | `--batch-size 16` | cited framework defaults, not the authors' configs | | | adopted before any run | `train.py:574` at `725b922`; train call built by `scripts/run.py` lines 40-43; `train-s0-001-opt` | | train | |
| `optimizer-sgd` | guess | SGD | Silent | `--optimizer SGD` | cited framework defaults, not the authors' configs | | | adopted before any run | `train.py:593` at `725b922`; train call built by `scripts/run.py` lines 40-43; `train-s0-001-opt` | | train | |
| `hyp-scratch-low` | guess | hyp.scratch-low.yaml hyperparameters and augmentation | Silent | `--hyp data/hyps/hyp.scratch-low.yaml` | cited framework defaults, not the authors' configs | | | adopted before any run | `train.py:572` at `725b922`; train call built by `scripts/run.py` lines 40-43; values as run in `train-s0-001-hyp` | | train | |
| `seed-0` | guess | Seed 0; produced values from this run | Silent | `--seed 0`; seeds 1 and 2 as variance evidence only (`train-s1-001`, `train-s2-001`), each approved separately; seed 0 alone forms the pairs | cited framework defaults, not the authors' configs | | | adopted before any run | `train.py:605` at `725b922`; train call built by `scripts/run.py` lines 40-43; `train-s0-001-opt` | | train | |
| `checkpoint-best-fitness` | guess | best.pt by fitness on valid | Silent | `best.pt` | cited framework defaults, not the authors' configs | | | adopted before any run | `train.py:474-477` and `:497-498`, `utils/metrics.py:17` (weights 0, 0, 0.1, 0.9) at `725b922`; `scripts/run.py` line 120; `train-s0-001-weights-sha256sums`, `train-s0-001-results-csv` | | train, evaluate | |
| `eval-val-defaults` | guess | val.py --task test, conf 0.001, IoU 0.6, 640, FP32 | Thresholds silent | val.py defaults | cited framework defaults, not the authors' configs | | | adopted before any run | `val.py:521-524` (imgsz, conf, IoU, max-det), `val.py:538` (`--half` not passed, FP32) at `725b922`; val call from `scripts/run.py` lines 67-69 | | evaluate | |
| `dataset-version-rule` | guess | Version chosen by the paper's counts | 13,292; 12,282 / 505 / 505; 196 classes | v1, the only version, as exported | Pre-declared rule matched none; data gate decided v1 | | | adopted at the data gate before any run that used the data | `data-check-001-report` | `dataset-count-mismatch` | data | `roboflow-mukes-isl-p4m49` |
| `dataset-count-mismatch` | paper_deviation | v1 has 12,284 / 505 / 507 images and 195 listed classes | 12,282 / 505 / 505; 196 classes | v1 unchanged | Data-gate decision; data-check-001 found that the loader keeps 12,284 / 505 / 507 images and drops none, so the loader-drop hypothesis is not supported | Small metric shifts possible | | adopted at the data gate before any run that used the data | `data-check-001-report` | `dataset-version-rule` | data, train, evaluate | `roboflow-mukes-isl-p4m49` |
| `gpu-type` | guess | One NVIDIA GPU on Modal | Silent | one L40S, 8 CPU, 32 GiB | Fits batch 16 (peak 16.9 GB) | Nondeterministic numerics only | | adopted at the preflight | | | train | |

## Noncompliance

- `early-run-code-not-committed`: build-001, build-002, populate-001, data-check-001 and preflight-001 ran earlier versions of `modal_app.py`, `run.py` and the `Dockerfile` that are recorded by SHA-256 in each run entry but not committed, so these five runs cannot be repeated byte for byte. None produced a target value; preflight-001 recorded test- and valid-split metrics from its 2-epoch model, labelled preflight evidence only. The three full runs (`train-s0-001`, whose values form the result pairs, and `train-s1-001` and `train-s2-001`, variance evidence) used the committed versions, whose hashes match. Requirement (AGENTS.md, section "Evidence and completion contract", list after "A reproduction is ready for review only when:"): "a third party can repeat the attempt from the committed files and referenced immutable artifacts alone."

## Attempts, failures, and dead ends

- Automated reading of the Roboflow pages failed (Cloudflare HTTP 403) and was not circumvented; the assignee read them in a browser.
- `scripts/data.sh` was tested locally on a two-file archive before any use. The first version listed its own manifest file, so re-runs would have failed; it now excludes it. Wrong hash, first run, idempotent re-run, a tampered file and a foreign destination all behave as intended.

## Candidate flags, ethics, and human evaluation

- **Copied scores (queue "yes"):** the three literature rows of Table I; traced above.
- **Human evaluation (queue "no"):** none. The 76.2 % webcam test is excluded, and no webcam or participant tests are run.
- **Ethics (queue "yes"):** The Roboflow images show signers with identifiable faces (paper Figs. 3 and 5) and are released under CC BY 4.0 with no statement about collection or consent. The assignee resolved gate `ethics-identifiable-signers` on 2026-12-19, before any run that used the data, with these safeguards: a single manual download, a private copy in the `repro-sign` Modal workspace (Roboflow's Terms section 9, read by the assignee on 2026-12-19, forbids re-hosting outside the licence and bulk mirroring), hand-gesture detection only (no face recognition or face geometry), no participants or webcam tests, and aggregate metrics only (no images, frames, predictions or weights published). The consent basis of the original recording remains unknown; this reproduction cannot establish it, and the gap applies to every user of the dataset. This basis is weaker than the earlier precedent, which had a direct grant from the dataset's author, and is flagged for reviewer decision in the PR. The full evidence (Roboflow Terms sections, dates and download facts) is in the `ethics-identifiable-signers` gate entry in `reproduction.json`.

## Author and team contact

**Decision:** `contacted`. After the independent attempt the authors were asked for the experiment code and six questions on the dataset version and counts, the meaning of Table I's accuracy, the code version, initialisation and architecture, the training settings and hardware, the evaluation settings, and the Table I literature rows. No reproduced value was disclosed.

| ID | Kind | Party | Sent | Sent by (role) | Purpose | Related IDs | Results disclosed | Response and date, or no reply as of | Changed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `author-questions-1` | post_attempt_author_clarification | The paper's authors, by email (first author, other authors in copy) | 2026-12-22 | study team member | Ask for the experiment code in general and six questions on the protocol: dataset version and counts, the accuracy definition, code version, initialisation and architecture, training settings and hardware, evaluation settings, and the Table I literature rows; answers would replace the listed guesses and settle whether the literature rows were copied or re-run | `dataset-version-rule`, `dataset-count-mismatch`, `accuracy-as-recall`, `yolov5-commit`, `ultralytics-pin`, `init-coco-yolov5x`, `fig2-architecture`, `table1-model-name`, `imgsz-640`, `epochs-100`, `batch-16`, `optimizer-sgd`, `hyp-scratch-low`, `seed-0`, `gpu-type`, `checkpoint-best-fitness`, `eval-val-defaults`, `target-scope-assigned` | no | no reply as of 2026-12-22 | |

Questions sent:

- Code request: Could you share the code you used for these experiments (training and evaluation scripts, configuration files and any data preparation), or tell us where it is published? We found no released code.

1. Which version of mukes/isl-p4m49 did you use, in which export format, and did you remove images, relabel classes or add your own preprocessing or augmentation? Version 1, the only one on Roboflow, lists 13,296 images (12,284 / 505 / 507) and 195 classes, and its test labels cover 176 classes; the paper reports 13,292 (12,282 / 505 / 505) and 196 classes. We used v1, exported as YOLOv5 PyTorch, without changes. (`dataset-version-rule`, `dataset-count-mismatch`)
2. How were Table I's 96.70 %, the abstract's "classification accuracy of 0.967" and Section III-B's "mean accuracy of 96.7 %" computed? We assumed YOLOv5 val.py's all-class recall on the test split. (`accuracy-as-recall`)
3. Which code and model did you train: the original ultralytics/yolov5 repository (which release or commit) or the YOLOv5u models in the ultralytics package; initialised from which pretrained weights, or from scratch; and was it the standard YOLOv5x of Section II-A rather than the EfficientNet/BiFPN model in Fig. 2? We assumed ultralytics/yolov5 commit 725b922 with ultralytics 8.3.203, the v7.0 COCO-pretrained yolov5x.pt, and standard YOLOv5x, reading Table I's "YOLOvX" as YOLOv5x. (`yolov5-commit`, `ultralytics-pin`, `init-coco-yolov5x`, `fig2-architecture`, `table1-model-name`)
4. Which training settings and hardware did you use: image size, epochs, batch size, optimizer, hyperparameter file, seed, any non-default options (caching, rectangular or multi-scale training, freezing, early stopping), the GPU and the training time? We assumed train.py defaults (640 px, 100 epochs, batch 16, SGD, hyp.scratch-low.yaml, seed 0) on one NVIDIA L40S. (`imgsz-640`, `epochs-100`, `batch-16`, `optimizer-sgd`, `hyp-scratch-low`, `seed-0`, `gpu-type`)
5. Which checkpoint did you evaluate, with which val.py thresholds and image size, and are the Section III numbers from a single run? We assumed best.pt selected by fitness on the validation split, evaluated with val.py --task test at confidence 0.001, IoU 0.6 and 640 px, from one run. (`checkpoint-best-fitness`, `eval-val-defaults`, `seed-0`)
6. Were Table I's three literature rows, Sharma et al. [20] (reference [20] in the paper is by Sarma et al.), Raj et al. [27] and Dias et al. [9], taken from the cited papers or re-run on the ISL dataset [24]? If taken from the papers, which result does each value correspond to? We did not re-run them. (no guess entry; gate `target-scope-assigned`)
