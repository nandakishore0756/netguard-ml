# netguard-ml

A network operator needs to identify suspicious flows without drowning in false alarms. Netguard trains CPU-based binary classifiers, measures how detection changes across attack families and scores either flow records or packets. It is a research tool for authorized monitoring. **Experimental live capture is passive. Do not use the predictions for automatic blocking.**

## Architecture

```mermaid
flowchart LR
  CSV[CIC-IDS2017 CSVs] --> Clean[Clean, deduplicate and split by day]
  Clean --> Fit[Fit logistic regression, forest and LightGBM]
  Fit --> Val[Thursday budgets and calibration]
  Val --> Test[Friday comparison]
  Test --> Art[Model bundles and Friday measurements]
  Art --> API[Local FastAPI]
  Art --> Score[Local packet scorer]
  PCAP[Offline PCAP] --> Flow[Bidirectional flow features]
  Capture[Experimental live capture on named interface] --> Flow
  Flow --> Score
  Score --> Alerts[Redacted rotating JSONL]
  Clean --> Within[Separate within-day benchmark]
```

## Quick start

Use Python 3.12 or newer on Linux. CI targets 3.14. For an install and synthetic smoke test without the datasets, run these commands from the project root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip install --no-deps -e .
pre-commit install
ruff check src tests
black --check src tests
pytest -q
netguard train --demo
```

Activate the virtualenv before committing so the local hooks use the pinned Ruff and Black executables. GitHub Actions uses generated rows and synthetic packet fixtures only. It does not download datasets. The demo produces a separate baseline artifact. The API, experimental capture and full replay CLI use the evaluated candidates from the next step.

## Reproduce the comparison

With CIC-IDS2017 MachineLearningCSV files under `data/raw/cicids2017/`, run from the repository root in a virtual environment. The measured environment used Python 3.14.

```sh
netguard compare
netguard within --session-order-proxy
netguard serve
```

The comparison writes candidate models and the selected artifact under `models/`, plus CSV, JSON and a reliability plot under `reports/budgets/`. The older train and evaluate commands reproduce historical experiments with different operating points. Only load trusted joblib files. UNSW-NB15 was unavailable and skipped.

## What this split tests

Training on Monday through Wednesday and evaluating Friday tests generalization to attack families unseen in training. Thursday benign scores set the operating points. The decision uses the raw score at or above the frozen threshold, excluding ties that would break the budget. All six models met every Thursday budget. Thursday labels also fit separate isotonic calibrators. Friday was used to choose among models, so an independent capture is needed to estimate future performance.

The nine base fields cover duration, directional packet counts, payload totals and extrema. The 17-field variant adds directional payload means and sample standard deviations plus the mean, sample standard deviation, minimum and maximum of flow inter-arrival times in microseconds. Offline replay checks hand-computed synthetic TCP and UDP flows. It does not validate real CIC flow segmentation or exporter conventions.

## What the results mean

At a 1% validation false-positive rate (FPR) budget, the default detector mostly finds DDoS. Of Friday's 595,860 flows, 220,656 were attacks. Those attacks comprised 128,014 DDoS (58.02%), 90,694 PortScan (41.10%) and 1,948 Bot (0.88%). DDoS accounted for **99.69% of the default model's true positives**. Across all six configurations at budgets of 1% or less, PortScan recall never exceeded 1.44% and Bot recall was zero.

Friday's unusually high 37.03% attack prevalence inflates precision relative to low-prevalence traffic. Holding the default model's 37.19% recall and 1.0421% FPR constant, precision falls from **95.45% to 3.45%** at 0.1% prevalence. In 100,000 flows, expect about 37 true alerts and 1,041 false alerts under those assumptions. This is a projection, not a deployment measurement.

Friday FPR exceeded the validation budget in 16 of 18 comparisons. The largest proportional overshoot was 17-feature logistic regression at 0.929% against 0.1% (9.29 times the budget). It also had the worst 1% result at 1.838%. The largest absolute overshoot was 17-feature Random Forest at 7.810% against 5%, a gap of 2.810 percentage points.

### FPR drift on Friday

Each row uses the same validation budget across all six candidates. The final column gives the worst observed Friday FPR.

| Thursday budget | forest-9 | logistic-9 | Worst candidate | Worst Friday FPR |
|---:|---:|---:|---|---:|
| 0.1% | 0.131% | 0.077% | logistic-17 | 0.929% |
| 1% | 1.042% | 1.214% | logistic-17 | 1.838% |
| 5% | 6.225% | 5.804% | forest-17 | 7.810% |

## Unseen and known attack families

**Unseen** uses Friday as described above. **Known proxy** uses a within-day 70/30 split by session and CSV row order. The supplied MachineLearningCSV files lack timestamps, so actual time order is unverified. We assume morning before afternoon and Friday PortScan before DDoS. Each day's first 70% forms the development pool. Every tenth benign row in that pool is reserved for threshold selection and the rest train the model. Thresholds are frozen before scoring the last 30% of each day.

Known-family metrics include 635,038 benign test rows and 121,192 attacks with training labels (110,756 DDoS, 9,164 DoS GoldenEye, 1,259 SSH-Patator and 13 Infiltration). The 11 unseen Heartbleed flows remain in the all-attack results only. PortScan and Bot have no proxy test rows, so their proxy recalls are unavailable. This split shares capture sessions across training and test. Feature hashes match training rows for 35.68% of test flows with nine fields and 25.78% with 17. Among DDoS rows the corresponding shares are only 0.11% and 0.04%. Shared traffic patterns and a different attack mix limit comparisons.

Run `netguard within --session-order-proxy` to reproduce the approximation. For the **timestamp protocol**, run `netguard within --timestamps times.csv` with columns `clean_index,timestamp` in cleaned dataframe order, one ISO 8601 flow timestamp per zero-based row. The splitter orders each day independently and moves boundary ties into test. Timestamp results go to `reports/timestamp/` and proxy results to `reports/session-row-proxy/`. Neither replaces API artifacts.

All entries below are percentages. FPR is measured on each test set.

| Candidate | Budget | Unseen FPR | Unseen recall | Unseen precision | Known proxy FPR | Known proxy recall | Known proxy precision |
|---|---:|---:|---:|---:|---:|---:|---:|
|forest-17|0.100|0.121|8.245|97.571|0.093|95.845|99.495|
|forest-9|0.100|0.131|36.112|99.389|0.084|95.980|99.541|
|lightgbm-17|0.100|0.117|36.972|99.466|0.070|95.250|99.618|
|lightgbm-9|0.100|0.135|36.925|99.384|0.086|94.371|99.523|
|logistic-17|0.100|0.929|24.694|93.989|0.094|56.959|99.140|
|logistic-9|0.100|0.077|28.468|99.540|0.021|57.275|99.809|
|forest-17|1.000|1.086|37.880|95.353|0.647|97.732|96.647|
|forest-9|1.000|1.042|37.193|95.452|0.455|97.362|97.609|
|lightgbm-17|1.000|1.052|37.297|95.423|0.621|97.695|96.778|
|lightgbm-9|1.000|1.099|37.795|95.287|0.656|97.686|96.603|
|logistic-17|1.000|1.838|57.799|94.871|1.154|57.277|90.452|
|logistic-9|1.000|1.214|55.790|96.433|2.023|60.639|85.121|
|forest-17|5.000|7.810|70.425|84.135|5.361|97.906|77.706|
|forest-9|5.000|6.225|67.051|86.365|5.171|99.797|78.648|
|lightgbm-17|5.000|6.593|46.064|80.427|6.695|97.983|73.635|
|lightgbm-9|5.000|4.546|54.080|87.493|5.163|98.075|78.378|
|logistic-17|5.000|7.666|57.914|81.627|3.809|58.760|74.645|
|logistic-9|5.000|5.804|57.285|85.304|6.499|62.537|64.743|

## Friday results

All columns except model and feature count are percentages. Budget is the target Thursday benign false-positive rate. Family columns give recall.

| Model | Fields | Budget | Thu FPR | Fri FPR | Recall | Precision | DDoS | PortScan | Bot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|forest|17|0.100|0.100|0.121|8.245|97.571|14.167|0.063|0.000|
|forest|9|0.100|0.100|0.131|36.112|99.389|62.156|0.127|0.000|
|lightgbm|17|0.100|0.100|0.117|36.972|99.466|63.610|0.166|0.000|
|lightgbm|9|0.100|0.100|0.135|36.925|99.384|63.558|0.126|0.000|
|logistic|17|0.100|0.100|0.929|24.694|93.989|42.524|0.056|0.000|
|logistic|9|0.100|0.099|0.077|28.468|99.540|49.045|0.034|0.000|
|forest|17|1.000|0.997|1.086|37.880|95.353|64.274|1.438|0.000|
|forest|9|1.000|1.000|1.042|37.193|95.452|63.910|0.281|0.000|
|lightgbm|17|1.000|0.992|1.052|37.297|95.423|63.857|0.608|0.000|
|lightgbm|9|1.000|1.000|1.099|37.795|95.287|64.894|0.357|0.000|
|logistic|17|1.000|1.000|1.838|57.799|94.871|99.580|0.066|0.000|
|logistic|9|1.000|1.000|1.214|55.790|96.433|96.120|0.062|0.000|
|forest|17|5.000|4.575|7.810|70.425|84.135|88.603|46.272|0.411|
|forest|9|5.000|5.000|6.225|67.051|86.365|99.926|22.085|0.205|
|lightgbm|17|5.000|4.882|6.593|46.064|80.427|78.712|0.971|0.000|
|lightgbm|9|5.000|4.998|4.546|54.080|87.493|92.668|0.775|0.000|
|logistic|17|5.000|5.000|7.666|57.914|81.627|99.720|0.149|0.000|
|logistic|9|5.000|5.000|5.804|57.285|85.304|98.671|0.099|0.000|

## Friday Brier scores

Lower is better.

| Model and fields | Raw | Isotonic |
|---|---:|---:|
|forest-17|0.23230|0.35550|
|forest-9|0.22839|0.34168|
|lightgbm-17|0.23078|0.35601|
|lightgbm-9|0.22501|0.35485|
|logistic-17|0.21925|0.31054|
|logistic-9|0.20955|0.32240|

## Selection and limitations

At the primary 1% budget, select the highest Friday recall among candidates with Friday FPR at most 1%, breaking ties by precision. None qualified. The fallback with lowest Friday FPR was Random Forest with nine features at a raw cutoff of 0.23840513096606342. It missed every Bot flow and almost all PortScan flows. The Thursday budget does not guarantee a future false-positive rate.

DDoS performance may reflect similarity to Wednesday's DoS traffic. In the earlier nine-feature LightGBM experiment targeting 95% Thursday attack recall, Friday PortScan recall fell from 59.37% to 49.89% after excluding feature vectors matching training rows. That diagnostic used a different threshold from this comparison.

Isotonic calibration worsened every Friday Brier score. Attack prevalence shifted from about 0.55% on Thursday to 37% on Friday. Treat calibrated probabilities as experimental. They do not determine alerts.

## Local API

The API defaults to **forest-9 at the 1% budget** because it had the smallest Friday FPR overshoot at that budget and uses only nine inputs. At that budget, **logistic-9** raises Friday recall from 37.19% to 55.79%, with a slightly higher FPR of 1.214% versus 1.042%. Most of the gain comes from DDoS. Run `netguard serve --candidate logistic-9 --budget 0.01` to use it. All six candidate names in the table are supported with budgets `0.001`, `0.01` or `0.05`. The health response identifies the loaded model and validation budget.

`netguard serve` binds to 127.0.0.1 on port 8000. GET `/health` lists the required feature names, version and threshold. POST `/predict` accepts one JSON object mapping those exact names to nonnegative numbers or an array of 1–1024 objects. Each prediction includes the raw score, calibrated probability and binary decision.

For example, with the default model running, use a second terminal.

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
  -d '{"Flow Duration":60,"Total Fwd Packets":2,"Total Backward Packets":2,"Total Length of Fwd Packets":4,"Total Length of Bwd Packets":8,"Fwd Packet Length Min":0,"Fwd Packet Length Max":4,"Bwd Packet Length Min":2,"Bwd Packet Length Max":6}'
```

The API is unauthenticated. Keep it on loopback.

## Offline replay

Replay reads local packets without transmitting them. Replace the example file with a capture you are authorized to analyze.

```sh
netguard replay --pcap file.pcap --alerts logs/replay.jsonl
netguard replay --pcap file.pcap --candidate logistic-9 --budget 0.01 --alerts logs/logistic.jsonl
```

## Experimental live capture

Use Linux with iproute2 and Wireshark's `/usr/bin/dumpcap`. Specify an actual interface belonging to your machine. There is no default interface and `any` is rejected. The helper disables promiscuous mode and filters IPv4 TCP/UDP packets for local addresses on that interface at startup. Restart after an address change. Avoid shared bridges, gateways and mirrored interfaces.

If your account already has permission to use dumpcap, use the first command. Otherwise use the second command to request sudo **only for dumpcap**. Never run Python, the virtualenv or the API under sudo. Stop with Ctrl-C.

```sh
netguard live --iface eth0 --budget 0.01 --rate 60 --alerts logs/alerts.jsonl
netguard live --iface eth0 --sudo-capture --budget 0.01 --rate 60 --alerts logs/alerts.jsonl
```

The experimental startup banner reports the budget and actual Friday FPR for that candidate. A version check ties Friday measurements to the model file. If the metadata is missing or stale, regenerate it with `netguard compare`. Rare attacks mean real-world precision will likely be much lower than Friday precision.

### Packet scoring and alerts

Experimental capture and replay use the first packet to determine direction. The extractor uses microseconds and transport payload lengths, skips fragmented IPv4 and unsupported protocols, and ends flows on TCP FIN/RST, 15 seconds idle, a 120-second span, 512 packets, eviction or replay EOF. It holds at most 4,096 active flows. Alerts arrive at flow completion. Interrupted capture can lose unfinished flows. Exact parity with the original CICFlowMeter flow boundaries, packet accounting and statistics is **unverified**. Synthetic parity tests check independently calculated examples. Heavy traffic can cause drops and sustained throughput has not been benchmarked.

The scorer prints one JSON object per alert to stdout and writes it to the chosen log. Status goes to stderr. Fields include the last packet's UTC timestamp, mode, model, version, threshold, budget, raw and calibrated scores, and a flow summary with IPv4 /24 networks, IP protocol number, packet count, payload byte count and duration. No payload contents or full IP addresses are logged. Network prefixes can still be sensitive.

The default limit is 60 alerts per 60-second window, using monotonic time for experimental capture and packet time for replay. Excess alerts are counted and discarded. Each log path retains a current file and three backups of up to 5,000,000 bytes each, about 20 MB total. Use separate paths for concurrent runs. Avoid redirecting stdout to an unbounded file.

## Docker API

Stop any local API using port 8000 first. Run `netguard compare` on the host to create the default artifact. The image contains only the API code, feature contract and runtime dependencies. Compose mounts the trusted forest-9 artifact read-only, drops capabilities and publishes the API on loopback. The process runs as UID 10001. No datasets, trained models or packet capture tools are baked into the image.

```sh
docker compose up --build -d
curl -fsS http://127.0.0.1:8000/health
docker compose down
```

## Ethical use and data terms

Analyze only your own machine's traffic or captures for which you have explicit permission. Restrict access to captures, artifacts and logs. Review alerts with additional evidence before taking action.

The [Canadian Institute for Cybersecurity's CIC-IDS2017 dataset page](https://www.unb.ca/cic/datasets/ids-2017.html) describes research access and asks users to cite Iman Sharafaldin, Arash Habibi Lashkari and Ali A. Ghorbani, *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*, ICISSP 2018. Check the provider's current terms before reuse or redistribution. Data is excluded from this repository. Optional [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) has separate terms. No cross-dataset result is claimed.

The [MIT license](LICENSE) covers the project code. Dataset terms are independent.
