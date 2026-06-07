# ExoGNN

`Benchmark_Model/Benchtool`에서 **ExoGNN 모델만** 따로 분리해 단독 실행이 가능하도록 추출한 패키지입니다.
(별도 git branch 작업용)

> 이 ExoGNN은 **과거 정보만으로 예측**합니다 — 미래 외생변수(future exogenous)를 쓰지 않는 버전입니다.
> 외생변수 임베딩이 과거 구간만 인코딩하고(`ExogenousEmbedding(seq_len)`), 예측 헤드는
> `PatchPredictionHead`로 **과거 인코딩에서 전체 horizon을 한 번에 직접 예측**(non-autoregressive)합니다.
> (이후 FG_ExoGNN은 미래 exo concat + AR 디코더로 바뀌어 미래 정보 의존도가 커졌음.)

- 입력: `[B, T, N, F]` (CauAir 포맷)
- 출력: `[B, H, N, O]`

---

## 1. 디렉터리 구조

```
ExoGNN/
├── experiments/exognn/main.py     # 학습/평가 진입점
├── src/
│   ├── base/{engine.py, model.py} # BaseEngine / BaseModel
│   ├── models/exognn.py           # ExoGNN 본체 (+ StaticSparseGAT 등)
│   └── utils/
│       ├── args.py                # 공통 argparse
│       ├── dataloader.py          # 데이터 로딩 + get_dataset_info
│       ├── logging.py / metrics.py / project.py
├── data_knowair/   24_24/all/{his.npz, idx_*.npy}, adj_mx.npy  (184노드)
├── datagagnn/      24_24/all/...                               (209노드)
├── requirements.txt
├── .gitignore      # data_knowair/ datagagnn/ outputs/ 제외
└── README.md
```

> `data_knowair/`·`datagagnn/`는 `.gitignore`에 포함되어 **branch에는 안 올라갑니다**(로컬 실행용).
> 결과는 `outputs/experiments/exognn/...`에 생성됩니다.

---

## 2. 설치

```bash
pip install -r requirements.txt   # torch, numpy, tqdm, torcheval 등
```
필수: `torch`, `numpy`, `tqdm`, `torcheval`(metrics).

---

## 3. 데이터셋 (`--dataset` 키)

| 키 | 데이터 | 노드 | 경로 |
|---|---|---|---|
| `24_24_KA` | KnowAir | 184 | `data_knowair/` |
| `24_24_G` | GAGNN | 209 | `datagagnn/` |
| `24_24` | (원본 1341노드) | 1341 | `data/` — **미포함**, 필요시 직접 배치 |

KnowAir 사용 시 `--input_dim 13` 권장(PM2.5 + 기상 12). 단 추출 기본은 input_dim=8.

---

## 4. 실행

```bash
# 학습
python experiments/exognn/main.py \
  --model_name exognn --dataset 24_24_KA --device cuda:0 \
  --input_dim 13 --mode train

# 평가
python experiments/exognn/main.py \
  --model_name exognn --dataset 24_24_KA --device cuda:0 --input_dim 13 --mode test
```

---

## 5. 주요 인자

**공통 (args.py)**: `--dataset`(기본 24_24) · `--device` · `--seed`(2025) · `--bs`(32) ·
`--seq_len`(24) · `--horizon`(24) · `--input_dim`(8) · `--max_epochs`(100) · `--patience`(30) · `--mode`

**모델 (main.py)**:
| 인자 | 기본 | 설명 |
|---|---|---|
| `--d_model` | 64 | 모델 차원 |
| `--d_ff` | 256 | FFN 차원 |
| `--n_heads` | 8 | 어텐션 헤드 |
| `--e_layers` | 3 | 인코더 블록 수 |
| `--patch_len`/`--patch_stride` | 2 / 2 | 타깃 패치 |
| `--dropout` | 0.1 | |
| `--target_var_indices` / `--exogenous_var_indices` | '' | 타깃/외생 인덱스 |
| `--lrate` / `--wdecay` | 1e-3 / 1e-4 | |
| **`--ablation`** | full | `full / no_var / no_exo / no_cross / no_spatial` (내장 ablation) |

손실: `masked_mae`. 지표: horizon별+평균 MAE/RMSE/MAPE 등 (`BaseEngine`).

---

## 6. 내장 Ablation (`--ablation`)
| 값 | 의미 |
|---|---|
| `full` | 전체 |
| `no_var` | exo 변수 self-attention 제거 |
| `no_exo` | 외생변수 경로 제거 (target-only) |
| `no_cross` | exo→target cross-attention 제거 |
| `no_spatial` | 공간 그래프(StaticSparseGAT) 제거 |

---

## 7. 추출 메모
- 원본 대비 코드 수정 없음 (그대로 분리). 의존성: `src.{base.engine, base.model, models.exognn, utils.args, utils.dataloader, utils.logging, utils.metrics, utils.project}` + `experiments/exognn/main.py`.
- import 체인 + forward(`[B,T,N,F]→[B,H,N,O]`) 동작 확인 완료.
- `get_dataset_info`는 구버전 dict 방식(`[data_path, adj_path, node_num]` 3-list 반환).
