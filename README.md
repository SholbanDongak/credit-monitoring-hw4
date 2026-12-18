# HW4 — Мониторинг ML-модели (credit-g)

## Что сделано
1. Датасет: sklearn.datasets.fetch_openml("credit-g"), target = good/bad.
2. Модель: CatBoostClassifier, eval_metric=F1.
3. Дрифт: age +5 лет, распределение target → 50/50.
4. Evidently 0.7.23: DataDriftPreset(drift_share=0.05).
5. Fairness по sex: Fairlearn MetricFrame, DPD и EOD.
6. F1 → Pushgateway → Prometheus → Alertmanager → webhook.

## Стек
- Python 3.13, venv
- CatBoost 1.2.10
- Evidently 0.7.23
- Fairlearn 0.15.0
- prometheus-client 0.27.0
- Prometheus v2.54.1, Pushgateway v1.9.0, Alertmanager v0.27.0 (Docker)

## Как запустить
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
docker compose up -d
python monitoring_pipeline.py

## Результаты прогона

### Дрифт (Evidently)
- dataset drift: True
- share of drifted columns: 0.0909 (2 из 22)
- age drift: True, p-value = 3.3e-08 (K-S)
- target drift: True, p-value = 5.7e-07 (Z-test)
- prediction drift: False, p-value = 0.62

### Качество модели
- F1 reference: 0.844
- F1 current: 0.694
- Δ: −0.150

### Fairness по sex (current)
- female: selection_rate 0.781, F1 0.672, TPR 0.909, FPR 0.673
- male: selection_rate 0.789, F1 0.704, TPR 0.887, FPR 0.684
- DPD: 0.008 (< 0.10)
- EOD: 0.022 (< 0.10)

### Алерты (Alertmanager → webhook)
- ModelF1BelowThreshold: Firing (0.694 < 0.70)
- DataDriftDetected: Firing (model_data_drift_detected == 1)
- FairnessGapHigh: OK (DPD 0.008 < 0.10)

## Где смотреть
- Evidently: evidently_drift_report.html
- Prometheus: http://localhost:9090
- Alertmanager: http://localhost:9093
- Pushgateway: http://localhost:9091

## Скриншоты
См. artifacts/screenshots/.
