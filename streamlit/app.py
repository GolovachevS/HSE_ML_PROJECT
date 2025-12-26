import gradio as gr
import joblib
import json
import os
import numpy as np
import pandas as pd

# Пути к артефактам
ARTIFACTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "model_hgb.joblib")
CONFIG_PATH = os.path.join(ARTIFACTS_DIR, "config.json")
SCHEMA_PATH = os.path.join(ARTIFACTS_DIR, "schema.json")

# Загрузка артефактов
model = joblib.load(MODEL_PATH)
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = json.load(f)
with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
    schema = json.load(f)

# Функция для построения полного словаря признаков (engineered features)
def build_tx_from_raw(step, tx_type, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest):
    deltaOrig = oldbalanceOrg - newbalanceOrig
    deltaDest = newbalanceDest - oldbalanceDest
    amount_to_oldbalanceOrg = amount / (oldbalanceOrg + 1e-6)
    amount_to_oldbalanceDest = amount / (oldbalanceDest + 1e-6)
    tx = {
        "step": step,
        "type": tx_type,
        "amount": amount,
        "oldbalanceOrg": oldbalanceOrg,
        "newbalanceOrig": newbalanceOrig,
        "oldbalanceDest": oldbalanceDest,
        "newbalanceDest": newbalanceDest,
        "deltaOrig": deltaOrig,
        "deltaDest": deltaDest,
        "amount_to_oldbalanceOrg": amount_to_oldbalanceOrg,
        "amount_to_oldbalanceDest": amount_to_oldbalanceDest,
    }
    return tx

# Инференс-функция
def predict(tx_type, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest, step):
    tx = build_tx_from_raw(
        step=int(step),
        tx_type=tx_type,
        amount=float(amount),
        oldbalanceOrg=float(oldbalanceOrg),
        newbalanceOrig=float(newbalanceOrig),
        oldbalanceDest=float(oldbalanceDest),
        newbalanceDest=float(newbalanceDest),
    )
    row = pd.DataFrame([tx])
    for col in schema["features"]:
        if col not in row.columns:
            row[col] = np.nan
    row = row[schema["features"]]
    score = float(model.predict_proba(row)[:, 1][0])
    threshold = float(config["threshold_t_star"])
    pred = int(score >= threshold)
    if pred == 1:
        label = "<span style='color:red; font-size:1.5em;'>🚨 <b>FRAUD</b></span>"
    else:
        label = "<span style='color:green; font-size:1.5em;'>✅ <b>NON-FRAUD</b></span>"
    result_md = (
        f"**Вероятность fraud:** <b>{score*100:.2f}%</b>  \n"
        f"**Порог (t\\*):** <b>{threshold:.3f}</b>  \n"
        f"**Решение:** {label}"
    )
    return result_md

TX_TYPES = ["CASH_OUT", "TRANSFER", "PAYMENT", "DEBIT", "CASH_IN"]

# Gradio интерфейс
with gr.Blocks() as demo:
    gr.Markdown("# Fraud Detection\nВведите параметры транзакции:")
    with gr.Row():
        tx_type = gr.Dropdown(TX_TYPES, label="Тип операции (type)", value="TRANSFER")
        amount = gr.Number(label="Сумма (amount)", value=5000.0)
        oldbalanceOrg = gr.Number(label="Баланс отправителя ДО (oldbalanceOrg)", value=20000.0)
        newbalanceOrig = gr.Number(label="Баланс отправителя ПОСЛЕ (newbalanceOrig)", value=15000.0)
    with gr.Row():
        oldbalanceDest = gr.Number(label="Баланс получателя ДО (oldbalanceDest)", value=1000.0)
        newbalanceDest = gr.Number(label="Баланс получателя ПОСЛЕ (newbalanceDest)", value=6000.0)
        step = gr.Number(label="Временной шаг (step)", value=10)
    btn = gr.Button("Проверить")
    out = gr.Markdown(label="Результат")

    btn.click(
        predict,
        inputs=[tx_type, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest, step],
        outputs=out,
    )

if __name__ == "__main__":
    demo.launch()
