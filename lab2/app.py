"""Запуск: python app.py (з папки lab2, після навчання ноутбука)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gradio as gr
from lab2_utils import load_checkpoint, predict_frame, RAW_FEATURES

ROOT = Path(__file__).resolve().parent

def build_app(root=ROOT):
    root = Path(root)
    paths = sorted((root / "models").glob("*.pt"))
    if not paths:
        raise RuntimeError("Спочатку виконайте навчання у nn_task.ipynb.")
    loaded = {p.stem: load_checkpoint(p) for p in paths}
    validation = pd.read_csv(root / "validation_results.csv")
    chosen = validation.sort_values("val_MSE").iloc[0]["name"]

    def predict_all(selected, season, year, month, hour, holiday, weekday,
                    workingday, weather, temperature, humidity, wind):
        row = dict(zip(RAW_FEATURES, [season, year, month, hour, holiday, weekday,
                                    workingday, weather, temperature, humidity, wind]))
        frame = pd.DataFrame([row])
        try:
            predictions = {name: float(predict_frame(model, checkpoint["preprocessing"], frame)[0])
                           for name, (model, checkpoint) in loaded.items()}
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        table = pd.DataFrame({"Модель": predictions.keys(), "Прогноз прокатів за годину": predictions.values()})
        fig, ax = plt.subplots(figsize=(9, 4))
        colors = ["#2563eb" if name == selected else "#94a3b8" for name in predictions]
        ax.barh(list(predictions), list(predictions.values()), color=colors)
        ax.set_xlabel("Прокатів за годину (сирий прогноз)")
        ax.set_title("Порівняння всіх навчених варіантів")
        fig.tight_layout()
        plt.close(fig)
        return predictions[selected], table, fig

    with gr.Blocks(title="Лабораторна 2 — Bike Sharing") as demo:
        gr.Markdown("# Прогноз погодинного прокату велосипедів\n"
                    "Порівняння лінійної регресії та нейромереж на однакових даних. "
                    "Моделі навчені на записах 2011–2012 років. "
                    "Вхідні погодні показники нормовані; прогноз дробовий і може бути від’ємним.")
        with gr.Row():
            with gr.Column():
                selected = gr.Dropdown(list(loaded), value=chosen, label="Основна модель (обрана за validation)")
                season = gr.Dropdown([( "Зима (1)", 1), ("Весна (2)", 2), ("Літо (3)", 3), ("Осінь (4)", 4)], value=2, label="Сезон (кодування UCI)")
                year = gr.Dropdown([("2011", 0), ("2012", 1)], value=1, label="Рік")
                month = gr.Slider(1, 12, value=5, step=1, label="Місяць")
                hour = gr.Slider(0, 23, value=17, step=1, label="Година")
                weekday = gr.Dropdown([("Неділя", 0), ("Понеділок", 1), ("Вівторок", 2), ("Середа", 3), ("Четвер", 4), ("П’ятниця", 5), ("Субота", 6)], value=2, label="День тижня")
                holiday = gr.Dropdown([("Ні", 0), ("Так", 1)], value=0, label="Свято")
                workingday = gr.Dropdown([("Ні", 0), ("Так", 1)], value=1, label="Робочий день")
                weather = gr.Dropdown([("Ясно", 1), ("Туман / хмарно", 2), ("Невеликий дощ / сніг", 3), ("Сильні опади", 4)], value=1, label="Погода")
                temperature = gr.Slider(0, 1, value=0.6, label="Температура temp (нормована UCI)")
                humidity = gr.Slider(0, 1, value=0.5, label="Вологість hum (частка)")
                wind = gr.Slider(0, 1, value=0.15, label="Вітер windspeed (нормований UCI)")
                button = gr.Button("Порівняти моделі", variant="primary")
            with gr.Column():
                output = gr.Number(label="Прогноз обраної моделі")
                table = gr.Dataframe(interactive=False, label="Усі варіанти")
                plot = gr.Plot()
        button.click(predict_all, inputs=[selected, season, year, month, hour, holiday,
                                         weekday, workingday, weather, temperature, humidity, wind],
                     outputs=[output, table, plot], api_name="predict")
        gr.Markdown("Метрики та графіки навчання наведені у ноутбуці. "
                    "`casual` і `registered` не використовуються як вхідні ознаки.")
    return demo, predict_all

if __name__ == "__main__":
    demo, _ = build_app()
    demo.launch(server_name="127.0.0.1", share=False, inbrowser=True)
