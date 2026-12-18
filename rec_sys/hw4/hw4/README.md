# ДЗ 4 — рекомендации USER-BASED

## Запуск

Из корня `rec_sys` с существующим окружением:

```bash
.venv/bin/python -m streamlit run hw4/app.py
```

Для установки на другом компьютере:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r hw4/requirements.txt
python -m streamlit run hw4/app.py
```

Откройте адрес, который выведет Streamlit, обычно http://localhost:8501.
Если запускаете из распакованной папки `hw4`, используйте `streamlit run app.py`.

Расчёт без интерфейса:

```bash
.venv/bin/python hw4/task4.py
.venv/bin/python hw4/task4.py hw4/task4.txt --count 3
```
