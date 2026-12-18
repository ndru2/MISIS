import json
from pathlib import Path

import streamlit as st

from task6 import calculate, read_scenario


EXAMPLE = Path(__file__).with_name("homework6_data.json")


def set_scenario(scenario):
    st.session_state.source = scenario.to_data()
    st.session_state.revision = st.session_state.get("revision", 0) + 1
    st.session_state.pop("calculation", None)


def load_example():
    set_scenario(read_scenario(json.loads(EXAMPLE.read_text(encoding="utf-8"))))


def edit_rules(rules, revision):
    st.markdown("**База правил**")
    st.caption("Меры от 0 до 1. Для новой строки укажите уникальный код правила.")
    return st.data_editor(
        rules, key=f"rules_{revision}", num_rows="dynamic",
        hide_index=True, width="stretch",
        column_config={
            "id": st.column_config.TextColumn("Код", width=65, required=True),
            "condition": st.column_config.TextColumn("Условие", width=240, required=True),
            "mb": st.column_config.NumberColumn("Доверие", min_value=0., max_value=1.,
                                                width=100, format="%.4f", required=True),
            "md": st.column_config.NumberColumn("Недоверие", min_value=0., max_value=1.,
                                                width=115, format="%.4f", required=True),
        },
    )


def edit_evidence(number, initial, rule_ids, revision):
    st.markdown(f"**Свидетельство E{number}**")
    key = f"evidence_{revision}_{number}"
    left, middle, right = st.columns([2, 1, 2])
    operation = middle.selectbox(
        "Операция", ("И", "ИЛИ"), index=int(initial.get("operation") == "ИЛИ"),
        key=f"{key}_operation",
    )
    evidence = {"operation": operation}
    for field, name, column in (("first", "Первое правило", left),
                                ("second", "Второе правило", right)):
        field_key = f"{key}_{field}"
        selected = st.session_state.get(field_key, initial.get(field))
        if not initial and field_key not in st.session_state:
            index = int(field == "second")
            selected = rule_ids[index] if index < len(rule_ids) else None
        if selected not in rule_ids:
            # Сбросить выбор правила, удалённого из таблицы.
            st.session_state.pop(field_key, None)
        evidence[field] = column.selectbox(
            name, rule_ids, index=rule_ids.index(selected) if selected in rule_ids else None,
            key=field_key, placeholder="Выберите правило",
        )
        evidence[f"not_{field}"] = column.checkbox(
            f"НЕ · {name.lower()}", value=initial.get(f"not_{field}", False),
            key=f"{field_key}_not",
        )
    return evidence


def show_evidence(number, evidence, result, rules):
    st.markdown(f"**E{number} · {evidence.operation}**")
    rows = []
    for operand, measures in zip(evidence.operands, result.inputs):
        rule = rules[operand.rule_id]
        trust = f"{measures.trust:.4f}"
        distrust = f"{measures.distrust:.4f}"
        prefix = ""
        if operand.negated:
            prefix = "НЕ "
            trust = f"1 − {rule.measures.trust:.4f} = {trust}"
            distrust = f"1 − {rule.measures.distrust:.4f} = {distrust}"
        rows.append({"Правило": f"{prefix}{operand.rule_id} · {rule.condition}",
                     "Доверие": trust, "Недоверие": distrust})
    st.dataframe(rows, hide_index=True, width="stretch")
    operator = {"И": "min", "ИЛИ": "max"}[evidence.operation]
    first, second = result.inputs
    st.latex(
        rf"MD(E_{number}) = \{operator}({first.trust:.4f}, {second.trust:.4f})"
        rf" = {result.measures.trust:.4f}"
    )
    st.latex(
        rf"MND(E_{number}) = \{operator}({first.distrust:.4f}, {second.distrust:.4f})"
        rf" = {result.measures.distrust:.4f}"
    )


def show_result(scenario, result):
    st.text(scenario.hypothesis)
    confidence = result.confidence
    st.metric("Коэффициент уверенности", f"{confidence:+.4f}" if confidence else "0.0000")
    st.caption("Диапазон коэффициента от −1 до +1.")
    if confidence > 0:
        st.success("Свидетельства поддерживают гипотезу.")
    elif confidence < 0:
        st.warning("Свидетельства ослабляют гипотезу.")
    else:
        st.info("Меры доверия и недоверия равны.")

    a, b = st.columns(2)
    a.metric("Доверие MD", f"{result.measures.trust:.4f}")
    b.metric("Недоверие MND", f"{result.measures.distrust:.4f}")

    with st.expander("Ход расчёта", expanded=True):
        for number, (item, step) in enumerate(zip(scenario.evidence, result.evidence), 1):
            show_evidence(number, item, step, scenario.rules)
        if len(result.evidence) == 2:
            st.markdown("**Объединение свидетельств**")
            first, second = (step.measures for step in result.evidence)
            for label, a, b, combined in (
                ("MD", first.trust, second.trust, result.measures.trust),
                ("MND", first.distrust, second.distrust, result.measures.distrust),
            ):
                st.latex(rf"{label}(H) = 1 - (1 - {a:.4f})(1 - {b:.4f}) = {combined:.4f}")
        st.latex(
            rf"KU = MD(H) - MND(H) = {result.measures.trust:.4f}"
            rf" - {result.measures.distrust:.4f} = {confidence:.4f}"
        )


def main():
    st.set_page_config(page_title="ДЗ 6 · Коэффициент уверенности", page_icon="🧮", layout="wide")
    st.title("Коэффициент уверенности гипотезы")
    st.write("Задайте одно или два свидетельства и рассчитайте коэффициент по формуле Шортлиффа.")
    if "source" not in st.session_state:
        load_example()

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Исходные данные")
        st.button("Пример из Excel", on_click=load_example)
        with st.expander("Загрузить сценарий"):
            uploaded = st.file_uploader("Файл сценария JSON", type=["json"])
            if st.button("Применить файл", disabled=uploaded is None):
                try:
                    data = json.loads(uploaded.getvalue().decode("utf-8-sig"))
                    set_scenario(read_scenario(data))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    st.error("Не удалось прочитать JSON. Проверьте структуру файла и кодировку UTF-8.")
                except ValueError as error:
                    st.error(str(error))

        source = st.session_state.source
        revision = st.session_state.revision
        hypothesis = st.text_input("Гипотеза", source["hypothesis"], key=f"hypothesis_{revision}")
        rules = edit_rules(source["rules"], revision)
        rule_ids = list(dict.fromkeys(
            row["id"].strip() for row in rules if isinstance(row.get("id"), str) and row["id"].strip()
        ))
        count = st.radio("Количество свидетельств", [1, 2], index=len(source["evidence"]) - 1,
                         horizontal=True, key=f"count_{revision}")
        evidence = [
            edit_evidence(i + 1, source["evidence"][i] if i < len(source["evidence"]) else {},
                          rule_ids, revision)
            for i in range(count)
        ]
        data = {"hypothesis": hypothesis, "rules": rules, "evidence": evidence}
        try:
            scenario = read_scenario(data)
        except ValueError as error:
            scenario = None
            validation_error = str(error)

        previous = st.session_state.get("calculation")
        if previous and previous[0] != scenario:
            st.session_state.pop("calculation")
        if st.button("Рассчитать коэффициент", type="primary", width="stretch"):
            if scenario is None:
                st.error(validation_error)
            else:
                st.session_state.calculation = (scenario, calculate(scenario))
        if scenario is not None:
            st.download_button("Скачать сценарий JSON",
                               json.dumps(scenario.to_data(), ensure_ascii=False, indent=2),
                               file_name="homework6_data.json", mime="application/json")

    with right:
        st.subheader("Результаты расчёта")
        with st.container(border=True):
            if "calculation" in st.session_state:
                show_result(*st.session_state.calculation)
            else:
                st.info("Нажмите «Рассчитать коэффициент», чтобы увидеть результат и ход вычислений.")


if __name__ == "__main__":
    main()
