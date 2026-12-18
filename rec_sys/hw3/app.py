import numpy as np
import pandas as pd
import streamlit as st

from task3 import DEFAULT_MATRIX, encode_sparse, parse_matrix_text, prepare_matrix


def invalidate_result():
    st.session_state.pop("hw3_result", None)


def create_matrix(example=False):
    rows = 6 if example else int(st.session_state["products"])
    columns = 5 if example else int(st.session_state["users"])
    st.session_state["input_matrix"] = DEFAULT_MATRIX.copy() if example else np.zeros((rows, columns))
    st.session_state["version"] = st.session_state.get("version", 0) + 1
    if example:
        st.session_state["products"] = rows
        st.session_state["users"] = columns
        st.session_state["threshold"] = 4.
        st.session_state["input_source"] = "Ручной ввод"
    invalidate_result()


def decode_file(data):
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Не удалось определить кодировку файла.")


def show_matrix(matrix, products, users):
    if 0 in matrix.shape:
        st.info("Матрица пуста: нет товаров и пользователей, удовлетворяющих условиям.")
        return
    st.dataframe(pd.DataFrame(matrix, index=products, columns=users), width="stretch")


def show_sparse(sparse, products):
    st.caption(
        f"Размер: {sparse.shape[0]} x {sparse.shape[1]} · "
        f"Ненулевых элементов: {len(sparse.values)} · "
        f"Ширина ELLPACK: {sparse.ell_values.shape[1]}"
    )
    coo, csr, ell = st.tabs(["COO", "CSR", "ELLPACK"])
    with coo:
        st.write("Каждый ненулевой элемент хранится как значение, номер строки и номер столбца.")
        st.dataframe(pd.DataFrame({"Value": sparse.values, "Row": sparse.rows,
                                   "Col": sparse.columns}), hide_index=True, width="stretch")
    with csr:
        st.write("Value и Col хранят элементы по строкам. RowIndex задаёт границы каждой строки.")
        st.dataframe(pd.DataFrame({"Value": sparse.values, "Col": sparse.columns}),
                     hide_index=True, width="stretch")
        st.markdown("**RowIndex**")
        st.dataframe(pd.DataFrame([sparse.row_index], index=["RowIndex"]), width="stretch")
        st.caption("Строка i занимает срез [RowIndex[i]:RowIndex[i + 1]]. Последний индекс равен числу ненулевых элементов.")
    with ell:
        st.write("В каждой строке одинаковое число слотов - максимум ненулевых элементов в одной строке.")
        if sparse.ell_values.shape[1]:
            slots = [f"Слот {i + 1}" for i in range(sparse.ell_values.shape[1])]
            st.markdown("**Value**")
            st.dataframe(pd.DataFrame(sparse.ell_values, index=products, columns=slots), width="stretch")
            st.markdown("**Column**")
            st.dataframe(pd.DataFrame(sparse.ell_columns, index=products, columns=slots), width="stretch")
        else:
            st.info("Ненулевых элементов нет: массивы ELLPACK имеют ширину 0.")
        st.caption("Value = 0, Column = 0 нужно пропускать по Value; Column = 0 также может обозначать настоящий первый столбец.")


def show_result(result):
    source = result.initial_matrix
    products = [f"P{i + 1}" for i in range(source.shape[0])]
    users = [f"U{i + 1}" for i in range(source.shape[1])]
    kept_products = [products[i] for i in result.product_indices]
    kept_users = [users[i] for i in result.user_indices]
    st.markdown("**1. Матрица предпочтений 0**")
    show_matrix(source, products, users)
    st.markdown("**2. Фильтрация товаров**")
    counts = np.count_nonzero(source, axis=1)
    reasons = [
        "Удалён, все оценки равны 0" if count == 0 else
        "Удалён, средний рейтинг ниже порога" if mean < result.threshold else "Оставлен"
        for count, mean in zip(counts, result.means)
    ]
    st.dataframe(pd.DataFrame({"Товар": products, "Число оценок": counts,
                               "Средний рейтинг": result.means, "Результат": reasons})
                 .style.format({"Средний рейтинг": "{:.3f}"}), hide_index=True, width="stretch")
    removed_users = [user for i, user in enumerate(users) if i not in result.user_indices]
    st.markdown("**3. Удаление неактивных пользователей**")
    st.write("Удалены: " + (", ".join(removed_users) if removed_users else "нет"))
    st.markdown("**4. Матрица предпочтений 1**")
    show_matrix(result.matrix, kept_products, kept_users)
    st.markdown("**5. Разреженное хранение**")
    stage = st.radio("Матрица для хранения", ["После фильтрации", "Исходная"], horizontal=True)
    sparse = result.sparse if stage == "После фильтрации" else encode_sparse(source)
    show_sparse(sparse, kept_products if stage == "После фильтрации" else products)


def main():
    st.set_page_config(page_title="ДЗ 3 · Разреженные матрицы", page_icon="🧮", layout="wide")
    st.title("Хранение разреженных матриц")
    st.write("Исключите товары с низким средним рейтингом и неактивных пользователей, затем получите COO, CSR и ELLPACK.")
    st.caption("Строки - товары, столбцы - пользователи. Оценки от 0 до 5; 0 означает отсутствие оценки.")
    if "input_matrix" not in st.session_state:
        create_matrix(example=True)

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Исходные данные")
        source = st.radio("Способ ввода", ["Ручной ввод", "Загрузить файл"],
                          horizontal=True, key="input_source", on_change=invalidate_result)
        st.button("Пример задания", on_click=create_matrix, kwargs={"example": True}, width="stretch")
        threshold = st.number_input("Минимальный средний рейтинг", min_value=0., max_value=5.,
                                    step=.1, key="threshold", on_change=invalidate_result)
        matrix = None
        valid_size = True
        if source == "Ручной ввод":
            a, b = st.columns(2)
            rows = a.number_input("Количество товаров", 1, 50, step=1, key="products", on_change=invalidate_result)
            columns = b.number_input("Количество пользователей", 1, 50, step=1, key="users", on_change=invalidate_result)
            st.button("Создать матрицу", on_click=create_matrix, width="stretch",
                      disabled=rows is None or columns is None)
            initial = st.session_state["input_matrix"]
            valid_size = (rows, columns) == initial.shape
            if not valid_size:
                st.warning("Нажмите «Создать матрицу», чтобы применить новый размер.")
            frame = pd.DataFrame(initial.astype(float),
                                 index=[f"P{i + 1}" for i in range(initial.shape[0])],
                                 columns=[f"U{i + 1}" for i in range(initial.shape[1])])
            edited = st.data_editor(frame, num_rows="fixed", width="stretch",
                                    key=f"matrix_{st.session_state['version']}",
                                    column_config={name: st.column_config.NumberColumn(
                                        name, min_value=0., max_value=5., step=.1) for name in frame.columns},
                                    on_change=invalidate_result)
            matrix = edited.to_numpy(dtype=float)
        else:
            uploaded = st.file_uploader("Файл с матрицей", type=["txt", "csv"], on_change=invalidate_result)
            st.caption("Без заголовков. Разделители: пробел, табуляция, запятая или точка с запятой. Десятичный знак — точка.")
            if uploaded is not None:
                try:
                    matrix = parse_matrix_text(decode_file(uploaded.getvalue()))
                    show_matrix(matrix, [f"P{i + 1}" for i in range(matrix.shape[0])],
                                [f"U{i + 1}" for i in range(matrix.shape[1])])
                except ValueError as error:
                    st.error(str(error))
        if st.button("Выполнить расчёт", type="primary", width="stretch", disabled=not valid_size):
            invalidate_result()
            try:
                if matrix is None:
                    raise ValueError("Введите матрицу или загрузите файл.")
                if threshold is None:
                    raise ValueError("Заполните минимальный средний рейтинг.")
                st.session_state["hw3_result"] = prepare_matrix(matrix, threshold)
            except ValueError as error:
                st.error(str(error))
    with right:
        st.subheader("Результаты расчёта")
        with st.container(height=780, border=True):
            if "hw3_result" in st.session_state:
                show_result(st.session_state["hw3_result"])
            else:
                st.info("Нажмите кнопку Выполнить расчёт, чтобы увидеть фильтрацию и массивы хранения.")


if __name__ == "__main__":
    main()
