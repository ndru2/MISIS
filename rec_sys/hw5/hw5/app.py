import numpy as np
import pandas as pd
import streamlit as st

from task5 import DEFAULT_MATRIX, parse_matrix_text, recommend


def invalidate_result():
    st.session_state.pop('hw5_result', None)


def create_matrix(example=None):
    if example:
        matrix = DEFAULT_MATRIX if example == 'excel' else np.column_stack((DEFAULT_MATRIX, np.zeros(DEFAULT_MATRIX.shape[0])))
        st.session_state['products'], st.session_state['users'] = matrix.shape
        st.session_state['input_source'] = 'Ручной ввод'
    else:
        matrix = np.zeros((int(st.session_state['products']), int(st.session_state['users'])))
    st.session_state['input_matrix'] = matrix.copy()
    st.session_state['version'] = st.session_state.get('version', 0) + 1
    invalidate_result()


def show_matrix(matrix, products=None, users=None):
    st.dataframe(pd.DataFrame(matrix,
                 index=products or [f'P{i + 1}' for i in range(matrix.shape[0])],
                 columns=users or [f'U{i + 1}' for i in range(matrix.shape[1])]), width='stretch')


def summary_frame(result):
    return pd.DataFrame([{
        'Пользователь': f"U{row['user'] + 1}",
        'Товар': '—' if row['product'] is None else f"P{row['product'] + 1}",
        'Прогноз': row['prediction'],
        'Решение': (f"По популярности (средний рейтинг {result.product_means[row['product']]:.4f})"
                    if row['new'] and row['product'] is not None else row['message']),
    } for row in result.decisions], columns=['Пользователь', 'Товар', 'Прогноз', 'Решение'])


def show_details(result, row):
    user, product = row['user'], row['product']
    if row['new']:
        st.info(f'U{user + 1}: все оценки равны 0. Используем рекомендацию по популярности.')
        st.dataframe(pd.DataFrame({'Товар': [f'P{i + 1}' for i in range(len(result.product_means))],
                                  'Средний рейтинг': result.product_means}),
                     hide_index=True, width='stretch')
        if product is None:
            st.warning('Нет ни одного оценённого товара — рекомендация невозможна.')
        else:
            st.success(f'Рекомендуем P{product + 1}: средний рейтинг {result.product_means[product]:.3f}.')
        return
    st.markdown('**1. Матрица косинусного подобия товаров**')
    products = [product] + row['neighbours']
    labels = [f'P{p + 1}' for p in products]
    show_matrix(result.similarities[np.ix_(products, products)], labels, labels)
    st.caption('Первый товар — прогнозируемый. Сходство считается по полным строкам исходной матрицы; диагональ = 0.')
    st.markdown('**2. Матрица оценок похожих товаров**')
    show_matrix(result.matrix[products, :], products=labels)
    st.caption('Сначала выбираются Top-N товаров или товары с cos ≥ R. В прогноз входят только товары с положительным сходством и известной оценкой целевого пользователя. Пропуски не заменяются нулями в формуле.')
    st.markdown('**3. Прогноз оценки и решение**')
    st.latex(r'Pr_{a,i}=\frac{\sum_{j\in K}r_{a,j}\cos(i,j)}{\sum_{j\in K}|\cos(i,j)|}')
    st.caption('K — выбранные похожие товары, оценённые пользователем a. Центрирование по средней не применяется.')
    if row['prediction'] is None:
        st.warning(row['message'] + '. Прогноз не вычисляется.')
        return
    st.dataframe(pd.DataFrame({'Товар': [f'P{p + 1}' for p in row['used']],
                              'Оценка пользователя': row['ratings'], 'Сходство': row['weights'],
                              'Вклад': row['contributions']}).style.format(precision=4),
                 hide_index=True, width='stretch')
    st.write(f"Средняя оценка U{user + 1}: **{result.user_means[user]:.4f}**. "
             f"Числитель: **{row['numerator']:.4f}**; знаменатель: **{row['denominator']:.4f}**.")
    st.write(f"Прогноз = {row['numerator']:.4f} / {row['denominator']:.4f} = **{row['prediction']:.4f}**")
    criterion = (f"Прогноз ≥ средней оценке пользователя ({result.user_means[user]:.4f})"
                 if result.decision_rule == 'mean' else f'Прогноз ≥ {result.rating_limit:g}')
    st.caption(criterion + '. Решение принимается до округления.')
    (st.success if row['recommend'] else st.info)(f"{row['message']} P{product + 1} пользователю U{user + 1}.")


def show_result(result):
    accepted = sum(row['recommend'] for row in result.decisions)
    a, b = st.columns(2)
    a.metric('Рекомендаций', accepted)
    b.metric('Проверенных решений', len(result.decisions))
    overview, detail, matrices = st.tabs(['Рекомендации', 'Ход расчёта', 'Матрицы'])
    with overview:
        if not result.decisions:
            st.info('Все товары уже оценены. Нет пар для прогноза.')
        else:
            frame = summary_frame(result)
            display = frame.assign(Прогноз=frame['Прогноз'].map(
                lambda value: '—' if pd.isna(value) else f'{value:.4f}'))
            st.dataframe(display, hide_index=True, width='stretch')
            st.download_button('Скачать результаты CSV', frame.to_csv(index=False).encode('utf-8-sig'),
                               file_name='recommendations.csv', mime='text/csv')
        st.markdown('**Самый рейтинговый товар**')
        if result.popular is None:
            st.info('Нет оценённых товаров.')
        else:
            st.write(f'P{result.popular + 1} · средний рейтинг **{result.product_means[result.popular]:.4f}**')
        st.caption('Средние считаются без нулей. При равенстве рейтингов или сходства выбирается первый по номеру.')
    with detail:
        if result.decisions:
            index = st.selectbox('Пара для подробного расчёта', range(len(result.decisions)),
                                 format_func=lambda i: f"U{result.decisions[i]['user'] + 1} / " + (
                                     'нет товара' if result.decisions[i]['product'] is None else
                                     f"P{result.decisions[i]['product'] + 1}") + (
                                         ' · новый пользователь' if result.decisions[i]['new'] else ''),
                                 key='detail_pair')
            show_details(result, result.decisions[index])
        else:
            st.info('Все товары уже оценены.')
    with matrices:
        st.markdown('**Исходная матрица предпочтений**')
        show_matrix(result.matrix)
        st.markdown('**Сходство всех товаров**')
        labels = [f'P{i + 1}' for i in range(result.matrix.shape[0])]
        show_matrix(result.similarities, labels, labels)
        st.caption('Товар с нулевым вектором имеет сходство 0 со всеми товарами.')


def main():
    st.set_page_config(page_title='ДЗ 5 · ITEM-BASED', page_icon='🧮', layout='wide')
    st.title('Рекомендации по похожим товарам')
    st.write('ITEM-BASED: выберите похожие товары, получите прогнозы и рекомендации товаров.')
    st.caption('Строки — товары, столбцы — пользователи. Оценки от 0 до 5; 0 означает отсутствие оценки.')
    if 'input_matrix' not in st.session_state:
        create_matrix('excel')
    left, right = st.columns([1, 1], gap='large')
    with left:
        st.subheader('Исходные данные')
        source = st.radio('Способ ввода', ['Ручной ввод', 'Загрузить файл'],
                          horizontal=True, key='input_source', on_change=invalidate_result)
        a, b = st.columns(2)
        a.button('Пример задания', on_click=create_matrix, args=('excel',), width='stretch')
        b.button('Пример с новым пользователем', on_click=create_matrix, args=('cold_start',), width='stretch')
        matrix, valid_size = None, True
        if source == 'Ручной ввод':
            a, b = st.columns(2)
            rows = a.number_input('Количество товаров', 1, 50, key='products', on_change=invalidate_result)
            columns = b.number_input('Количество пользователей', 1, 50, key='users', on_change=invalidate_result)
            st.button('Создать матрицу', on_click=create_matrix, width='stretch',
                      disabled=rows is None or columns is None)
            initial = st.session_state['input_matrix']
            valid_size = (rows, columns) == initial.shape
            if not valid_size:
                st.warning('Нажмите «Создать матрицу», чтобы применить новый размер.')
            frame = pd.DataFrame(initial, index=[f'P{i + 1}' for i in range(initial.shape[0])],
                                 columns=[f'U{i + 1}' for i in range(initial.shape[1])])
            matrix = st.data_editor(frame, width='stretch', num_rows='fixed',
                                    key=f"matrix_{st.session_state['version']}", on_change=invalidate_result,
                                    column_config={c: st.column_config.NumberColumn(
                                        c, min_value=0., max_value=5., step=.1) for c in frame.columns}).to_numpy(dtype=float)
        else:
            uploaded = st.file_uploader('Файл с матрицей', type=['txt', 'csv'], on_change=invalidate_result)
            st.caption('Без заголовков. Разделители: пробел, табуляция, запятая или точка с запятой. Десятичный знак — точка.')
            if uploaded is not None:
                try:
                    data = uploaded.getvalue()
                    try:
                        text = data.decode('utf-8-sig')
                    except UnicodeDecodeError:
                        text = data.decode('cp1251')
                    matrix = parse_matrix_text(text)
                    show_matrix(matrix)
                except (ValueError, UnicodeError) as error:
                    st.error(str(error))
        method = st.radio('Отбор похожих товаров', ['Top-N', 'Порог сходства'],
                          horizontal=True, on_change=invalidate_result)
        count = st.number_input('Количество соседей N', 1, 50, value=3, key='count',
                                disabled=method != 'Top-N', on_change=invalidate_result)
        similarity_limit = st.number_input('Минимальное сходство R', 0., 1., value=.85, step=.05,
                                           key='similarity_limit', disabled=method == 'Top-N', on_change=invalidate_result)
        decision = st.radio('Правило рекомендации', ['Не ниже средней пользователя', 'Не ниже заданного порога'],
                            on_change=invalidate_result)
        rating_limit = st.number_input('Порог прогноза', 0., 5., value=4.5, step=.1,
                                       disabled=decision != 'Не ниже заданного порога', on_change=invalidate_result)
        if st.button('Рассчитать рекомендации', type='primary', width='stretch', disabled=not valid_size):
            invalidate_result()
            st.session_state.pop('detail_pair', None)
            try:
                if matrix is None:
                    raise ValueError('Введите матрицу или загрузите файл.')
                st.session_state['hw5_result'] = recommend(
                    matrix, method='top' if method == 'Top-N' else 'threshold', count=count,
                    similarity_limit=similarity_limit, decision_rule='mean' if decision.startswith('Не ниже') else 'threshold',
                    rating_limit=rating_limit)
            except (ValueError, TypeError) as error:
                st.error('Заполните все числовые параметры.' if isinstance(error, TypeError) else str(error))
    with right:
        st.subheader('Результаты расчёта')
        with st.container(border=True):
            if 'hw5_result' in st.session_state:
                show_result(st.session_state['hw5_result'])
            else:
                st.info('Нажмите «Рассчитать рекомендации», чтобы увидеть прогнозы и ход вычислений.')


if __name__ == '__main__':
    main()
