"""ДЗ 3. Четыре способа компактного хранения матрицы предпочтений."""

import tkinter as tk
from tkinter import ttk, messagebox


# Примеры служат только для проверки. Матрицу можно изменить прямо в окне.
preferences_example = [
    [5, 4, 5, 0, 5],
    [5, 5, 5, 0, 5],
    [5, 4, 4, 0, 5],
    [4, 3, 4, 0, 3],
    [0, 0, 0, 0, 0],
    [4, 5, 5, 0, 1],
]

sparse_example = [
    [1, 0, 0, 0, 2, 0],
    [0, 0, 3, 4, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, 8, 0, 5],
    [0, 0, 0, 0, 0, 0],
    [0, 7, 1, 0, 0, 6],
]


def to_coo(matrix):
    """Сохраняет ненулевые значения и номера их строк и столбцов."""
    values = []
    rows = []
    columns = []

    for i in range(len(matrix)):
        for j in range(len(matrix[i])):
            if matrix[i][j] != 0:
                values.append(matrix[i][j])
                rows.append(i)
                columns.append(j)

    return values, rows, columns


def to_csr(matrix):
    """Сохраняет ненулевые значения, столбцы и указатели на строки."""
    values = []
    columns = []
    row_index = [0]

    for i in range(len(matrix)):
        for j in range(len(matrix[i])):
            if matrix[i][j] != 0:
                values.append(matrix[i][j])
                columns.append(j)
        row_index.append(len(values))

    return values, columns, row_index


def to_ellpack(matrix):
    """Хранит значения и индексы столбцов в двух матрицах."""
    width = 0
    for row in matrix:
        count = 0
        for value in row:
            if value != 0:
                count += 1
        width = max(width, count)

    values = []
    columns = []
    for row in matrix:
        row_values = []
        row_columns = []
        for j in range(len(row)):
            if row[j] != 0:
                row_values.append(row[j])
                row_columns.append(j)

        while len(row_values) < width:
            row_values.append(0)
            row_columns.append(-1)

        values.append(row_values)
        columns.append(row_columns)

    return values, columns


def reduce_matrix(matrix, limit):
    """Удаляет неактивных пользователей и товары с рейтингом <= порога."""
    product_names = []
    user_names = []
    removed_products = []
    removed_users = []

    for j in range(len(matrix[0])):
        active = False
        for i in range(len(matrix)):
            if matrix[i][j] != 0:
                active = True
        if active:
            user_names.append(j)
        else:
            removed_users.append(f"U{j + 1}")

    for i in range(len(matrix)):
        ratings = []
        for value in matrix[i]:
            if value != 0:
                ratings.append(value)

        if len(ratings) == 0:
            removed_products.append(f"P{i + 1} (нет оценок)")
        else:
            average = sum(ratings) / len(ratings)
            if average <= limit:
                removed_products.append(f"P{i + 1} (среднее {average:g})")
            else:
                product_names.append(i)

    result = []
    for i in product_names:
        result.append([matrix[i][j] for j in user_names])

    return result, product_names, user_names, removed_products, removed_users


def number(value):
    return f"{value:g}"


def show_matrix(matrix, products=None, users=None):
    """Создаёт текстовую таблицу с названиями строк и столбцов."""
    if not matrix:
        return "Нет оставшихся товаров.\n"
    if not matrix[0]:
        return "Нет активных пользователей.\n"

    if products is None:
        products = list(range(len(matrix)))
    if users is None:
        users = list(range(len(matrix[0])))

    width = max(7, max(len(number(v)) for row in matrix for v in row) + 2)
    text = " " * 6
    for j in users:
        text += f"{'U' + str(j + 1):>{width}}"
    text += "\n"

    for k in range(len(matrix)):
        text += f"{'P' + str(products[k] + 1):<6}"
        for value in matrix[k]:
            text += f"{number(value):>{width}}"
        text += "\n"
    return text


def show_rows(rows):
    if not rows:
        return "(нет строк)\n"
    return "\n".join("[" + ", ".join(number(x) for x in row) + "]" for row in rows) + "\n"


class Application:
    def __init__(self, root):
        self.root = root
        self.root.title("ДЗ 3 — Компактное хранение матриц")
        self.root.geometry("1220x760")
        self.root.minsize(850, 570)
        self.root.configure(bg="#f4f6fa")

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#f4f6fa")
        style.configure("TLabel", background="#f4f6fa", font=("Segoe UI", 10))
        style.configure("TButton", padding=(9, 7), font=("Segoe UI", 10))
        style.configure("TLabelframe", background="#f4f6fa")
        style.configure("TLabelframe.Label", background="#f4f6fa", font=("Segoe UI", 11, "bold"))
        style.configure("TNotebook", background="#f4f6fa")
        style.configure("TNotebook.Tab", padding=(14, 9))

        ttk.Label(root, text="Четыре способа хранения матрицы предпочтений",
                  font=("Segoe UI", 18, "bold")).pack(anchor="w", padx=20, pady=(18, 4))
        ttk.Label(root, text="COO · CSR · ELLPACK · Удаление низкорейтинговых товаров и неактивных пользователей").pack(
            anchor="w", padx=20, pady=(0, 14))

        content = ttk.Frame(root)
        content.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        content.columnconfigure(0, weight=4)
        content.columnconfigure(1, weight=6)
        content.rowconfigure(0, weight=1)

        left = ttk.LabelFrame(content, text="Исходная матрица", padding=12)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        right = ttk.LabelFrame(content, text="Результаты всех четырёх способов", padding=12)
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))

        sizes = ttk.Frame(left)
        sizes.pack(fill="x", pady=(0, 8))
        ttk.Label(sizes, text="Строк:").pack(side="left")
        self.row_count = ttk.Entry(sizes, width=5)
        self.row_count.pack(side="left", padx=(6, 12))
        ttk.Label(sizes, text="Столбцов:").pack(side="left")
        self.col_count = ttk.Entry(sizes, width=5)
        self.col_count.pack(side="left", padx=(6, 12))
        ttk.Button(sizes, text="Создать", command=self.create_empty).pack(side="left")

        settings = ttk.Frame(left)
        settings.pack(fill="x", pady=(0, 10))
        ttk.Label(settings, text="Удалять товары со средним рейтингом ≤").pack(side="left")
        self.limit = ttk.Entry(settings, width=6)
        self.limit.insert(0, "4")
        self.limit.pack(side="left", padx=6)

        samples = ttk.Frame(left)
        samples.pack(fill="x", pady=(0, 10))
        ttk.Button(samples, text="Матрица предпочтений", command=lambda: self.fill_example(preferences_example)).pack(
            side="left", padx=(0, 8))
        ttk.Button(samples, text="Разреженная 6 × 6", command=lambda: self.fill_example(sparse_example)).pack(
            side="left")

        ttk.Label(left, text="0 = нет оценки. Ячейки можно редактировать.").pack(anchor="w", pady=(0, 8))

        matrix_box = ttk.Frame(left)
        matrix_box.pack(fill="both", expand=True)
        matrix_box.rowconfigure(0, weight=1)
        matrix_box.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(matrix_box, bg="white", highlightthickness=1,
                                highlightbackground="#d9dfe8")
        self.canvas.grid(row=0, column=0, sticky="nsew")
        scroll_y = ttk.Scrollbar(matrix_box, orient="vertical", command=self.canvas.yview)
        scroll_x = ttk.Scrollbar(matrix_box, orient="horizontal", command=self.canvas.xview)
        scroll_y.grid(row=0, column=1, sticky="ns")
        scroll_x.grid(row=1, column=0, sticky="ew")
        self.canvas.configure(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)

        self.matrix_frame = tk.Frame(self.canvas, bg="white")
        self.canvas.create_window((0, 0), window=self.matrix_frame, anchor="nw")
        self.matrix_frame.bind("<Configure>", lambda event: self.canvas.configure(
            scrollregion=self.canvas.bbox("all")))
        self.cells = []
        self.rows = 0
        self.cols = 0

        ttk.Button(left, text="Рассчитать все 4 способа", command=self.calculate).pack(
            fill="x", pady=(12, 0))

        notebook = ttk.Notebook(right)
        notebook.pack(fill="both", expand=True)
        self.outputs = {}
        for name in ["Всё", "COO", "CSR", "ELLPACK", "Сокращение"]:
            frame = ttk.Frame(notebook)
            notebook.add(frame, text=name)
            frame.rowconfigure(0, weight=1)
            frame.columnconfigure(0, weight=1)
            area = tk.Text(frame, font=("Consolas", 10), wrap="none", bg="white",
                           fg="#293241", padx=12, pady=12, relief="solid", bd=1)
            area.grid(row=0, column=0, sticky="nsew")
            ys = ttk.Scrollbar(frame, orient="vertical", command=area.yview)
            xs = ttk.Scrollbar(frame, orient="horizontal", command=area.xview)
            ys.grid(row=0, column=1, sticky="ns")
            xs.grid(row=1, column=0, sticky="ew")
            area.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
            self.outputs[name] = area

        self.status = ttk.Label(root, text="", foreground="#4b6281")
        self.status.pack(anchor="w", padx=20, pady=(0, 12))

        self.fill_example(preferences_example)
        self.calculate()

    def build_matrix(self, rows, cols, values=None):
        for child in self.matrix_frame.winfo_children():
            child.destroy()
        self.cells = []
        self.rows, self.cols = rows, cols

        for j in range(cols):
            tk.Label(self.matrix_frame, text=f"U{j + 1}", bg="white",
                     fg="#44536a", width=6).grid(row=0, column=j + 1, padx=2, pady=10)

        for i in range(rows):
            tk.Label(self.matrix_frame, text=f"P{i + 1}", bg="white",
                     fg="#44536a", width=5).grid(row=i + 1, column=0, padx=4)
            row_entries = []
            for j in range(cols):
                entry = tk.Entry(self.matrix_frame, width=7, justify="center",
                                 relief="solid", bd=1, font=("Segoe UI", 10))
                entry.grid(row=i + 1, column=j + 1, padx=3, pady=4, ipady=7)
                entry.insert(0, number(values[i][j]) if values is not None else "0")
                row_entries.append(entry)
            self.cells.append(row_entries)

        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)

    def fill_example(self, matrix):
        self.row_count.delete(0, "end")
        self.row_count.insert(0, str(len(matrix)))
        self.col_count.delete(0, "end")
        self.col_count.insert(0, str(len(matrix[0])))
        self.build_matrix(len(matrix), len(matrix[0]), matrix)

    def create_empty(self):
        try:
            rows = int(self.row_count.get())
            cols = int(self.col_count.get())
            if rows < 1 or cols < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("Ошибка", "Введите положительное количество строк и столбцов.")
            return
        self.build_matrix(rows, cols)

    def read_matrix(self):
        if self.row_count.get().strip() != str(self.rows) or self.col_count.get().strip() != str(self.cols):
            raise ValueError("После изменения размеров нажмите «Создать».")

        matrix = []
        for i in range(self.rows):
            row = []
            for j in range(self.cols):
                try:
                    value = float(self.cells[i][j].get().replace(",", "."))
                    if value < 0 or value != value or value == float("inf"):
                        raise ValueError
                except ValueError:
                    raise ValueError(f"Некорректное число в ячейке P{i + 1}, U{j + 1}.")
                row.append(value)
            matrix.append(row)
        return matrix

    def calculate(self):
        try:
            matrix = self.read_matrix()
            limit = float(self.limit.get().replace(",", "."))
            if limit < 0 or limit != limit or limit == float("inf"):
                raise ValueError("Порог должен быть неотрицательным числом.")
        except ValueError as error:
            messagebox.showerror("Ошибка ввода", str(error))
            return

        values, rows, cols = to_coo(matrix)
        csr_values, csr_cols, row_index = to_csr(matrix)
        ell_values, ell_cols = to_ellpack(matrix)
        reduced, products, users, removed_products, removed_users = reduce_matrix(matrix, limit)

        source = "ИСХОДНАЯ МАТРИЦА\n\n" + show_matrix(matrix)
        coo = ("1. COO — КООРДИНАТНЫЙ ФОРМАТ\n\n"
               f"Value = {values}\nRow   = {rows}\nCol   = {cols}\n")
        csr = ("2. CSR — СТРОЧНО-ИНДЕКСНЫЙ ФОРМАТ\n\n"
               f"Value    = {csr_values}\nCol      = {csr_cols}\nRowIndex = {row_index}\n")
        ell = ("3. ELLPACK — ДВЕ МАТРИЦЫ\n\n" 
               "Value:\n" + show_rows(ell_values) + "\nColumn (-1 — пустая позиция):\n" + show_rows(ell_cols))
        reduction = ("4. СОКРАЩЕНИЕ РАЗМЕРНОСТИ\n\n"
                     f"Порог среднего рейтинга: {number(limit)}\n"
                     f"Удалённые товары: {', '.join(removed_products) if removed_products else 'нет'}\n"
                     f"Неактивные пользователи: {', '.join(removed_users) if removed_users else 'нет'}\n\n"
                     "Матрица после удаления:\n" + show_matrix(reduced, products, users))

        sections = {"Всё": source + "\n" + coo + "\n" + csr + "\n" + ell + "\n" + reduction,
                    "COO": source + "\n" + coo,
                    "CSR": source + "\n" + csr,
                    "ELLPACK": source + "\n" + ell,
                    "Сокращение": source + "\n" + reduction}
        for name, text in sections.items():
            area = self.outputs[name]
            area.configure(state="normal")
            area.delete("1.0", "end")
            area.insert("end", text)
            area.configure(state="disabled")
            area.yview_moveto(0)
            area.xview_moveto(0)

        self.status.configure(text=(
            f"Готово. Матрица {self.rows} × {self.cols}; ненулевых элементов: {len(values)}; "
            f"после сокращения: {len(reduced)} × {len(users)}."
        ))


if __name__ == "__main__":
    root = tk.Tk()
    app = Application(root)
    root.mainloop()
