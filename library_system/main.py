import json
import os
import tkinter as tk
from tkinter import messagebox, simpledialog

# =========================
# 檔案設定
# =========================
DATA_DIR = "data"
FILE_PATH = os.path.join(DATA_DIR, "books.json")

# =========================
# 初始化
# =========================
def init_system():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

    # 第一次執行：建立初始資料
    if not os.path.exists(FILE_PATH):

        messagebox.showinfo(
            "初始化",
            "第一次使用系統，請輸入初始書籍資料"
        )

        books = []

        for i in range(3):

            title = simpledialog.askstring(
                "初始化",
                f"請輸入第 {i+1} 本書的書名："
            )

            if not title:
                title = f"未命名書籍{i+1}"

            author = simpledialog.askstring(
                "初始化",
                f"請輸入第 {i+1} 本書的作者："
            )

            if not author:
                author = "未知作者"

            new_book = {
                "title": title.strip(),
                "author": author.strip(),
                "status": "在架上",
                "borrow_count": 0,
                "search_count": 0
            }

            books.append(new_book)

        save_books(books)

        messagebox.showinfo(
            "完成",
            "初始圖書庫建立成功！"
        )

current_display_books = None

# =========================
# IO
# =========================
def load_books():
    with open(FILE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def save_books(books):
    with open(FILE_PATH, "w", encoding="utf-8") as f:
        json.dump(books, f, ensure_ascii=False, indent=4)

# =========================
# score & tag
# =========================
def get_score(book):
    return book["borrow_count"] * 2 + book["search_count"]

# =========================
# 更新畫面（排序 + 標籤）
# =========================
def refresh_list(display_books=None):

    listbox.delete(0, tk.END)

    # =========================
    # 1. 永遠以完整資料庫計算 ranking
    # =========================
    all_books = load_books()

    for b in all_books:
        b.setdefault("borrow_count", 0)
        b.setdefault("search_count", 0)

    ranked_books = sorted(
        all_books,
        key=get_score,
        reverse=True
    )

    # ⭐ 這一步是關鍵：Top 3 一定來自 all_books ranking
    top3_titles = {b["title"] for b in ranked_books[:3]}

    # =========================
    # 2. 決定畫面顯示內容（搜尋/全書）
    # =========================
    if display_books is None:
        display_books = ranked_books

    # =========================
    # 3. GUI render
    # =========================
    for book in display_books:

        tags = []

        # ⭐ 熱門 ONLY based on global ranking
        if book["title"] in top3_titles:
            tags.append("🔥熱門")

        # ⭐ 推薦（獨立條件）
        if book["borrow_count"] >= 8:
            tags.append("⭐推薦")

        listbox.insert(
            tk.END,
            f"{book['title']} | {book['author']} | {book['status']} | {' '.join(tags)}"
        )

# =========================
# 借書
# =========================
def borrow_book():
    title = simpledialog.askstring("借書", "請輸入書名：")
    if not title:
        return

    title = title.strip()
    books = load_books()

    for book in books:
        if book["title"] == title:
            book["search_count"] += 1

            if book["status"] == "在架上":
                book["status"] = "借出中"
                book["borrow_count"] += 1
                save_books(books)
                messagebox.showinfo("成功", "借書成功")
                refresh_list(books)
                return
            else:
                save_books(books)
                messagebox.showwarning("失敗", "已被借出")
                refresh_list(books)
                return

    messagebox.showerror("錯誤", "查無此書")
    current_display_books = None
    refresh_list()

# =========================
# 還書
# =========================
def return_book():
    title = simpledialog.askstring("還書", "請輸入書名：")
    if not title:
        return

    title = title.strip()
    books = load_books()

    for book in books:
        if book["title"] == title:
            book["search_count"] += 1

            if book["status"] == "借出中":
                book["status"] = "在架上"
                save_books(books)
                messagebox.showinfo("成功", "還書成功")
                refresh_list(books)
                return
            else:
                save_books(books)
                messagebox.showwarning("失敗", "此書未借出")
                refresh_list(books)
                return

    messagebox.showerror("錯誤", "查無此書")
    current_display_books = None
    refresh_list()

# =========================
# 搜尋（作者 + 書名模糊）
# =========================
def search_book():

    global current_display_books

    keyword = simpledialog.askstring("搜尋", "輸入書名或作者關鍵字：")
    if not keyword:
        return

    keyword = keyword.strip().lower()

    books = load_books()

    results = []

    for book in books:

        book["search_count"] += 1

        if keyword in book["title"].lower() or keyword in book["author"].lower():
            results.append(book)

    save_books(books)

    # ⭐ 更新 UI state
    current_display_books = results if results else books

    refresh_list()

# =========================
# 搜尋視窗
# =========================
def open_search_window():

    win = tk.Toplevel(root)
    win.title("搜尋書籍")
    win.geometry("400x300")

    tk.Label(win, text="輸入書名或作者").pack()

    entry = tk.Entry(win)
    entry.pack()

    result_box = tk.Listbox(win, width=50)
    result_box.pack()

    def do_search():

        keyword = entry.get().strip().lower()
        books = load_books()

        results = []

        for b in books:

            b["search_count"] += 1

            if keyword in b["title"].lower() or keyword in b["author"].lower():
                results.append(b)

        save_books(books)

        result_box.delete(0, tk.END)

        for b in results:
            result_box.insert(
                tk.END,
                f"{b['title']} | {b['author']} | {b['status']}"
            )

    tk.Button(win, text="搜尋", command=do_search).pack()
# =========================
# 新增書籍
# =========================

def add_book():
    title = simpledialog.askstring("新增書籍", "請輸入書名：")
    if not title:
        return

    author = simpledialog.askstring("新增書籍", "請輸入作者：")
    if not author:
        return

    title = title.strip()
    author = author.strip()

    books = load_books()

    # 防呆：不可重複書名
    for book in books:
        if book["title"] == title:
            messagebox.showwarning("失敗", "書籍已存在")
            return

    # 建立新書（完整 schema）
    new_book = {
        "title": title,
        "author": author,
        "status": "在架上",
        "borrow_count": 0,
        "search_count": 0
    }

    books.append(new_book)
    save_books(books)

    messagebox.showinfo("成功", "新增書籍成功")
    refresh_list(books)

# =========================
# 刪除書籍
# =========================
def delete_book():

    title = simpledialog.askstring(
        "刪除書籍",
        "請輸入要刪除的書名："
    )

    if not title:
        return

    title = title.strip()

    books = load_books()

    for book in books:

        if book["title"] == title:

            # 防呆：借出中不可刪除
            if book["status"] == "借出中":
                messagebox.showwarning(
                    "失敗",
                    "此書目前借出中，無法刪除"
                )
                return

            confirm = messagebox.askyesno(
                "確認刪除",
                f"確定要刪除《{title}》嗎？"
            )

            if confirm:
                books.remove(book)

                save_books(books)

                messagebox.showinfo(
                    "成功",
                    "書籍已刪除"
                )

                refresh_list(books)

            return

    messagebox.showerror(
        "錯誤",
        "查無此書"
    )

# =========================
# Refresh
# =========================
def show_all_books():
    global current_display_books
    current_display_books = None
    refresh_list()

# =========================
# GUI
# =========================
init_system()

root = tk.Tk()
root.title("進階圖書館系統")
root.geometry("650x450")

listbox = tk.Listbox(root, width=90)
listbox.pack(pady=10)

btn_frame = tk.Frame(root)
btn_frame.pack()

# =========================
# 書籍管理區
# =========================
manage_frame = tk.Frame(root)
manage_frame.pack(pady=5)

tk.Button(
    manage_frame,
    text="新增書籍",
    width=12,
    command=add_book
).grid(row=0, column=0, padx=5)

tk.Button(
    manage_frame,
    text="刪除書籍",
    width=12,
    command=delete_book
).grid(row=0, column=1, padx=5)

# =========================
# 借閱操作區
# =========================
borrow_frame = tk.Frame(root)
borrow_frame.pack(pady=5)

tk.Button(
    borrow_frame,
    text="借書",
    width=12,
    command=borrow_book
).grid(row=0, column=0, padx=5)

tk.Button(
    borrow_frame,
    text="還書",
    width=12,
    command=return_book
).grid(row=0, column=1, padx=5)

# =========================
# 查詢區
# =========================
search_frame = tk.Frame(root)
search_frame.pack(pady=5)

tk.Button(
    search_frame,
    text="搜尋",
    width=12,
    command=open_search_window
).grid(row=0, column=0, padx=5)

tk.Button(
    search_frame,
    text="刷新排行",
    width=12,
    command=refresh_list
).grid(row=0, column=1, padx=5)

tk.Button(
    search_frame,
    text="顯示全部",
    width=12,
    command=show_all_books
).grid(row=0, column=2, padx=5)

refresh_list()

root.mainloop()