"""Tkinter building blocks for the desktop app: the ttk style and a few widgets
ttk does not have (collapsible sections, notices, metric tiles, tables)."""

import sys
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk

from REQreate.webapp import theme


class Fonts:
    """Named fonts, created once the Tk root exists."""

    def __init__(self, root):
        installed = tkfont.families(root)
        sans = theme.pick_family(installed, theme.SANS_FAMILIES)
        mono = theme.pick_family(installed, theme.MONO_FAMILIES, fallback="TkFixedFont")
        if sans == "TkDefaultFont":
            sans = tkfont.nametofont("TkDefaultFont").actual("family")
        if mono == "TkFixedFont":
            mono = tkfont.nametofont("TkFixedFont").actual("family")
        self.sans, self.mono = sans, mono
        self.body = tkfont.Font(root, family=sans, size=theme.SIZE_BODY)
        self.small = tkfont.Font(root, family=sans, size=theme.SIZE_SMALL)
        self.strong = tkfont.Font(root, family=sans, size=theme.SIZE_BODY, weight="bold")
        self.h1 = tkfont.Font(root, family=sans, size=theme.SIZE_H1)
        self.h2 = tkfont.Font(root, family=sans, size=theme.SIZE_H2)
        self.metric = tkfont.Font(root, family=sans, size=theme.SIZE_METRIC)
        self.brand = tkfont.Font(root, family=sans, size=14, weight="bold")
        self.code = tkfont.Font(root, family=mono, size=theme.SIZE_SMALL)
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
            tkfont.nametofont(name).configure(family=sans, size=theme.SIZE_BODY)


def apply_style(root):
    """Set up the ttk style and return the app's Fonts."""
    fonts = Fonts(root)
    root.configure(background=theme.BACKGROUND)
    root.option_add("*TCombobox*Listbox.font", fonts.body)
    root.option_add("*TCombobox*Listbox.selectBackground", theme.ACCENT_SOFT)
    root.option_add("*TCombobox*Listbox.selectForeground", theme.INK)

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=theme.BACKGROUND, foreground=theme.INK, font=fonts.body,
                    bordercolor=theme.BORDER, darkcolor=theme.BORDER, lightcolor=theme.BORDER,
                    troughcolor=theme.HAIRLINE, focuscolor=theme.ACCENT,
                    selectbackground=theme.ACCENT_SOFT, selectforeground=theme.INK,
                    insertcolor=theme.INK)
    style.configure("TFrame", background=theme.BACKGROUND)
    style.configure("Sidebar.TFrame", background=theme.RAISED)
    style.configure("Card.TFrame", background=theme.SURFACE, relief="solid", borderwidth=1)
    style.configure("TLabel", background=theme.BACKGROUND, foreground=theme.INK)
    style.configure("Title.TLabel", font=fonts.h1)
    style.configure("Heading.TLabel", font=fonts.h2)
    style.configure("Strong.TLabel", font=fonts.strong)
    style.configure("Caption.TLabel", foreground=theme.INK_SECONDARY, font=fonts.small)
    style.configure("Muted.TLabel", foreground=theme.INK_MUTED, font=fonts.small)
    style.configure("Sidebar.TLabel", background=theme.RAISED)
    style.configure("SidebarCaption.TLabel", background=theme.RAISED, foreground=theme.INK_SECONDARY,
                    font=fonts.small)
    style.configure("Brand.TLabel", background=theme.RAISED, font=fonts.brand)
    style.configure("Metric.TLabel", background=theme.SURFACE, font=fonts.metric)
    style.configure("MetricCaption.TLabel", background=theme.SURFACE, foreground=theme.INK_SECONDARY,
                    font=fonts.small)

    style.configure("TButton", background=theme.SURFACE, foreground=theme.INK, padding=(12, 5),
                    bordercolor=theme.BORDER, lightcolor=theme.SURFACE, darkcolor=theme.SURFACE,
                    focuscolor=theme.SURFACE, relief="solid")
    style.map("TButton",
              background=[("disabled", theme.RAISED), ("pressed", theme.HAIRLINE), ("active", theme.RAISED)],
              lightcolor=[("active", theme.RAISED)], darkcolor=[("active", theme.RAISED)],
              foreground=[("disabled", theme.INK_MUTED)],
              bordercolor=[("focus", theme.ACCENT)])
    style.configure("Accent.TButton", background=theme.ACCENT, foreground="white",
                    bordercolor=theme.ACCENT, lightcolor=theme.ACCENT, darkcolor=theme.ACCENT,
                    focuscolor=theme.ACCENT)
    style.map("Accent.TButton",
              background=[("disabled", theme.HAIRLINE), ("pressed", theme.ACCENT_HOVER),
                          ("active", theme.ACCENT_HOVER)],
              lightcolor=[("active", theme.ACCENT_HOVER)], darkcolor=[("active", theme.ACCENT_HOVER)],
              bordercolor=[("active", theme.ACCENT_HOVER)],
              foreground=[("disabled", theme.INK_MUTED)])
    # Navigation entries: flat rows in the sidebar, the current page on white.
    style.configure("Nav.TButton", background=theme.RAISED, foreground=theme.INK_SECONDARY,
                    bordercolor=theme.RAISED, lightcolor=theme.RAISED, darkcolor=theme.RAISED,
                    focuscolor=theme.RAISED, anchor="w", padding=(12, 7), relief="flat")
    style.map("Nav.TButton", background=[("active", theme.HAIRLINE)],
              lightcolor=[("active", theme.HAIRLINE)], darkcolor=[("active", theme.HAIRLINE)],
              bordercolor=[("active", theme.HAIRLINE)], foreground=[("active", theme.INK)])
    style.configure("NavCurrent.TButton", background=theme.SURFACE, foreground=theme.INK,
                    bordercolor=theme.HAIRLINE, lightcolor=theme.SURFACE, darkcolor=theme.SURFACE,
                    focuscolor=theme.SURFACE, anchor="w", padding=(12, 7), font=fonts.strong)
    style.map("NavCurrent.TButton", background=[("active", theme.SURFACE)])
    # A text-only button for section headers.
    style.configure("Section.TButton", background=theme.BACKGROUND, foreground=theme.INK,
                    bordercolor=theme.BACKGROUND, lightcolor=theme.BACKGROUND, darkcolor=theme.BACKGROUND,
                    focuscolor=theme.BACKGROUND, anchor="w", padding=(2, 6), font=fonts.strong, relief="flat")
    style.map("Section.TButton", foreground=[("active", theme.ACCENT)],
              background=[("active", theme.BACKGROUND)])

    field = dict(fieldbackground=theme.SURFACE, background=theme.SURFACE, bordercolor=theme.BORDER,
                 lightcolor=theme.SURFACE, darkcolor=theme.SURFACE, padding=(6, 4), arrowcolor=theme.INK_SECONDARY)
    for name in ("TEntry", "TCombobox", "TSpinbox"):
        style.configure(name, **field)
        style.map(name, bordercolor=[("focus", theme.ACCENT)], lightcolor=[("focus", theme.ACCENT)],
                  fieldbackground=[("readonly", theme.SURFACE), ("disabled", theme.RAISED)],
                  foreground=[("disabled", theme.INK_MUTED)],
                  selectbackground=[("readonly", theme.SURFACE)], selectforeground=[("readonly", theme.INK)])
    for name in ("TCheckbutton", "TRadiobutton"):
        style.configure(name, background=theme.BACKGROUND, indicatorbackground=theme.SURFACE,
                        indicatorforeground="white", indicatormargin=(0, 0, 6, 0), upperbordercolor=theme.BORDER,
                        lowerbordercolor=theme.BORDER, padding=(0, 3))
        style.map(name, indicatorbackground=[("disabled", "selected", theme.INK_MUTED), ("selected", theme.ACCENT),
                                             ("disabled", theme.RAISED)],
                  background=[("active", theme.BACKGROUND)], foreground=[("disabled", theme.INK_MUTED)])
    style.configure("Horizontal.TScale", background=theme.ACCENT, troughcolor=theme.HAIRLINE,
                    bordercolor=theme.HAIRLINE, lightcolor=theme.ACCENT, darkcolor=theme.ACCENT, sliderlength=16)

    style.configure("Treeview", background=theme.SURFACE, fieldbackground=theme.SURFACE, foreground=theme.INK,
                    rowheight=max(24, fonts.body.metrics("linespace") + 8), bordercolor=theme.HAIRLINE,
                    lightcolor=theme.HAIRLINE, darkcolor=theme.HAIRLINE)
    style.map("Treeview", background=[("selected", theme.ACCENT_SOFT)], foreground=[("selected", theme.INK)])
    style.configure("Treeview.Heading", background=theme.RAISED, foreground=theme.INK_SECONDARY,
                    font=fonts.small, relief="flat", bordercolor=theme.HAIRLINE, lightcolor=theme.RAISED,
                    darkcolor=theme.RAISED, padding=(6, 4))
    style.map("Treeview.Heading", background=[("active", theme.HAIRLINE)])

    style.configure("TNotebook", background=theme.BACKGROUND, bordercolor=theme.HAIRLINE, tabmargins=(0, 4, 0, 0),
                    lightcolor=theme.BACKGROUND, darkcolor=theme.HAIRLINE)
    style.configure("TNotebook.Tab", background=theme.BACKGROUND, foreground=theme.INK_SECONDARY, padding=(14, 6),
                    bordercolor=theme.BACKGROUND, lightcolor=theme.BACKGROUND, darkcolor=theme.BACKGROUND)
    style.map("TNotebook.Tab", background=[("selected", theme.BACKGROUND)],
              foreground=[("selected", theme.ACCENT), ("active", theme.INK)],
              lightcolor=[("selected", theme.ACCENT)], bordercolor=[("selected", theme.BACKGROUND)])
    style.configure("TSeparator", background=theme.HAIRLINE)
    style.configure("Vertical.TScrollbar", background=theme.RAISED, troughcolor=theme.BACKGROUND,
                    bordercolor=theme.BACKGROUND, lightcolor=theme.RAISED, darkcolor=theme.RAISED,
                    arrowcolor=theme.INK_MUTED, gripcount=0)
    style.configure("Horizontal.TScrollbar", background=theme.RAISED, troughcolor=theme.BACKGROUND,
                    bordercolor=theme.BACKGROUND, lightcolor=theme.RAISED, darkcolor=theme.RAISED,
                    arrowcolor=theme.INK_MUTED, gripcount=0)
    return fonts


def draw_route_mark(canvas, x, y, scale=1.0):
    """The route mark: an origin (filled) joined to a destination (open), the
    same two markers that show requests on the map."""
    r = 5 * scale
    canvas.create_line(x + r, y, x + 23 * scale, y, fill=theme.INK, width=max(1, 1.5 * scale))
    canvas.create_oval(x, y - r, x + 2 * r, y + r, fill=theme.ACCENT, outline=theme.ACCENT)
    canvas.create_oval(x + 18 * scale, y - r + 0.75, x + 28 * scale - 0.75, y + r - 0.75,
                       fill=theme.SURFACE, outline=theme.INK, width=max(1, 1.5 * scale))


class ScrollableFrame(ttk.Frame):
    """A frame whose content (self.body) scrolls vertically with the mouse wheel."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self.canvas = tk.Canvas(self, background=theme.BACKGROUND, highlightthickness=0, borderwidth=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.body = ttk.Frame(self.canvas)
        self._window = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")
        self.body.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._window, width=e.width))
        self.bind_all("<MouseWheel>", self._on_wheel, add="+")
        self.bind_all("<Button-4>", self._on_wheel, add="+")
        self.bind_all("<Button-5>", self._on_wheel, add="+")

    def _on_wheel(self, event):
        if not self.winfo_ismapped():
            return
        widget = event.widget
        # Only scroll when the pointer is over this frame, and leave lists,
        # text boxes and maps that scroll themselves alone.
        try:
            if not str(widget).startswith(str(self)):
                return
            if isinstance(widget, (tk.Text, tk.Listbox, ttk.Treeview)) or widget.winfo_class() in (
                    "Text", "Listbox", "Treeview", "TCombobox", "TSpinbox"):
                return
        except (KeyError, tk.TclError):
            return
        if self.body.winfo_height() <= self.canvas.winfo_height():
            return
        if event.num == 4:
            delta = -1
        elif event.num == 5:
            delta = 1
        elif sys.platform == "darwin":
            delta = -event.delta
        else:
            delta = -int(event.delta / 120) or (-1 if event.delta > 0 else 1)
        self.canvas.yview_scroll(delta, "units")

    def scroll_to_top(self):
        self.canvas.yview_moveto(0)


class Collapsible(ttk.Frame):
    """A section with a clickable header that shows or hides self.body."""

    def __init__(self, master, title, opened=False, **kwargs):
        super().__init__(master, **kwargs)
        self._title = title
        self._opened = tk.BooleanVar(value=opened)
        self.header = ttk.Button(self, style="Section.TButton", command=self.toggle)
        self.header.pack(fill="x")
        ttk.Separator(self).pack(fill="x")
        self.body = ttk.Frame(self, padding=(2, 8, 2, 10))
        self._render()

    @property
    def opened(self):
        return self._opened.get()

    def set_title(self, title):
        self._title = title
        self._render()

    def toggle(self):
        self._opened.set(not self._opened.get())
        self._render()

    def _render(self):
        self.header.configure(text=("▾  " if self.opened else "▸  ") + self._title)
        if self.opened:
            self.body.pack(fill="x")
        else:
            self.body.pack_forget()


class Notice(ttk.Frame):
    """An inline message with a coloured bar: info, success, warning or error."""

    COLOURS = {"info": theme.INK_MUTED, "success": theme.ACCENT, "warning": theme.WARNING, "error": theme.NEGATIVE}

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self.bar = tk.Frame(self, width=3, background=theme.INK_MUTED)
        self.label = ttk.Label(self, wraplength=720, justify="left")
        self.bar.pack(side="left", fill="y", padx=(0, 10))
        self.label.pack(side="left", fill="x", expand=True, pady=4)
        self.kind = None

    def show(self, text, kind="info"):
        self.kind = kind
        self.bar.configure(background=self.COLOURS[kind])
        self.label.configure(text=text)

    @property
    def text(self):
        return str(self.label.cget("text"))


class Metric(ttk.Frame):
    """A figure with a caption, on a white tile."""

    def __init__(self, master, label, value="", **kwargs):
        super().__init__(master, style="Card.TFrame", padding=(14, 8), **kwargs)
        self.caption = ttk.Label(self, text=label, style="MetricCaption.TLabel")
        self.value = ttk.Label(self, text=str(value), style="Metric.TLabel")
        self.caption.pack(anchor="w")
        self.value.pack(anchor="w")

    def set(self, value):
        self.value.configure(text=str(value))


class DataTable(ttk.Frame):
    """A Treeview with scrollbars that shows rows of dicts or a DataFrame."""

    def __init__(self, master, height=10, **kwargs):
        super().__init__(master, **kwargs)
        self.tree = ttk.Treeview(self, show="headings", height=height, selectmode="browse")
        yscroll = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        xscroll = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self._font = tkfont.nametofont("TkDefaultFont")

    def set_rows(self, columns, rows, ids=None):
        """Show rows (sequences in column order); ids name the rows if given."""
        tree = self.tree
        selected = tree.selection()
        tree.delete(*tree.get_children())
        tree.configure(columns=list(range(len(columns))))
        for index, column in enumerate(columns):
            values = [str(column)] + [str(row[index]) for row in rows[:200]]
            width = min(320, max(self._font.measure(value) for value in values) + 24)
            tree.heading(index, text=str(column), anchor="w")
            tree.column(index, width=width, minwidth=60, anchor="w", stretch=index == len(columns) - 1)
        for position, row in enumerate(rows):
            iid = ids[position] if ids else None
            tree.insert("", "end", iid=iid, values=["" if value is None else str(value) for value in row])
        keep = [iid for iid in selected if tree.exists(iid)]
        if keep:
            tree.selection_set(keep)

    def set_dataframe(self, df):
        self.set_rows(list(df.columns), df.astype(object).where(df.notna(), "").values.tolist())

    def rows(self):
        return [self.tree.item(iid, "values") for iid in self.tree.get_children()]


def labelled(master, label, widget_factory, help_text=None):
    """A label above a widget, with optional muted help below; returns the widget."""
    frame = ttk.Frame(master)
    ttk.Label(frame, text=label).pack(anchor="w")
    widget = widget_factory(frame)
    widget.pack(fill="x", pady=(2, 0))
    if help_text:
        ttk.Label(frame, text=help_text, style="Muted.TLabel", wraplength=340, justify="left").pack(anchor="w")
    frame.widget = widget
    return frame
