"""Tkinter front-end for crop_maker.

Same job as the CLI, click-driven: pick an images folder (and optionally a COCO
file + output folder), choose what to build, hit Run. Styled with ttk's `clam`
theme so it stays pure-stdlib — no dependency beyond Pillow.

    python gui.py
"""
import threading
import traceback
from pathlib import Path
from tkinter import Tk, StringVar, filedialog, font, END, Canvas, Text
from tkinter import ttk

import crop_maker

# ── Palette ───────────────────────────────────────────────
BG      = "#191926"   # window
CARD    = "#22222f"   # raised panel
FIELD   = "#2d2d3d"   # input backgrounds
BORDER  = "#383848"
TEXT    = "#e6e6f0"
MUTED   = "#8f8fa6"
ACCENT  = "#6c5ce7"   # violet
ACC_HI  = "#8577f0"   # accent hover
ACC_DIM = "#4a4470"   # accent disabled
LOG_BG  = "#12121b"
OK      = "#4ec08a"
ERR     = "#ff6b6b"


def _round_rect(cv, x1, y1, x2, y2, r, **kw):
    """Draw a rounded rectangle on a canvas (Tkinter has no native one)."""
    pts = [x1+r, y1, x2-r, y1, x2, y1, x2, y1+r, x2, y2-r, x2, y2,
           x2-r, y2, x1+r, y2, x1, y2, x1, y2-r, x1, y1+r, x1, y1]
    return cv.create_polygon(pts, smooth=True, **kw)


class App:
    def __init__(self, root):
        self.root = root
        root.title("Crop Maker")
        root.configure(bg=BG)
        root.geometry("680x640")
        root.minsize(560, 520)

        self.ui   = font.Font(family="Segoe UI", size=10)
        self.head = font.Font(family="Segoe UI Semibold", size=19)
        self.sub  = font.Font(family="Segoe UI", size=10)
        self.mono = font.Font(family="Consolas", size=10)
        self.bold = font.Font(family="Segoe UI Semibold", size=10)

        self._init_style()

        self.images = StringVar()
        self.coco   = StringVar()
        self.out    = StringVar()
        self.mode   = StringVar(value="both")
        self.status = StringVar(value="●  Ready")

        outer = ttk.Frame(root, style="Bg.TFrame", padding=(22, 20))
        outer.pack(fill="both", expand=True)

        self._build_header(outer)
        self._row(outer, "Images folder", self.images, self._pick_dir)
        self._row(outer, "COCO json", self.coco, self._pick_file, hint="optional")
        self._row(outer, "Output folder", self.out, self._pick_dir, hint="optional")
        self._build_controls(outer)
        self._build_log(outer)
        self._build_statusbar(outer)

    # ── styling ───────────────────────────────────────────
    def _init_style(self):
        st = ttk.Style()
        st.theme_use("clam")

        st.configure("Bg.TFrame", background=BG)
        st.configure("Bg.TLabel", background=BG, foreground=TEXT, font=self.ui)
        st.configure("Head.TLabel", background=BG, foreground=TEXT, font=self.head)
        st.configure("Sub.TLabel", background=BG, foreground=MUTED, font=self.sub)
        st.configure("Hint.TLabel", background=BG, foreground=MUTED,
                     font=font.Font(family="Segoe UI", size=8))
        st.configure("Status.TLabel", background=BG, foreground=MUTED, font=self.ui)

        st.configure("Dark.TEntry", fieldbackground=FIELD, foreground=TEXT,
                     bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER,
                     insertcolor=TEXT, padding=7, relief="flat")
        st.map("Dark.TEntry",
               bordercolor=[("focus", ACCENT)], lightcolor=[("focus", ACCENT)],
               darkcolor=[("focus", ACCENT)])

        st.configure("Accent.TButton", background=ACCENT, foreground="white",
                     bordercolor=ACCENT, focuscolor=ACCENT, font=self.bold,
                     padding=(22, 11), relief="flat")
        st.map("Accent.TButton",
               background=[("active", ACC_HI), ("disabled", ACC_DIM)],
               foreground=[("disabled", "#c9c9dc")])

        st.configure("Ghost.TButton", background=FIELD, foreground=TEXT,
                     bordercolor=BORDER, focuscolor=FIELD, font=self.ui,
                     padding=(12, 7), relief="flat")
        st.map("Ghost.TButton", background=[("active", BORDER)])

        st.configure("Seg.Toolbutton", background=FIELD, foreground=MUTED,
                     bordercolor=BORDER, focuscolor=FIELD, font=self.ui,
                     padding=(20, 9), relief="flat", anchor="center")
        st.map("Seg.Toolbutton",
               background=[("selected", ACCENT), ("active", BORDER)],
               foreground=[("selected", "white")])

        st.configure("Accent.Horizontal.TProgressbar", background=ACCENT,
                     troughcolor=FIELD, bordercolor=BG,
                     lightcolor=ACCENT, darkcolor=ACCENT)

        st.configure("Dark.Vertical.TScrollbar", background=FIELD,
                     troughcolor=LOG_BG, bordercolor=LOG_BG, arrowcolor=MUTED,
                     relief="flat")
        st.map("Dark.Vertical.TScrollbar", background=[("active", BORDER)])

    # ── layout pieces ─────────────────────────────────────
    def _build_header(self, parent):
        head = ttk.Frame(parent, style="Bg.TFrame")
        head.pack(fill="x", pady=(0, 18))

        logo = Canvas(head, width=46, height=46, bg=BG, highlightthickness=0)
        logo.pack(side="left", padx=(0, 14))
        _round_rect(logo, 3, 3, 43, 43, 12, fill=ACCENT, outline="")
        m = 15  # crop-corner marks
        for (x, y, dx, dy) in [(m, m, 1, 1), (46-m, m, -1, 1),
                               (m, 46-m, 1, -1), (46-m, 46-m, -1, -1)]:
            logo.create_line(x, y, x+8*dx, y, fill="white", width=2)
            logo.create_line(x, y, x, y+8*dy, fill="white", width=2)

        txt = ttk.Frame(head, style="Bg.TFrame")
        txt.pack(side="left", fill="y")
        ttk.Label(txt, text="Crop Maker", style="Head.TLabel").pack(anchor="w")
        ttk.Label(txt, text="COCO export → classifier crops & YOLO dataset",
                  style="Sub.TLabel").pack(anchor="w")

    def _row(self, parent, label, var, picker, hint=None):
        row = ttk.Frame(parent, style="Bg.TFrame")
        row.pack(fill="x", pady=6)
        cap = ttk.Frame(row, style="Bg.TFrame")
        cap.pack(fill="x")
        ttk.Label(cap, text=label, style="Bg.TLabel").pack(side="left")
        if hint:
            ttk.Label(cap, text=f"  {hint}", style="Hint.TLabel").pack(side="left")
        line = ttk.Frame(row, style="Bg.TFrame")
        line.pack(fill="x", pady=(3, 0))
        ttk.Entry(line, textvariable=var, style="Dark.TEntry",
                  font=self.ui).pack(side="left", fill="x", expand=True)
        ttk.Button(line, text="Browse", style="Ghost.TButton",
                   command=lambda: picker(var)).pack(side="left", padx=(8, 0))

    def _build_controls(self, parent):
        ctl = ttk.Frame(parent, style="Bg.TFrame")
        ctl.pack(fill="x", pady=(16, 4))

        ttk.Label(ctl, text="Build", style="Bg.TLabel").pack(side="left",
                                                              padx=(0, 12))
        seg = ttk.Frame(ctl, style="Bg.TFrame")
        seg.pack(side="left")
        for m in ("both", "crops", "yolo"):
            ttk.Radiobutton(seg, text=m, value=m, variable=self.mode,
                            style="Seg.Toolbutton").pack(side="left", padx=(0, 1))

        self.run_btn = ttk.Button(ctl, text="Run", style="Accent.TButton",
                                  command=self._run)
        self.run_btn.pack(side="right")

        self.progress = ttk.Progressbar(parent, mode="indeterminate",
                                        style="Accent.Horizontal.TProgressbar")
        self.progress.pack(fill="x", pady=(12, 0))

    def _build_log(self, parent):
        wrap = ttk.Frame(parent, style="Bg.TFrame")
        wrap.pack(fill="both", expand=True, pady=(14, 8))
        sb = ttk.Scrollbar(wrap, style="Dark.Vertical.TScrollbar")
        sb.pack(side="right", fill="y")
        self.log = Text(wrap, height=12, yscrollcommand=sb.set, wrap="word",
                        bg=LOG_BG, fg=TEXT, insertbackground=TEXT, relief="flat",
                        font=self.mono, padx=14, pady=12, borderwidth=0,
                        highlightthickness=1, highlightbackground=BORDER,
                        highlightcolor=BORDER)
        self.log.pack(side="left", fill="both", expand=True)
        sb.config(command=self.log.yview)
        self.log.tag_configure("err", foreground=ERR)
        self.log.tag_configure("ok", foreground=OK, font=self.bold)
        self.log.configure(state="disabled")

    def _build_statusbar(self, parent):
        bar = ttk.Frame(parent, style="Bg.TFrame")
        bar.pack(fill="x")
        self.status_lbl = ttk.Label(bar, textvariable=self.status,
                                    style="Status.TLabel")
        self.status_lbl.pack(side="left")

    # ── pickers ───────────────────────────────────────────
    def _pick_dir(self, var):
        d = filedialog.askdirectory()
        if d:
            var.set(d)

    def _pick_file(self, var):
        f = filedialog.askopenfilename(
            filetypes=[("JSON", "*.json"), ("All", "*.*")])
        if f:
            var.set(f)

    # ── log / status (thread-safe via after) ──────────────
    def _write(self, msg):
        self.root.after(0, self._append, str(msg))

    def _append(self, msg):
        self.log.configure(state="normal")
        start = self.log.index(END + "-1c")
        self.log.insert(END, msg + "\n")
        stripped = msg.strip()
        if stripped.startswith("[!]"):
            self.log.tag_add("err", start, END + "-1c")
        elif stripped == "Done.":
            self.log.tag_add("ok", start, END + "-1c")
        self.log.see(END)
        self.log.configure(state="disabled")

    def _set_status(self, text, color):
        self.status.set(f"●  {text}")
        self.status_lbl.configure(foreground=color)

    # ── run ───────────────────────────────────────────────
    def _run(self):
        images = self.images.get().strip()
        if not images:
            self.log.configure(state="normal")
            self.log.delete("1.0", END)
            self.log.configure(state="disabled")
            self._append("[!] Pick an images folder first.")
            self._set_status("Missing images folder", ERR)
            return
        out = self.out.get().strip() or str(Path(images) / "_crop_maker_out")
        coco = self.coco.get().strip() or None
        mode = self.mode.get()

        self.run_btn.state(["disabled"])
        self.run_btn.configure(text="Running…")
        self._set_status("Working…", ACCENT)
        self.progress.start(12)
        self.log.configure(state="normal")
        self.log.delete("1.0", END)
        self.log.configure(state="disabled")

        def worker():
            err = None
            try:
                crop_maker.process(images, out, mode=mode, coco_path=coco,
                                   log=self._write)
                self._write("Done.")
            except SystemExit as e:          # crop_maker raises these for bad input
                self._write(f"[!] {e}")
                err = str(e)
            except Exception:
                self._write("[!] Unexpected error:\n" + traceback.format_exc())
                err = "error"
            finally:
                self.root.after(0, self._finish, err)

        threading.Thread(target=worker, daemon=True).start()

    def _finish(self, err):
        self.progress.stop()
        self.run_btn.state(["!disabled"])
        self.run_btn.configure(text="Run")
        if err:
            self._set_status("Error — see log", ERR)
        else:
            self._set_status("Done", OK)


if __name__ == "__main__":
    root = Tk()
    App(root)
    root.mainloop()
