"""Minimal Tkinter front-end for crop_maker.

Same job as the CLI, click-driven: pick an images folder (and optionally a COCO
file + output folder), choose what to build, hit Run. Tkinter ships with Python,
so this adds no dependency beyond Pillow.

    python gui.py
"""
import threading
import traceback
from pathlib import Path
from tkinter import (Tk, StringVar, filedialog, END, DISABLED, NORMAL,
                     Frame, Label, Button, Entry, Radiobutton, Text, Scrollbar)

import crop_maker


class App:
    def __init__(self, root):
        root.title("Crop Maker")
        root.geometry("640x520")

        self.images = StringVar()
        self.coco = StringVar()
        self.out = StringVar()
        self.mode = StringVar(value="both")

        self._row(root, "Images folder", self.images, self._pick_dir)
        self._row(root, "COCO json (optional)", self.coco, self._pick_file)
        self._row(root, "Output folder (optional)", self.out, self._pick_dir)

        modes = Frame(root)
        modes.pack(fill="x", padx=10, pady=(4, 8))
        Label(modes, text="Build:").pack(side="left")
        for m in ("both", "crops", "yolo"):
            Radiobutton(modes, text=m, variable=self.mode, value=m).pack(side="left")

        self.run_btn = Button(root, text="Run", command=self._run)
        self.run_btn.pack(pady=4)

        logframe = Frame(root)
        logframe.pack(fill="both", expand=True, padx=10, pady=8)
        sb = Scrollbar(logframe)
        sb.pack(side="right", fill="y")
        self.log = Text(logframe, height=14, yscrollcommand=sb.set, wrap="word")
        self.log.pack(side="left", fill="both", expand=True)
        sb.config(command=self.log.yview)

    def _row(self, root, label, var, picker):
        f = Frame(root)
        f.pack(fill="x", padx=10, pady=4)
        Label(f, text=label, width=22, anchor="w").pack(side="left")
        Entry(f, textvariable=var).pack(side="left", fill="x", expand=True)
        Button(f, text="…", command=lambda: picker(var)).pack(side="left", padx=4)

    def _pick_dir(self, var):
        d = filedialog.askdirectory()
        if d:
            var.set(d)

    def _pick_file(self, var):
        f = filedialog.askopenfilename(filetypes=[("JSON", "*.json"), ("All", "*.*")])
        if f:
            var.set(f)

    def _write(self, msg):
        self.log.insert(END, str(msg) + "\n")
        self.log.see(END)

    def _run(self):
        images = self.images.get().strip()
        if not images:
            self._write("[!] Pick an images folder first.")
            return
        out = self.out.get().strip() or str(Path(images) / "_crop_maker_out")
        coco = self.coco.get().strip() or None
        mode = self.mode.get()

        self.run_btn.config(state=DISABLED)
        self.log.delete("1.0", END)

        def worker():
            try:
                crop_maker.process(images, out, mode=mode, coco_path=coco, log=self._write)
                self._write("\nDone.")
            except SystemExit as e:          # crop_maker raises these for bad input
                self._write(f"\n[!] {e}")
            except Exception:
                self._write("\n[!] Unexpected error:\n" + traceback.format_exc())
            finally:
                self.run_btn.config(state=NORMAL)

        threading.Thread(target=worker, daemon=True).start()


if __name__ == "__main__":
    root = Tk()
    App(root)
    root.mainloop()
