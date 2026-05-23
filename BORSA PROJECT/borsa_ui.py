import os
import sys
import re
import subprocess
import threading
import queue
import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

MODEL_OUTPUT_PATTERN = re.compile(r"Model Başarısı:\s*([0-9]+(?:\.[0-9]+)?)%")

BIST30_SYMBOLS = [
    "THYAO.IS",
    "AKBNK.IS",
    "ASELS.IS",
    "BIMAS.IS",
    "EREGL.IS",
    "FROTO.IS",
    "GARAN.IS",
    "ISCTR.IS",
    "KCHOL.IS",
    "KRDMD.IS",
    "PETKM.IS",
    "SISE.IS",
    "SODA.IS",
    "TAVHL.IS",
    "TCELL.IS",
    "TOASO.IS",
    "TUPRS.IS",
    "VAKBN.IS",
    "YKBNK.IS"
]

class BorsaUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Borsa Project - Training Monitor")
        self.geometry("1000x700")
        self.configure(bg='#f0f0f0')

        # Dark Blue Theme styling
        self.style = ttk.Style(self)
        self.style.theme_use('clam')
        
        # Dark blue theme colors (slightly darker)
        self.bg_color = '#0f1419'  # Darker blue background
        self.fg_color = '#ffffff'
        self.accent_color = '#3498db'
        self.success_color = '#27ae60'
        self.warning_color = '#f39c12'
        self.error_color = '#e74c3c'
        self.secondary_bg = '#1e2a3d'  # Darker secondary blue for contrast
        
        # Configure main window
        self.configure(bg=self.bg_color)
        
        # Configure styles for dark theme
        self.style.configure('TFrame', background=self.bg_color)
        self.style.configure('TLabel', background=self.bg_color, foreground=self.fg_color, font=('Segoe UI', 10))
        self.style.configure('TButton', 
                           background=self.accent_color, 
                           foreground=self.fg_color, 
                           font=('Segoe UI', 10, 'bold'), 
                           padding=6,
                           relief='flat')
        self.style.map('TButton',
                      background=[('active', '#2980b9')])
        self.style.configure('TCombobox', 
                           fieldbackground=self.secondary_bg, 
                           background=self.secondary_bg,
                           foreground=self.fg_color,
                           borderwidth=2,
                           relief='solid',
                           arrowcolor=self.accent_color,
                           font=('Segoe UI', 10),
                           padding=4)
        self.style.map('TCombobox',
                      fieldbackground=[('readonly', self.secondary_bg), ('active', self.secondary_bg)],
                      background=[('active', self.secondary_bg)],
                      foreground=[('readonly', self.fg_color)])
        self.style.configure('TLabelFrame', 
                           background=self.bg_color, 
                           foreground=self.fg_color,
                           font=('Segoe UI', 11, 'bold'),
                           borderwidth=1,
                           relief='solid')
        self.style.configure('TLabelFrame.Label', 
                           background=self.bg_color, 
                           foreground=self.fg_color,
                           font=('Segoe UI', 11, 'bold'))
        self.style.configure('Header.TLabel', 
                           font=('Segoe UI', 20, 'bold'), 
                           foreground=self.accent_color,
                           background=self.bg_color)
        self.style.configure('Status.TLabel', 
                           font=('Segoe UI', 10, 'bold'), 
                           foreground=self.success_color,
                           background=self.bg_color)
        self.style.configure('Accuracy.TLabel', 
                           font=('Segoe UI', 12, 'bold'), 
                           foreground=self.error_color,
                           background=self.bg_color)
        self.style.configure('Output.TFrame',
                           background=self.secondary_bg,
                           borderwidth=1,
                           relief='solid')
        self.style.configure('Combo.TFrame',
                           background=self.secondary_bg,
                           borderwidth=1,
                           relief='solid')

        self.status_var = tk.StringVar(value="Ready")
        self.accuracy_var = tk.StringVar(value="Accuracy: N/A")
        self.symbol_var = tk.StringVar(value="THYAO.IS")
        self.epoch_var = tk.StringVar(value="Epoch: N/A")

        self._build_ui()

        self.process_thread = None
        self.output_queue = queue.Queue()
        self.stop_requested = False

        self._update_status_style()

    def _build_ui(self):
        # Main container
        main_frame = ttk.Frame(self)
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)

        # Header section
        header_frame = ttk.Frame(main_frame)
        header_frame.pack(fill="x", pady=(0, 20))

        title_label = ttk.Label(header_frame, text="Borsa Model Training UI", style='Header.TLabel')
        title_label.pack(side="left")

        status_frame = ttk.Frame(header_frame)
        status_frame.pack(side="right")
        ttk.Label(status_frame, text="Status:", font=('Segoe UI', 10, 'bold')).pack(side="left", padx=(0, 5))
        ttk.Label(status_frame, textvariable=self.status_var, style='Status.TLabel').pack(side="left")
        ttk.Label(status_frame, textvariable=self.epoch_var, font=('Segoe UI', 10, 'bold')).pack(side="left", padx=(15, 0))

        # Control section
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill="x", pady=(0, 20))

        # Stock selection
        stock_frame = ttk.Frame(control_frame)
        stock_frame.pack(side="left", padx=(0, 20))

        ttk.Label(stock_frame, text="Select BIST30 Stock:", font=('Segoe UI', 11, 'bold')).pack(side="left", padx=(0, 10))
        
        # Combobox with styled frame
        combo_frame = ttk.Frame(stock_frame, relief='solid', borderwidth=1, style='Combo.TFrame')
        combo_frame.pack(side="left")
        
        self.symbol_box = ttk.Combobox(
            combo_frame,
            textvariable=self.symbol_var,
            values=BIST30_SYMBOLS,
            state="readonly",
            width=16,
            font=('Segoe UI', 10)
        )
        self.symbol_box.pack(padx=1, pady=1)

        # Run button
        button_frame = ttk.Frame(control_frame)
        button_frame.pack(side="left", padx=(20, 0))
        self.run_button = ttk.Button(button_frame, text="Run Training", command=self.start_training)
        self.run_button.pack()

        # Accuracy display
        accuracy_frame = ttk.Frame(control_frame)
        accuracy_frame.pack(side="right")
        self.accuracy_label = ttk.Label(accuracy_frame, textvariable=self.accuracy_var, style='Accuracy.TLabel')
        self.accuracy_label.pack()

        # Output section
        output_container = ttk.Frame(main_frame)
        output_container.pack(fill="both", expand=True, pady=(10, 0))
        
        # Output label
        ttk.Label(output_container, text="Terminal Output", font=('Segoe UI', 11, 'bold')).pack(anchor="w", pady=(0, 5))
        
        # Output frame with border
        output_frame = ttk.Frame(output_container, relief='solid', borderwidth=1, style='Output.TFrame')
        output_frame.pack(fill="both", expand=True)

        self.text_area = ScrolledText(
            output_frame, 
            wrap="word", 
            state="disabled", 
            font=("Consolas", 10),
            bg=self.secondary_bg,
            fg=self.fg_color,
            insertbackground=self.fg_color,
            selectbackground=self.accent_color,
            selectforeground=self.fg_color,
            highlightbackground=self.secondary_bg,
            highlightcolor=self.accent_color,
            highlightthickness=0,
            relief='flat',
            padx=8,
            pady=8
        )
        self.text_area.pack(fill="both", expand=True)

    def _update_status_style(self):
        status = self.status_var.get()
        if status == "Ready":
            self.style.configure('Status.TLabel', foreground=self.success_color, background=self.bg_color)
        elif status == "Running":
            self.style.configure('Status.TLabel', foreground=self.warning_color, background=self.bg_color)
        elif status == "Completed":
            self.style.configure('Status.TLabel', foreground=self.accent_color, background=self.bg_color)

    def start_training(self):
        if self.process_thread and self.process_thread.is_alive():
            return

        self.run_button.configure(state="disabled")
        self.status_var.set("Running")
        self._update_status_style()
        self.accuracy_var.set("Accuracy: N/A")
        self.epoch_var.set("Epoch: N/A")
        self.text_area.configure(state="normal")
        self.text_area.delete("1.0", "end")
        self.text_area.configure(state="disabled")
        self.stop_requested = False

        self.process_thread = threading.Thread(target=self._run_training_process, daemon=True)
        self.process_thread.start()
        self.after(100, self._poll_output_queue)

    def _run_training_process(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        python_executable = sys.executable
        command = [
            python_executable,
            "-u",
            os.path.join(script_dir, "borsa.py"),
            "--no-show",
            "--symbol",
            self.symbol_var.get(),
        ]

        try:
            proc = subprocess.Popen(
                command,
                cwd=script_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
        except Exception as exc:
            self.output_queue.put(f"Failed to start training: {exc}\n")
            self.output_queue.put("__PROCESS_COMPLETE__")
            return

        accuracy = None

        for line in proc.stdout:
            if line is None:
                break

            self.output_queue.put(line)

            if "Epoch" in line:
                match = re.search(r"Epoch (\d+)/(\d+)", line)
                if match:
                    current_epoch = int(match.group(1))
                    total_epochs = int(match.group(2))
                    self.output_queue.put(f"__EPOCH__:{current_epoch}:{total_epochs}\n")
            elif "/" in line and "[" in line and "]" in line:
                match = re.search(r"(\d+)/(\d+) \[.*?\]", line)
                if match:
                    current_batch = int(match.group(1))
                    total_batches = int(match.group(2))
                    progress = (current_batch / total_batches) * 100
                    self.output_queue.put(f"__PROGRESS__:{progress:.1f}\n")

            match = MODEL_OUTPUT_PATTERN.search(line)
            if match:
                accuracy = match.group(1) + "%"

            if self.stop_requested:
                proc.kill()
                break

        proc.wait()
        if accuracy:
            self.output_queue.put(f"\nFinal accuracy detected: {accuracy}\n")
            self.output_queue.put(f"__ACCURACY__:{accuracy}\n")
        self.output_queue.put("__PROCESS_COMPLETE__")

    def _poll_output_queue(self):
        try:
            while True:
                line = self.output_queue.get_nowait()
                if line.startswith("__ACCURACY__:"):
                    accuracy = line.split(":", 1)[1].strip()
                    self.accuracy_var.set(f"Accuracy: {accuracy}")
                    continue
                elif line.startswith("__EPOCH__:"):
                    payload = line[len("__EPOCH__:"):].strip()
                    epoch_str, total_str = payload.split(":")
                    self.epoch_var.set(f"Epoch: {epoch_str}/{total_str}")
                    continue
                elif line.startswith("__PROGRESS__:"):
                    # Skip progress messages
                    continue
                elif line == "__PROCESS_COMPLETE__":
                    self.status_var.set("Completed")
                    self._update_status_style()
                    self.run_button.configure(state="normal")
                    return

                self.text_area.configure(state="normal")
                self.text_area.insert("end", line)
                self.text_area.see("end")
                self.text_area.configure(state="disabled")
        except queue.Empty:
            pass

        if self.process_thread and self.process_thread.is_alive():
            self.after(100, self._poll_output_queue)
        else:
            self.status_var.set("Completed")
            self._update_status_style()
            self.run_button.configure(state="normal")

if __name__ == "__main__":
    app = BorsaUI()
    app.mainloop()
