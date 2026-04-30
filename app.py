from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageFont, ImageTk

from image_processor import from_pillow, to_pillow
from iris_processor import IrisAnalysis, analyze_iris_image, hamming_distance, minimum_hamming_distance


class IrisRecognitionApp:
    ANALYSIS_STAGE_CAPTIONS = [
        ("src", "Oryginal"),
        ("gray", "Skala szarosci"),
        ("enhanced", "Wzmocnienie"),
        ("pupil_binary", "Binaryzacja zrenicy"),
        ("pupil_morph", "Morfologia zrenicy"),
        ("iris_binary", "Binaryzacja teczowki"),
        ("iris_morph", "Morfologia teczowki"),
        ("iris_candidate", "Kandydat teczowki"),
    ]

    ANALYSIS_FINAL_CAPTIONS = [
        ("pupil_mask", "Finalna zrenica"),
        ("mask", "Maska teczowki"),
        ("overlay", "Granice"),
        ("norm", "Rozwinieta teczowka"),
        ("bands", "Kod paskowy teczowki"),
    ]

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Biometria P2 - Rozpoznawanie teczowki")
        self.root.geometry("1560x940")
        self.root.minsize(1280, 820)
        self.root.state("zoomed")

        self.image_a = None
        self.image_b = None
        self.path_a: Path | None = None
        self.path_b: Path | None = None
        self.analysis_a: IrisAnalysis | None = None
        self.analysis_b: IrisAnalysis | None = None
        self.pending_result: queue.Queue = queue.Queue()
        self.worker_thread: threading.Thread | None = None
        self.is_processing = False

        self.pupil_threshold_factor_var = tk.DoubleVar(value=3.23)
        self.pupil_morph_size_var = tk.IntVar(value=7)
        self.pupil_binary_method_var = tk.StringVar(value="mean")
        self.iris_threshold_factor_var = tk.DoubleVar(value=1.47)
        self.iris_morph_size_var = tk.IntVar(value=9)
        self.iris_binary_method_var = tk.StringVar(value="otsu")
        self.iris_detection_method_var = tk.StringVar(value="projekcje")
        self.iris_min_scale_var = tk.DoubleVar(value=1.65)
        self.iris_max_scale_var = tk.DoubleVar(value=4.7)
        self.radial_resolution_var = tk.IntVar(value=80)
        self.angular_resolution_var = tk.IntVar(value=384)
        self.excluded_degrees_var = tk.DoubleVar(value=26.9)
        self.gabor_frequency_var = tk.DoubleVar(value=1.0 / 48.0)
        self.max_rotation_shift_var = tk.IntVar(value=8)
        self.pupil_sauvola_window_var = tk.IntVar(value=15)
        self.pupil_sauvola_k_var = tk.DoubleVar(value=0.17)
        self.iris_sauvola_window_var = tk.IntVar(value=25)
        self.iris_sauvola_k_var = tk.DoubleVar(value=0.23)

        self.status_var = tk.StringVar(value="Wczytaj obraz oka i uruchom analize teczowki.")
        self.compare_var = tk.StringVar(value="Porownanie: brak danych")
        self.summary_a_var = tk.StringVar(value="A: brak analizy")
        self.summary_b_var = tk.StringVar(value="B: brak analizy")

        self.preview_refs: dict[str, ImageTk.PhotoImage] = {}
        self.labels: dict[str, ttk.Label] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        controls_container = ttk.Frame(self.root, padding=12)
        controls_container.grid(row=0, column=0, sticky="nsw")
        controls_container.columnconfigure(0, weight=1)
        controls_container.rowconfigure(0, weight=1)

        self.controls_canvas = tk.Canvas(controls_container, width=340, highlightthickness=0)
        self.controls_canvas.grid(row=0, column=0, sticky="nsw")
        controls_scrollbar = ttk.Scrollbar(controls_container, orient="vertical", command=self.controls_canvas.yview)
        controls_scrollbar.grid(row=0, column=1, sticky="ns")
        self.controls_canvas.configure(yscrollcommand=controls_scrollbar.set)

        controls = ttk.Frame(self.controls_canvas)
        controls.columnconfigure(0, weight=1)
        self.controls_window = self.controls_canvas.create_window((0, 0), window=controls, anchor="nw")
        controls.bind("<Configure>", self._on_controls_configure)
        self.controls_canvas.bind("<Configure>", self._on_canvas_configure)
        self.controls_canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        workspace = ttk.Frame(self.root, padding=(0, 12, 12, 12))
        workspace.grid(row=0, column=1, sticky="nsew")
        workspace.columnconfigure(0, weight=1)
        workspace.rowconfigure(0, weight=1)

        self._build_controls(controls)
        self._build_workspace(workspace)

    def _on_controls_configure(self, _event: tk.Event) -> None:
        self.controls_canvas.configure(scrollregion=self.controls_canvas.bbox("all"))

    def _on_canvas_configure(self, event: tk.Event) -> None:
        self.controls_canvas.itemconfigure(self.controls_window, width=event.width)

    def _on_mousewheel(self, event: tk.Event) -> None:
        if self.controls_canvas.winfo_exists():
            self.controls_canvas.yview_scroll(int(-event.delta / 120), "units")

    def _build_controls(self, parent: ttk.Frame) -> None:
        file_frame = ttk.LabelFrame(parent, text="Pliki", padding=10)
        file_frame.grid(row=0, column=0, sticky="ew")
        file_frame.columnconfigure(0, weight=1)
        ttk.Button(file_frame, text="Wczytaj obraz A", command=lambda: self.load_image("A")).grid(row=0, column=0, sticky="ew")
        ttk.Button(file_frame, text="Analizuj A", command=lambda: self.run_analysis("A")).grid(row=1, column=0, sticky="ew", pady=(6, 0))
        ttk.Separator(file_frame, orient="horizontal").grid(row=2, column=0, sticky="ew", pady=8)
        ttk.Button(file_frame, text="Wczytaj obraz B", command=lambda: self.load_image("B")).grid(row=3, column=0, sticky="ew")
        ttk.Button(file_frame, text="Analizuj B", command=lambda: self.run_analysis("B")).grid(row=4, column=0, sticky="ew", pady=(6, 0))
        ttk.Button(file_frame, text="Analizuj oba i porownaj", command=self.analyze_both).grid(row=5, column=0, sticky="ew", pady=(10, 0))
        ttk.Separator(file_frame, orient="horizontal").grid(row=6, column=0, sticky="ew", pady=8)
        ttk.Button(file_frame, text="Eksportuj wyniki A", command=lambda: self.export_analysis_images("A")).grid(
            row=7, column=0, sticky="ew"
        )
        ttk.Button(file_frame, text="Eksportuj wyniki B", command=lambda: self.export_analysis_images("B")).grid(
            row=8, column=0, sticky="ew", pady=(6, 0)
        )
        ttk.Button(file_frame, text="Eksportuj porownanie", command=self.export_comparison_images).grid(
            row=9, column=0, sticky="ew", pady=(6, 0)
        )

        params_frame = ttk.LabelFrame(parent, text="Parametry", padding=10)
        params_frame.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        params_frame.columnconfigure(0, weight=1)
        self._add_combo(params_frame, "Binaryzacja zrenicy", self.pupil_binary_method_var, ["mean", "otsu", "sauvola"], 0)
        self._add_entry(params_frame, "Prog zrenicy factor", self.pupil_threshold_factor_var, 1)
        self._add_entry(params_frame, "Morfologia zrenicy", self.pupil_morph_size_var, 2)
        self._add_entry(params_frame, "Pupil Sauvola okno", self.pupil_sauvola_window_var, 3)
        self._add_entry(params_frame, "Pupil Sauvola k", self.pupil_sauvola_k_var, 4)
        self._add_combo(params_frame, "Binaryzacja teczowki", self.iris_binary_method_var, ["mean", "otsu", "sauvola"], 5)
        self._add_entry(params_frame, "Prog teczowki factor", self.iris_threshold_factor_var, 6)
        self._add_entry(params_frame, "Morfologia teczowki", self.iris_morph_size_var, 7)
        self._add_entry(params_frame, "Iris Sauvola okno", self.iris_sauvola_window_var, 8)
        self._add_entry(params_frame, "Iris Sauvola k", self.iris_sauvola_k_var, 9)
        self._add_combo(params_frame, "Detekcja teczowki", self.iris_detection_method_var, ["autorska", "projekcje", "hybrid"], 10)
        self._add_entry(params_frame, "Iris min scale", self.iris_min_scale_var, 11)
        self._add_entry(params_frame, "Iris max scale", self.iris_max_scale_var, 12)
        self._add_entry(params_frame, "Rozdz. radialna", self.radial_resolution_var, 13)
        self._add_entry(params_frame, "Rozdz. katowa", self.angular_resolution_var, 14)
        self._add_entry(params_frame, "Wyciecie powiek [deg]", self.excluded_degrees_var, 15)
        self._add_entry(params_frame, "Czestotliwosc Gabora", self.gabor_frequency_var, 16)
        self._add_entry(params_frame, "Max shift porownania", self.max_rotation_shift_var, 17)

        info_frame = ttk.LabelFrame(parent, text="Wyniki", padding=10)
        info_frame.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        info_frame.columnconfigure(0, weight=1)
        ttk.Label(info_frame, textvariable=self.summary_a_var, wraplength=280, justify="left").grid(row=0, column=0, sticky="ew")
        ttk.Label(info_frame, textvariable=self.summary_b_var, wraplength=280, justify="left").grid(row=1, column=0, sticky="ew", pady=(8, 0))
        ttk.Label(info_frame, textvariable=self.compare_var, wraplength=280, justify="left").grid(row=2, column=0, sticky="ew", pady=(8, 0))

        ttk.Label(parent, textvariable=self.status_var, wraplength=280, justify="left").grid(row=3, column=0, sticky="ew", pady=(12, 0))
        self.progress = ttk.Progressbar(parent, mode="indeterminate")
        self.progress.grid(row=4, column=0, sticky="ew", pady=(8, 0))

    def _add_entry(self, parent: ttk.Frame, label: str, variable: tk.Variable, row: int) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w")
        ttk.Entry(parent, textvariable=variable, width=12).grid(row=row, column=1, sticky="e", padx=(8, 0), pady=(0, 4))

    def _add_combo(self, parent: ttk.Frame, label: str, variable: tk.Variable, values: list[str], row: int) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w")
        ttk.Combobox(parent, textvariable=variable, values=values, state="readonly", width=10).grid(
            row=row, column=1, sticky="e", padx=(8, 0), pady=(0, 4)
        )

    def _build_workspace(self, parent: ttk.Frame) -> None:
        notebook = ttk.Notebook(parent)
        notebook.grid(row=0, column=0, sticky="nsew")

        tab_a = ttk.Frame(notebook, padding=10)
        tab_b = ttk.Frame(notebook, padding=10)
        tab_compare = ttk.Frame(notebook, padding=10)
        notebook.add(tab_a, text="Obraz A")
        notebook.add(tab_b, text="Obraz B")
        notebook.add(tab_compare, text="Porownanie")

        self._build_analysis_tab(tab_a, "A")
        self._build_analysis_tab(tab_b, "B")

        tab_compare.columnconfigure(0, weight=1)
        tab_compare.columnconfigure(1, weight=1)
        tab_compare.rowconfigure(0, weight=1)
        tab_compare.rowconfigure(1, weight=1)
        self.labels["compare_norm_a"] = ttk.Label(tab_compare, text="Brak analizy A")
        self.labels["compare_norm_a"].grid(row=0, column=0, sticky="nsew", padx=(0, 6), pady=(0, 6))
        self.labels["compare_norm_b"] = ttk.Label(tab_compare, text="Brak analizy B")
        self.labels["compare_norm_b"].grid(row=0, column=1, sticky="nsew", padx=(6, 0), pady=(0, 6))
        self.labels["compare_band_a"] = ttk.Label(tab_compare, text="Brak sygnalu A")
        self.labels["compare_band_a"].grid(row=1, column=0, sticky="nsew", padx=(0, 6))
        self.labels["compare_band_b"] = ttk.Label(tab_compare, text="Brak sygnalu B")
        self.labels["compare_band_b"].grid(row=1, column=1, sticky="nsew", padx=(6, 0))

    def _build_analysis_tab(self, parent: ttk.Frame, suffix: str) -> None:
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=3)
        parent.rowconfigure(1, weight=2)

        stages_frame = ttk.LabelFrame(parent, text="Etapy przetwarzania", padding=8)
        stages_frame.grid(row=0, column=0, sticky="nsew", padx=6, pady=(6, 3))
        final_frame = ttk.LabelFrame(parent, text="Wynik koncowy i kod", padding=8)
        final_frame.grid(row=1, column=0, sticky="nsew", padx=6, pady=(3, 6))

        for column in range(3):
            stages_frame.columnconfigure(column, weight=1)
            final_frame.columnconfigure(column, weight=1)
        for row in range(3):
            stages_frame.rowconfigure(row, weight=1)
        for row in range(2):
            final_frame.rowconfigure(row, weight=1)

        for index, (key, title) in enumerate(self.ANALYSIS_STAGE_CAPTIONS):
            row = index // 3
            column = index % 3
            frame = ttk.LabelFrame(stages_frame, text=title, padding=8)
            frame.grid(row=row, column=column, sticky="nsew", padx=6, pady=6)
            frame.columnconfigure(0, weight=1)
            frame.rowconfigure(0, weight=1)
            label = ttk.Label(frame, text=f"Brak obrazu {suffix}", anchor="center")
            label.grid(row=0, column=0, sticky="nsew")
            self.labels[f"{suffix}_{key}"] = label

        for index, (key, title) in enumerate(self.ANALYSIS_FINAL_CAPTIONS):
            row = index // 3
            column = index % 3
            frame = ttk.LabelFrame(final_frame, text=title, padding=8)
            frame.grid(row=row, column=column, sticky="nsew", padx=6, pady=6)
            frame.columnconfigure(0, weight=1)
            frame.rowconfigure(0, weight=1)
            label = ttk.Label(frame, text=f"Brak obrazu {suffix}", anchor="center")
            label.grid(row=0, column=0, sticky="nsew")
            self.labels[f"{suffix}_{key}"] = label

    def load_image(self, slot: str) -> None:
        path = filedialog.askopenfilename(
            title=f"Wybierz obraz {slot}",
            filetypes=[("Obrazy", "*.png;*.jpg;*.jpeg;*.bmp"), ("Wszystkie pliki", "*.*")],
        )
        if not path:
            return

        try:
            image = Image.open(path).convert("RGB")
        except Exception as error:
            messagebox.showerror("Blad odczytu", f"Nie udalo sie otworzyc pliku.\n\n{error}")
            return

        image_data = from_pillow(image)
        if slot == "A":
            self.image_a = image_data
            self.path_a = Path(path)
            self.analysis_a = None
            self.summary_a_var.set("A: obraz wczytany, analiza jeszcze nieuruchomiona")
        else:
            self.image_b = image_data
            self.path_b = Path(path)
            self.analysis_b = None
            self.summary_b_var.set("B: obraz wczytany, analiza jeszcze nieuruchomiona")

        self._set_preview(f"{slot}_src", image_data, (430, 260))
        self.status_var.set(f"Wczytano obraz {slot}: {Path(path).name}")

    def analysis_parameters(self) -> dict[str, float | int]:
        return {
            "pupil_binary_method": self.pupil_binary_method_var.get(),
            "pupil_threshold_factor": float(self.pupil_threshold_factor_var.get()),
            "pupil_morph_size": int(self.pupil_morph_size_var.get()),
            "iris_binary_method": self.iris_binary_method_var.get(),
            "iris_threshold_factor": float(self.iris_threshold_factor_var.get()),
            "iris_morph_size": int(self.iris_morph_size_var.get()),
            "iris_detection_method": self.iris_detection_method_var.get(),
            "iris_min_scale": float(self.iris_min_scale_var.get()),
            "iris_max_scale": float(self.iris_max_scale_var.get()),
            "radial_resolution": int(self.radial_resolution_var.get()),
            "angular_resolution": int(self.angular_resolution_var.get()),
            "excluded_degrees": float(self.excluded_degrees_var.get()),
            "gabor_frequency": float(self.gabor_frequency_var.get()),
            "pupil_sauvola_window": int(self.pupil_sauvola_window_var.get()),
            "pupil_sauvola_k": float(self.pupil_sauvola_k_var.get()),
            "iris_sauvola_window": int(self.iris_sauvola_window_var.get()),
            "iris_sauvola_k": float(self.iris_sauvola_k_var.get()),
        }

    def run_analysis(self, slot: str) -> None:
        if self.is_processing:
            return
        source = self.image_a if slot == "A" else self.image_b
        if source is None:
            messagebox.showwarning("Brak obrazu", f"Najpierw wczytaj obraz {slot}.")
            return

        params = self.analysis_parameters()
        self.is_processing = True
        self.progress.start(10)
        self.status_var.set(f"Analiza obrazu {slot} w toku...")

        def worker() -> None:
            try:
                result = analyze_iris_image(source.copy(), **params)
                self.pending_result.put(("success", slot, result))
            except Exception as error:
                self.pending_result.put(("error", slot, error))

        self.worker_thread = threading.Thread(target=worker, daemon=True)
        self.worker_thread.start()
        self.root.after(50, self._poll_worker)

    def analyze_both(self) -> None:
        if self.image_a is None or self.image_b is None:
            messagebox.showwarning("Brak obrazow", "Wczytaj oba obrazy przed porownaniem.")
            return
        if self.is_processing:
            return
        self.run_analysis("A")
        self.root.after(150, self._wait_for_first_then_run_second)

    def _wait_for_first_then_run_second(self) -> None:
        if self.is_processing:
            self.root.after(150, self._wait_for_first_then_run_second)
            return
        self.run_analysis("B")

    def _poll_worker(self) -> None:
        try:
            message = self.pending_result.get_nowait()
        except queue.Empty:
            if self.is_processing:
                self.root.after(50, self._poll_worker)
            return

        self.progress.stop()
        self.is_processing = False

        status, slot, payload = message
        if status == "error":
            messagebox.showerror("Blad analizy", str(payload))
            self.status_var.set(f"Analiza obrazu {slot} nie powiodla sie.")
            return

        analysis: IrisAnalysis = payload
        if slot == "A":
            self.analysis_a = analysis
            self.summary_a_var.set(f"A: {analysis.summary}")
        else:
            self.analysis_b = analysis
            self.summary_b_var.set(f"B: {analysis.summary}")

        self._render_analysis(slot, analysis)
        self.status_var.set(f"Zakonczono analize obrazu {slot}.")

        if self.analysis_a is not None and self.analysis_b is not None:
            raw_distance = hamming_distance(self.analysis_a.iris_code, self.analysis_b.iris_code)
            best_distance, best_shift = minimum_hamming_distance(
                self.analysis_a.iris_code,
                self.analysis_b.iris_code,
                max_shift=int(self.max_rotation_shift_var.get()),
                frequency=float(self.gabor_frequency_var.get()),
            )
            decision = "prawdopodobnie ta sama osoba" if best_distance < 0.2 else "raczej rozne osoby"
            self.compare_var.set(
                f"Porownanie: Hamming={raw_distance:.4f} | Hamming rot={best_distance:.4f} | shift={best_shift} | {decision}"
            )
            self._set_preview("compare_norm_a", self.analysis_a.normalized_iris, (540, 220))
            self._set_preview("compare_norm_b", self.analysis_b.normalized_iris, (540, 220))
            self._set_preview("compare_band_a", self.analysis_a.band_preview, (540, 180))
            self._set_preview("compare_band_b", self.analysis_b.band_preview, (540, 180))

    def _render_analysis(self, slot: str, analysis: IrisAnalysis) -> None:
        self._set_preview(f"{slot}_gray", analysis.grayscale, (420, 240))
        self._set_preview(f"{slot}_enhanced", analysis.enhanced, (420, 240))
        self._set_preview(f"{slot}_pupil_binary", analysis.pupil_binary, (420, 240))
        self._set_preview(f"{slot}_pupil_morph", analysis.pupil_morphology, (420, 240))
        self._set_preview(f"{slot}_pupil_mask", analysis.pupil_mask, (420, 240))
        self._set_preview(f"{slot}_iris_binary", analysis.iris_binary, (420, 240))
        self._set_preview(f"{slot}_iris_morph", analysis.iris_morphology, (420, 240))
        self._set_preview(f"{slot}_iris_candidate", analysis.iris_mask_candidate, (420, 240))
        self._set_preview(f"{slot}_mask", analysis.iris_mask, (420, 240))
        self._set_preview(f"{slot}_overlay", analysis.overlay, (420, 240))
        self._set_preview(f"{slot}_norm", analysis.normalized_iris, (420, 170))
        self._set_preview(f"{slot}_bands", analysis.band_preview, (420, 180))

    def export_analysis_images(self, slot: str) -> None:
        analysis = self.analysis_a if slot == "A" else self.analysis_b
        source = self.image_a if slot == "A" else self.image_b
        source_path = self.path_a if slot == "A" else self.path_b

        if analysis is None or source is None:
            messagebox.showwarning("Brak analizy", f"Najpierw wykonaj analize obrazu {slot}.")
            return

        output_dir_raw = filedialog.askdirectory(title=f"Wybierz folder eksportu wynikow {slot}")
        if not output_dir_raw:
            return

        output_dir = Path(output_dir_raw)
        base_name = source_path.stem if source_path is not None else f"obraz_{slot.lower()}"
        stage_dashboard = self._build_analysis_dashboard(
            slot=slot,
            base_name=base_name,
            section_title="Etapy przetwarzania",
            summary_text=analysis.summary,
            panels=self._analysis_stage_panels(source, analysis),
            columns=3,
        )
        final_dashboard = self._build_analysis_dashboard(
            slot=slot,
            base_name=base_name,
            section_title="Wynik koncowy i kod",
            summary_text=analysis.summary,
            panels=self._analysis_final_panels(analysis),
            columns=3,
        )

        try:
            stage_dashboard.save(output_dir / f"{base_name}_dashboard_etapy.png")
            final_dashboard.save(output_dir / f"{base_name}_dashboard_wynik_koncowy.png")
        except Exception as error:
            messagebox.showerror("Blad eksportu", f"Nie udalo sie zapisac obrazow.\n\n{error}")
            return

        self.status_var.set(f"Wyeksportowano wyniki {slot} do: {output_dir}")

    def export_comparison_images(self) -> None:
        if self.analysis_a is None or self.analysis_b is None:
            messagebox.showwarning("Brak porownania", "Najpierw wykonaj analize obu obrazow.")
            return

        output_dir_raw = filedialog.askdirectory(title="Wybierz folder eksportu porownania")
        if not output_dir_raw:
            return

        output_dir = Path(output_dir_raw)
        name_a = self.path_a.stem if self.path_a is not None else "A"
        name_b = self.path_b.stem if self.path_b is not None else "B"
        prefix = f"porownanie_{name_a}_vs_{name_b}"
        comparison_dashboard = self._build_comparison_dashboard(name_a, name_b)

        try:
            comparison_dashboard.save(output_dir / f"{prefix}_dashboard.png")
        except Exception as error:
            messagebox.showerror("Blad eksportu", f"Nie udalo sie zapisac obrazow porownania.\n\n{error}")
            return

        self.status_var.set(f"Wyeksportowano porownanie do: {output_dir}")

    def _analysis_stage_panels(self, source, analysis: IrisAnalysis) -> list[tuple[str, object]]:
        images = {
            "src": source,
            "gray": analysis.grayscale,
            "enhanced": analysis.enhanced,
            "pupil_binary": analysis.pupil_binary,
            "pupil_morph": analysis.pupil_morphology,
            "iris_binary": analysis.iris_binary,
            "iris_morph": analysis.iris_morphology,
            "iris_candidate": analysis.iris_mask_candidate,
        }
        return [(title, images[key]) for key, title in self.ANALYSIS_STAGE_CAPTIONS]

    def _analysis_final_panels(self, analysis: IrisAnalysis) -> list[tuple[str, object]]:
        images = {
            "pupil_mask": analysis.pupil_mask,
            "mask": analysis.iris_mask,
            "overlay": analysis.overlay,
            "norm": analysis.normalized_iris,
            "bands": analysis.band_preview,
        }
        return [(title, images[key]) for key, title in self.ANALYSIS_FINAL_CAPTIONS]

    def _build_analysis_dashboard(
        self,
        slot: str,
        base_name: str,
        section_title: str,
        summary_text: str,
        panels: list[tuple[str, object]],
        columns: int,
    ) -> Image.Image:
        subtitle = f"Obraz {slot}: {base_name} | {summary_text}"
        return self._compose_dashboard(
            title=f"Dashboard {slot}",
            subtitle=subtitle,
            section_title=section_title,
            panels=panels,
            columns=columns,
        )

    def _build_comparison_dashboard(self, name_a: str, name_b: str) -> Image.Image:
        panels = [
            (f"Rozwinieta teczowka A: {name_a}", self.analysis_a.normalized_iris),
            (f"Rozwinieta teczowka B: {name_b}", self.analysis_b.normalized_iris),
            (f"Kod paskowy A: {name_a}", self.analysis_a.band_preview),
            (f"Kod paskowy B: {name_b}", self.analysis_b.band_preview),
        ]
        return self._compose_dashboard(
            title="Dashboard porownania",
            subtitle=self.compare_var.get(),
            section_title="Porownanie",
            panels=panels,
            columns=2,
        )

    def _compose_dashboard(
        self,
        title: str,
        subtitle: str,
        section_title: str,
        panels: list[tuple[str, object]],
        columns: int,
    ) -> Image.Image:
        font = ImageFont.load_default()
        title_font = font
        margin = 24
        panel_gap = 18
        panel_width = 420
        panel_height = 260
        section_header_height = 26
        header_height = 96
        rows = max((len(panels) + columns - 1) // columns, 1)
        canvas_width = margin * 2 + columns * panel_width + (columns - 1) * panel_gap
        grid_height = rows * panel_height + (rows - 1) * panel_gap
        canvas_height = margin * 2 + header_height + section_header_height + grid_height

        canvas = Image.new("RGB", (canvas_width, canvas_height), "#f4f7fb")
        draw = ImageDraw.Draw(canvas)

        draw.rounded_rectangle((12, 12, canvas_width - 12, canvas_height - 12), radius=18, fill="#ffffff", outline="#d7deea")
        draw.text((margin, margin), title, fill="#0f172a", font=title_font)
        subtitle_lines = self._wrap_text(subtitle, max_chars=120)
        subtitle_y = margin + 24
        for line in subtitle_lines[:2]:
            draw.text((margin, subtitle_y), line, fill="#334155", font=font)
            subtitle_y += 18

        section_y = margin + header_height
        draw.text((margin, section_y), section_title, fill="#111827", font=title_font)

        grid_top = section_y + section_header_height
        for index, (panel_title, image_data) in enumerate(panels):
            row = index // columns
            column = index % columns
            x = margin + column * (panel_width + panel_gap)
            y = grid_top + row * (panel_height + panel_gap)
            panel = self._compose_panel(panel_title, image_data, panel_width, panel_height, font)
            canvas.paste(panel, (x, y))

        return canvas

    def _compose_panel(self, title: str, image_data, width: int, height: int, font: ImageFont.ImageFont) -> Image.Image:
        panel = Image.new("RGB", (width, height), "#ffffff")
        draw = ImageDraw.Draw(panel)
        draw.rounded_rectangle((0, 0, width - 1, height - 1), radius=16, fill="#ffffff", outline="#cbd5e1")

        title_lines = self._wrap_text(title, max_chars=40)
        title_y = 14
        for line in title_lines[:2]:
            draw.text((16, title_y), line, fill="#0f172a", font=font)
            title_y += 16

        image = to_pillow(image_data).convert("RGB")
        image_top = max(title_y + 8, 48)
        image_box = (16, image_top, width - 16, height - 16)
        preview = image.copy()
        preview.thumbnail((image_box[2] - image_box[0], image_box[3] - image_box[1]))
        paste_x = image_box[0] + ((image_box[2] - image_box[0]) - preview.width) // 2
        paste_y = image_box[1] + ((image_box[3] - image_box[1]) - preview.height) // 2

        draw.rounded_rectangle(
            (image_box[0], image_box[1], image_box[2], image_box[3]),
            radius=12,
            fill="#f8fafc",
            outline="#e2e8f0",
        )
        panel.paste(preview, (paste_x, paste_y))
        return panel

    def _wrap_text(self, text: str, max_chars: int) -> list[str]:
        words = text.split()
        if not words:
            return [""]

        lines: list[str] = []
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            if len(candidate) <= max_chars:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
        return lines

    def _set_preview(self, key: str, image_data, max_size: tuple[int, int]) -> None:
        label = self.labels[key]
        image = to_pillow(image_data)
        preview = image.copy()
        available_width = label.winfo_width() - 12
        available_height = label.winfo_height() - 12
        thumb_width = min(max_size[0], available_width) if available_width > 40 else max_size[0]
        thumb_height = min(max_size[1], available_height) if available_height > 40 else max_size[1]
        preview.thumbnail((max(thumb_width, 80), max(thumb_height, 60)))
        photo = ImageTk.PhotoImage(preview)
        self.preview_refs[key] = photo
        label.configure(image=photo, text="")


def main() -> None:
    root = tk.Tk()
    style = ttk.Style(root)
    if "vista" in style.theme_names():
        style.theme_use("vista")
    IrisRecognitionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
