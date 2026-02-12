import sys
import subprocess
import os
import trimesh
import numpy as np
import glob

from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QLabel,
    QPushButton, QFileDialog, QProgressBar
)
from PyQt6.QtCore import QThread, pyqtSignal
import pyqtgraph.opengl as gl


# ==============================
# WORKER THREAD
# ==============================
class MeshWorker(QThread):
    progress = pyqtSignal(str)
    finished = pyqtSignal(str, str)
    error = pyqtSignal(str)

    def __init__(self, run_py, images, hf_model, output_folder):
        super().__init__()
        self.run_py = run_py
        self.images = images
        self.hf_model = hf_model
        self.output_folder = output_folder

    def run(self):
        try:
            generated_meshes = []
            total = len(self.images)

            # ==============================
            # GENERAR MALLAS INDIVIDUALES
            # ==============================
            for i, img in enumerate(self.images):
                self.progress.emit(f"🖼 Procesando {i+1}/{total}")

                img_name = os.path.splitext(os.path.basename(img))[0]
                output_dir = os.path.join(self.output_folder, img_name)
                os.makedirs(output_dir, exist_ok=True)

                cmd = [
                    "python",
                    self.run_py,
                    img,
                    "--pretrained-model-name-or-path", self.hf_model,
                    "--output-dir", output_dir,
                    "--model-save-format", "obj"
                ]

                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True
                )

                for line in process.stdout:
                    line = line.strip()

                    if "Initializing model" in line:
                        self.progress.emit("🔄 Inicializando modelo...")
                    elif "Running model" in line:
                        self.progress.emit("🤖 Generando geometría...")
                    elif "Extracting mesh" in line:
                        self.progress.emit("🔧 Extrayendo malla...")
                    elif "Exporting mesh" in line:
                        self.progress.emit("💾 Exportando...")

                process.wait()

                # Buscar cualquier OBJ dentro de la carpeta
                obj_files = glob.glob(os.path.join(output_dir, "**", "*.obj"), recursive=True)

                if obj_files:
                    generated_meshes.append(obj_files[0])
                    
            if len(generated_meshes) == 0:
                raise Exception("No se generaron mallas.")

            # ==============================
            # COMBINAR MALLAS (FUERA DEL LOOP)
            # ==============================
            self.progress.emit("🔗 Combinando mallas...")

            meshes = []

            for path in generated_meshes:
                loaded = trimesh.load(path)

                if isinstance(loaded, trimesh.Scene):
                    for geom in loaded.geometry.values():
                        if isinstance(geom, trimesh.Trimesh):
                            meshes.append(geom)

                elif isinstance(loaded, trimesh.Trimesh):
                    meshes.append(loaded)

            if len(meshes) == 0:
                raise Exception("No hay geometría válida para combinar.")

            combined = trimesh.util.concatenate(meshes)

            combined_path = os.path.join(self.output_folder, "combined.obj")
            combined.export(combined_path)

            if not os.path.exists(combined_path):
                raise Exception("No se pudo generar el archivo combinado.")

            self.finished.emit("✅ Malla combinada generada", combined_path)

        except Exception as e:
            self.error.emit(f"❌ Error:\n{str(e)}")


# ==============================
# GUI PRINCIPAL
# ==============================
class MeshGUI(QWidget):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("MeshIA 3D Generator")
        self.setGeometry(100, 100, 1000, 700)

        layout = QVBoxLayout()

        self.label = QLabel("Selecciona hasta 4 imágenes")
        layout.addWidget(self.label)

        self.btn_select = QPushButton("Seleccionar imágenes")
        self.btn_select.clicked.connect(self.select_images)
        layout.addWidget(self.btn_select)

        self.btn_generate = QPushButton("Generar malla")
        self.btn_generate.clicked.connect(self.generate_mesh)
        layout.addWidget(self.btn_generate)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        layout.addWidget(self.progress_bar)

        # Viewport 3D
        self.view = gl.GLViewWidget()
        self.view.setCameraPosition(distance=10)
        layout.addWidget(self.view)

        self.setLayout(layout)

        self.images = []

        self.output_folder = r"D:\meshIA\TripoSR\Meshes"
        os.makedirs(self.output_folder, exist_ok=True)

        self.run_py = r"D:\meshIA\TripoSR\run.py"
        self.hf_model = "kp-forks/TripoSR"

        self.setup_viewport()

    # ==============================
    # VIEWPORT
    # ==============================
    def setup_viewport(self):
        self.view.clear()
        # Fondo gris suave
        self.view.setBackgroundColor((200, 200, 200, 255))
        # Opcional: quitar la grilla si no quieres ninguna guía
        # grid = gl.GLGridItem()
        # grid.scale(1, 1, 1)
        # self.view.addItem(grid)

    # ==============================
    # SELECCIÓN IMÁGENES
    # ==============================
    def select_images(self):
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Selecciona hasta 4 imágenes",
            "",
            "Images (*.png *.jpg *.jpeg)"
        )
        if files:
            self.images = files[:4]
            self.label.setText(f"{len(self.images)} imágenes seleccionadas")

    # ==============================
    # GENERAR
    # ==============================
    def generate_mesh(self):
        if not self.images:
            self.label.setText("Selecciona al menos una imagen")
            return

        self.progress_bar.setValue(0)

        self.worker = MeshWorker(
            self.run_py,
            self.images,
            self.hf_model,
            self.output_folder
        )

        self.worker.progress.connect(self.update_progress)
        self.worker.finished.connect(self.on_finished)
        self.worker.error.connect(self.on_error)

        self.worker.start()

    def update_progress(self, msg):
        self.label.setText(msg)
        value = self.progress_bar.value()
        self.progress_bar.setValue(min(value + 8, 95))

    # ==============================
    # FINISHED
    # ==============================
    def on_finished(self, msg, mesh_path):
        self.progress_bar.setValue(100)
        self.label.setText(msg)

        if mesh_path and os.path.exists(mesh_path):
            self.show_mesh(mesh_path)
        else:
            self.label.setText("❌ Error: archivo de malla no encontrado")

    def on_error(self, msg):
        self.progress_bar.setValue(0)
        self.label.setText(msg)

    # ==============================
    # PREVIEW 3D
    # ==============================
    def show_mesh(self, mesh_path):
        self.setup_viewport()

        try:
            if not os.path.exists(mesh_path):
                raise Exception("Archivo de malla no encontrado")

            mesh = trimesh.load(mesh_path, force='mesh')

            # Centrar
            mesh.vertices -= mesh.centroid

            # Escalar automáticamente
            max_extent = max(mesh.extents)
            if max_extent > 0:
                mesh.vertices *= (5.0 / max_extent)

            verts = np.array(mesh.vertices)
            faces = np.array(mesh.faces)

            meshdata = gl.MeshData(vertexes=verts, faces=faces)

            # Mesh con luz más visible
            mesh_item = gl.GLMeshItem(
                meshdata=meshdata,
                smooth=True,
                shader='shaded',
                drawEdges=False,
                color=(0.8, 0.6, 0.3, 1.0),
                glOptions='opaque'
            )

            self.view.addItem(mesh_item)
            self.view.setCameraPosition(distance=10)

        except Exception as e:
            self.label.setText(f"Preview error: {e}")


# ==============================
# MAIN
# ==============================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MeshGUI()
    window.show()
    sys.exit(app.exec())
