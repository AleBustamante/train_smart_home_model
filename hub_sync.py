"""Sincronización de checkpoints con un repo de Hugging Face usando un token de alcance limitado.

Solo requiere permiso de escritura sobre UN repo (token fine-grained). Nunca crea repos ni
toca la cuenta. Un fallo de red NO interrumpe el entrenamiento: se reintenta y, si sigue
fallando, se registra y se continúa (el siguiente guardado vuelve a intentarlo).

Estructura que se escribe en el repo:
  latest/                      adapter LoRA del último guardado (se sobrescribe)
  best/                        adapter con menor eval_loss (se sobrescribe cuando mejora)
  checkpoints/checkpoint-N/    adapter + trainer_state.json de cada guardado (histórico)
  resume/                      checkpoint completo (optimizador, scheduler, RNG) para reanudar
  final/                       adapter al terminar el entrenamiento
  code/                        copia del código y la configuración usados
"""
from __future__ import annotations

import os
import time

from huggingface_hub import HfApi
from transformers import TrainerCallback

ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors", "trainer_state.json"]


class HubSync:
    def __init__(self, repo_id: str, token: str | None = None):
        self.repo_id = repo_id
        self.api = HfApi(token=token)

    def _retry(self, fn, what: str, tries: int = 4) -> bool:
        for i in range(tries):
            try:
                fn()
                return True
            except Exception as e:  # noqa: BLE001
                wait = 15 * (3 ** i)
                print(f"[hub] fallo en '{what}' (intento {i + 1}/{tries}): {type(e).__name__}: {e}")
                if i < tries - 1:
                    print(f"[hub] reintentando en {wait}s")
                    time.sleep(wait)
        print(f"[hub] NO se pudo subir '{what}'. El entrenamiento continúa; se reintentará en el próximo guardado.")
        return False

    def check_write_access(self, files: dict[str, str]):
        """Sube el código al repo. Si falla, se aborta ANTES de empezar a entrenar."""
        try:
            for path_in_repo, local in files.items():
                self.api.upload_file(path_or_fileobj=local, path_in_repo=f"code/{path_in_repo}",
                                     repo_id=self.repo_id, repo_type="model",
                                     commit_message=f"code: {path_in_repo}")
        except Exception as e:
            raise SystemExit(
                f"\n[ERROR] No se pudo escribir en '{self.repo_id}': {type(e).__name__}: {e}\n"
                "Revisa que: (1) HF_TOKEN esté definido en este entorno, (2) el token sea fine-grained con "
                "permiso de ESCRITURA sobre ese repo, (3) el repo exista y el nombre sea exacto.\n")

    def upload_adapter(self, folder: str, path_in_repo: str, message: str, replace: bool):
        return self._retry(lambda: self.api.upload_folder(
            folder_path=folder, repo_id=self.repo_id, repo_type="model", path_in_repo=path_in_repo,
            allow_patterns=ADAPTER_FILES, delete_patterns="*" if replace else None,
            commit_message=message), f"{path_in_repo} ({message})")

    def upload_resume(self, folder: str, message: str):
        return self._retry(lambda: self.api.upload_folder(
            folder_path=folder, repo_id=self.repo_id, repo_type="model", path_in_repo="resume",
            ignore_patterns=["README.md"], delete_patterns="*", commit_message=message), "resume/")

    def download_resume(self, dest: str) -> str | None:
        """Descarga resume/ del Hub (para continuar tras un corte o un cambio de máquina)."""
        from huggingface_hub import snapshot_download
        try:
            snapshot_download(repo_id=self.repo_id, repo_type="model", allow_patterns=["resume/*"],
                              local_dir=dest, token=self.api.token)
        except Exception as e:  # noqa: BLE001
            print(f"[hub] no se pudo descargar resume/: {e}")
            return None
        path = os.path.join(dest, "resume")
        return path if os.path.isfile(os.path.join(path, "trainer_state.json")) else None


class HubSyncCallback(TrainerCallback):
    def __init__(self, sync: HubSync):
        self.sync = sync

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        step = state.global_step
        ckpt = os.path.join(args.output_dir, f"checkpoint-{step}")
        if not os.path.isdir(ckpt):
            return
        msg = f"step {step}"
        self.sync.upload_adapter(ckpt, f"checkpoints/checkpoint-{step}", msg, replace=False)
        self.sync.upload_adapter(ckpt, "latest", msg, replace=True)
        if state.best_model_checkpoint and os.path.abspath(state.best_model_checkpoint) == os.path.abspath(ckpt):
            self.sync.upload_adapter(ckpt, "best", f"{msg} (best eval_loss={state.best_metric:.4f})", replace=True)
        self.sync.upload_resume(ckpt, msg)

    def on_train_end(self, args, state, control, model=None, **kwargs):
        if not state.is_world_process_zero or model is None:
            return
        final = os.path.join(args.output_dir, "final")
        model.save_pretrained(final)
        # trainer_state.json final para que monitor.py vea el estado completo
        state.save_to_json(os.path.join(final, "trainer_state.json"))
        self.sync.upload_adapter(final, "final", "final", replace=True)
        self.sync.upload_adapter(final, "latest", "final", replace=True)
