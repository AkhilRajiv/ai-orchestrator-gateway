import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _parse_req_names(path: Path) -> set[str]:
    names: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        pkg = re.split(r"[=<>!;\[]", line, maxsplit=1)[0].strip().lower()
        if pkg:
            names.add(pkg)
    return names


class TestPhase13DependenciesAndDocker(unittest.TestCase):
    def test_requirements_split_isolates_gpu_and_ml_packages(self):
        core_path = ROOT / "requirements-core.txt"
        ml_path = ROOT / "requirements-local-ml.txt"
        legacy_path = ROOT / "requirements.txt"

        self.assertTrue(core_path.exists())
        self.assertTrue(ml_path.exists())
        self.assertTrue(legacy_path.exists(), "Legacy requirements.txt must remain preserved")

        core = _parse_req_names(core_path)
        ml = _parse_req_names(ml_path)

        forbidden_in_core = {
            "torch",
            "torchvision",
            "torchaudio",
            "transformers",
            "sentence-transformers",
            "accelerate",
            "triton",
            "cuda-python",
        }
        self.assertTrue(
            forbidden_in_core.isdisjoint(core),
            f"ML/GPU packages leaked into requirements-core.txt: {forbidden_in_core & core}",
        )
        for required_db in ("sqlalchemy", "alembic", "psycopg", "greenlet"):
            self.assertIn(required_db, core)
        for required_ml in ("torch", "transformers", "accelerate", "sentence-transformers"):
            self.assertIn(required_ml, ml)

    def test_dockerfile_backend_is_cpu_only_multistage_nonroot(self):
        text = (ROOT / "Dockerfile.backend").read_text(encoding="utf-8")
        self.assertGreaterEqual(len(re.findall(r"^FROM\s+", text, flags=re.MULTILINE)), 2)
        self.assertIn("requirements-core.txt", text)
        self.assertNotIn("requirements-local-ml.txt", text)
        self.assertNotIn("torch==", text.lower())
        self.assertIn("USER appuser", text)
        self.assertIn("/health/live", text)
        self.assertIn("EMBEDDING_MODE=disabled", text)
        self.assertIn("LOCAL_INFERENCE_ENABLED=false", text)
        self.assertIn("ALLOW_LEGACY_UNAUTH_CHAT=false", text)
        self.assertNotIn("D:\\", text)

    def test_docker_compose_pins_tags_and_preserves_volumes(self):
        compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        # No floating :latest tags on service images
        image_lines = [ln.strip() for ln in compose.splitlines() if ln.strip().startswith("image:")]
        self.assertGreaterEqual(len(image_lines), 6)
        for ln in image_lines:
            self.assertNotIn(":latest", ln, f"Floating :latest tag found: {ln}")

        for vol in ("./qdrant_data:/qdrant/storage", "./redis_data:/data", "./prometheus_data:/prometheus", "./grafana_data:/var/lib/grafana", "./postgres_data:/var/lib/postgresql/data"):
            self.assertIn(vol, compose)

    def test_docker_compose_app_defaults_cpu_only_without_model_mount(self):
        app_compose = (ROOT / "docker-compose.app.yml").read_text(encoding="utf-8")
        self.assertIn("EMBEDDING_MODE=${EMBEDDING_MODE:-disabled}", app_compose)
        self.assertIn("LOCAL_INFERENCE_ENABLED=${LOCAL_INFERENCE_ENABLED:-false}", app_compose)
        # Ensure active (uncommented) lines do not require ./hf_cache
        active_lines = [ln for ln in app_compose.splitlines() if not ln.lstrip().startswith("#")]
        self.assertFalse(
            any("./hf_cache:/models/hf_cache" in ln for ln in active_lines),
            "CPU-only default Compose must not actively mount ./hf_cache",
        )

    def test_docker_compose_cli_config_valid(self):
        for args in (
            ["docker", "compose", "-f", "docker-compose.yml", "config", "--quiet"],
            ["docker", "compose", "-f", "docker-compose.yml", "-f", "docker-compose.app.yml", "config", "--quiet"],
            ["docker", "compose", "-f", "docker-compose.yml", "-f", "docker-compose.app.yml", "--profile", "postgres", "config", "--quiet"],
        ):
            proc = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=20)
            self.assertEqual(proc.returncode, 0, msg=f"{args} failed:\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()
