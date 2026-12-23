import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestPhase14CiAndExactTags(unittest.TestCase):
    def test_ci_workflow_covers_all_four_independent_jobs(self):
        ci_path = ROOT / ".github" / "workflows" / "ci.yml"
        self.assertTrue(ci_path.exists())
        text = ci_path.read_text(encoding="utf-8")

        for job in ("backend:", "postgres-migrations:", "frontend:", "docker:"):
            self.assertIn(job, text)
        self.assertIn("requirements-core.txt", text)
        self.assertIn("alembic upgrade head", text)
        self.assertIn("alembic downgrade base", text)
        self.assertIn("request_audit_logs", text)
        self.assertIn("dlq_audit_events", text)
        self.assertIn("npm ci", text)
        self.assertIn("npx tsc -b", text)
        self.assertIn("npm run lint", text)
        self.assertIn("npm run build", text)
        self.assertIn("docker build -f Dockerfile.backend", text)
        self.assertIn("/health/live", text)

    def test_docker_compose_uses_exact_patch_tags(self):
        compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        image_lines = [ln.strip() for ln in compose.splitlines() if ln.strip().startswith("image:")]
        self.assertEqual(len(image_lines), 6)
        # PostgreSQL uses MAJOR.MINOR patch releases (e.g. 16.8-alpine); all other services use X.Y.Z
        semver3_re = re.compile(r":-v?\d+\.\d+\.\d+")
        postgres_re = re.compile(r":-16\.\d+-alpine")
        for ln in image_lines:
            self.assertNotIn(":latest", ln)
            if ln.startswith("image: postgres:"):
                self.assertRegex(ln, postgres_re, f"Expected exact Postgres patch tag in: {ln}")
            else:
                self.assertRegex(ln, semver3_re, f"Expected exact X.Y.Z patch tag in: {ln}")


if __name__ == "__main__":
    unittest.main()
