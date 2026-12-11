"""Validate the preserved engine inventory and Compose configuration."""

import ast
import os
from pathlib import Path
import re
import shutil
import subprocess
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "wsl-gpu": {"whisper-gpu": 8101, "whisper-komix-v2": 8108, "cosyvoice": 8203},
    "ysna-cpu": {
        "whisper": 8101, "moonshine": 8102, "zipformer": 8105, "sensevoice": 8106,
        "whisper-turbo": 8107, "supertonic": 8201, "melotts": 8202, "xtts": 8204,
        "qwen3-tts": 8205, "moss-tts-nano": 8207, "speaker": 8301, "cam-plus": 8302,
    },
}
EXTERNAL_BUILD_INPUTS = {
    ("wsl-gpu", "cosyvoice"): {"repo/"},
    ("ysna-cpu", "moss-tts-nano"): {"moss-tts-nano/voices/", "moss-tts-nano/repo/"},
    ("ysna-cpu", "xtts"): {"xtts/voices/"},
}


def default_interpolation(match, env):
    key, default = match.groups()
    return env.get(key) or default or ""


class ServerProfilesTest(unittest.TestCase):
    def test_voicectl_lists_only_selected_profile(self):
        bash = os.environ.get("VOICE_TEST_BASH") or shutil.which("bash")
        self.assertIsNotNone(bash, "Bash is required to validate voicectl")
        for profile, expected in EXPECTED.items():
            with self.subTest(profile=profile):
                output = subprocess.check_output(
                    [bash, "voicectl.sh", "list"], cwd=ROOT, encoding="utf-8",
                    env={**os.environ, "VOICE_PROFILE": profile},
                )
                visible = re.sub(r"\x1b\[[0-9;]*m", "", output)
                actual = {name: int(port) for name, port in re.findall(
                    r"(?m)^(\S+) +(?:stt|tts|speaker) +(\d+) +", visible
                )}
                self.assertEqual(actual, expected)

    def test_unknown_profile_fails_before_listing_engines(self):
        bash = os.environ.get("VOICE_TEST_BASH") or shutil.which("bash")
        result = subprocess.run(
            [bash, "voicectl.sh", "list"], cwd=ROOT, capture_output=True, encoding="utf-8",
            env={**os.environ, "VOICE_PROFILE": "../invalid"},
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unknown voice profile", result.stderr)

    def test_inventory_and_compose_match_server_ports(self):
        for profile, expected in EXPECTED.items():
            with self.subTest(profile=profile):
                root = ROOT / "_profiles" / profile
                engines = {p.parent.name for p in root.glob("*/engine.env")}
                self.assertEqual(engines, set(expected))
                for engine, port in expected.items():
                    with self.subTest(engine=engine):
                        folder = root / engine
                        env = dict(re.findall(r"^(\w+)=(.*)$", (folder / "engine.env").read_text(encoding="utf-8"), re.M))
                        self.assertEqual(env["PORT"], str(port))
                        template = (folder / "docker-compose.yml").read_text(encoding="utf-8")
                        resolved = re.sub(r"\$\{(\w+)(?::-(.*?))?\}", lambda m: default_interpolation(m, env), template)
                        compose = yaml.safe_load(resolved)
                        service, = compose["services"].values()
                        self.assertTrue(any(str(p).split(":")[-2:] == [str(port)] * 2 for p in service["ports"]))
                        build = service["build"]
                        context = folder / build["context"]
                        dockerfile = context / build.get("dockerfile", "Dockerfile")
                        docker_source = dockerfile.read_text(encoding="utf-8")
                        missing = {
                            source for source in re.findall(r"(?m)^COPY (?!\-)(\S+) \S+\s*$", docker_source)
                            if not (context / source).exists()
                        }
                        self.assertLessEqual(missing, EXTERNAL_BUILD_INPUTS.get((profile, engine), set()))
                        if profile == "wsl-gpu":
                            devices = service["deploy"]["resources"]["reservations"]["devices"]
                            self.assertTrue(any(d["driver"] == "nvidia" and "gpu" in d["capabilities"] for d in devices))
                        else:
                            self.assertNotIn("gpus", service)
                            self.assertFalse(service.get("deploy", {}).get("resources", {}).get("reservations", {}).get("devices"))
                            self.assertRegex(docker_source, r"(?m)^FROM python:")
                            self.assertNotRegex(env.get("DEVICE", ""), r"(?i)cuda|gpu")
                        ast.parse((folder / "server.py").read_bytes(), filename=str(folder / "server.py"))

    def test_shared_and_engine_python_syntax(self):
        for path in (ROOT / "_profiles").rglob("*.py"):
            if {"repo", "voices"}.isdisjoint(path.relative_to(ROOT).parts):
                ast.parse(path.read_bytes(), filename=str(path))

    def test_komix_uses_wsl_whisper_gpu_image(self):
        root = ROOT / "_profiles" / "wsl-gpu"
        compose = root / "whisper-gpu" / "docker-compose.yml"
        self.assertTrue(compose.is_file(), "WSL Whisper GPU source is missing")
        whisper = yaml.safe_load(compose.read_text(encoding="utf-8"))
        image = next(iter(whisper["services"].values()))["image"]
        source = (root / "whisper-komix-v2" / "Dockerfile").read_text(encoding="utf-8")
        self.assertRegex(source, rf"(?m)^ARG WHISPER_BASE_IMAGE={re.escape(image)}$")
        self.assertIn("FROM ${WHISPER_BASE_IMAGE}", source.splitlines())


if __name__ == "__main__":
    unittest.main()
