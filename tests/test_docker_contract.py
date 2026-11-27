from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_dockerfile_uses_exact_challenge_base_image() -> None:
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert (
        "FROM rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0"
        in dockerfile
    )


def test_dockerfile_places_cli_and_package_at_compatible_paths() -> None:
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY app/ /app/app/" in dockerfile
    assert "COPY app/app.py /app/app.py" in dockerfile
    assert "COPY requirements.txt /app/requirements.txt" in dockerfile
    assert "CMD [\"/bin/bash\", \"/app/app/start_worker.sh\"]" in dockerfile
