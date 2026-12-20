from pathlib import Path


def test_dockerfile_and_ci_workflow_exist():
    dockerfile = Path("Dockerfile")
    workflow = Path(".github/workflows/ci.yml")

    assert dockerfile.exists()
    assert "uvicorn src.api:app" in dockerfile.read_text(encoding="utf-8")

    assert workflow.exists()
    ci_text = workflow.read_text(encoding="utf-8")
    assert "scripts/check_code_quality.py" in ci_text
    assert "pytest test" in ci_text